# RFC：ProcessGroupHCCL 普通 collective 的 coalescing 语义对齐

| 项目 | 内容 |
| --- | --- |
| 版本 | v1.1：精简评审版 |
| 适用版本 | PyTorch / torch-npu 2.13+，按实际交付分支验证 |
| 交付时间 | 2026-12-30 |
| 核心修改 | **ProcessGroupHCCL::collective()** |
| 配套修改 | endCoalescing()、组资源管理、具体算子的必要后处理 |
| 验收目标 | collective、P2P 分组下发；功能、精度和性能正常 |

## 1. 需求要点：改哪里、实现什么

**在普通 collective() 中补齐 coalescing 分支，使组内通信统一由 endCoalescing() 返回的组级 Work 管理完成。**

沿用已有 startCoalescing()/endCoalescing() 入口和 HCCL groupStart/groupEnd。本次不新增公有 API。[S1][S2]

| 五项核心修改 | 修改位置 | 目标行为 |
| --- | --- | --- |
| ① 识别活动组 | collective() | 检查 CoalActive，区分普通调用和组内调用 |
| ② 校验与计数 | collective() | 保存并校验 device、comm；组序号增加一次，成员逻辑 ID 分别记录 |
| ③ 统一完成 | collective() + endCoalescing() | 成员跳过独立结束事件和 watchdog 入队；结束时统一管理 |
| ④ 接管资源 | 组上下文 + WorkHCCL | 输入、输出、临时 buffer 和 allocator 跟踪信息归属组级 Work |
| ⑤ 保证顺序 | 具体算子的 post + endCoalescing() | groupEnd 后执行必要后处理，再记录组结束事件 |

改造覆盖 allreduce、reduce、broadcast、allgather、reduce_scatter、alltoall 等进入通用模板的路径；已有专用 coalesced 和 P2P 路径做兼容适配与回归。[S1]

## 2. 执行流程：普通通信与组内通信

### 2.1 collective() 的分支

```mermaid
flowchart TD
    A["allreduce / reduce / broadcast 等"] --> B["collective()：本次主改"]
    B --> C{"CoalActive 是否有效"}
    C -->|"否"| D["单次 Work：前处理、通信、后处理"]
    D --> E["记录单次结束事件，按配置加入 watchdog"]
    E --> F["返回单次 Work"]
    C -->|"是"| G["校验 device / comm，更新组序号"]
    G --> H["保活实际 buffer，收集通信，暂存必要后处理"]
    H --> I["跳过成员完成事件和 watchdog 入队"]
    I --> J["endCoalescing()：统一结束"]
    J --> K["groupEnd 后排入后处理，再记录组结束事件"]
    K --> L["返回整组 Work"]
```

组内每次 collective 只加入当前组；**组级完成事件必须覆盖全部通信和必要后处理**。成员对象可以为兼容保留，但不能各自建立独立完成点。

### 2.2 分组下发时序

```mermaid
sequenceDiagram
    participant U as 调用方
    participant P as ProcessGroupHCCL
    participant Q as TaskQueue / 执行器
    participant H as HCCL / 通信流
    participant W as 组级 Work

    U->>P: startCoalescing()
    P->>P: 设置 CoalActive，初始化组状态
    P->>Q: 排入 groupStart
    Q->>H: 执行 groupStart

    loop 每个 collective
        U->>P: allreduce / reduce 等
        P->>P: 校验、计数、前处理、资源保活
        P->>Q: 排入通信调用
        Q->>H: 收集组内通信
        P->>P: 暂存依赖通信结果的后处理
    end

    U->>P: endCoalescing()
    P->>W: 接管整组资源、comm 和 timeout
    P->>Q: 按序排入 groupEnd、后处理、结束事件
    Q->>H: groupEnd 提交通信
    Q->>H: 排入结果后处理及最终事件
    P->>W: 按配置仅入 watchdog 一次
    P-->>U: 返回整组 Work
    U->>W: wait()
    W->>H: 建立消费者 stream 的完成依赖
```

图中表示实际下发顺序。启用 TaskQueue 时，start、通信、end 必须进入满足 HCCL group 线程要求的执行器；后处理和事件也必须具有上述顺序依赖。host 返回不表示 NPU 已执行完成。[S1][S4]

## 3. 代码改动示例

以下 C++ 代码为**关键逻辑示意，不是可直接编译的完整补丁**。内部辅助函数名表示拟实现的逻辑；错误处理、图捕获和原有配置判断按交付分支保留。

### 3.1 collective()：增加组内路径

```cpp
const bool grouped = (coalescing_state_ & CoalActive) != 0;

// 普通调用各计一次；组内只在首个 collective 计一次。
if (!grouped || (coalescing_state_ & CoalColl) == 0) {
    ++seqCollective_;
    ++seq_;
}
++op_id_;

if (grouped) {
    bindOrCheckGroup(devices[0], hcclComms[0]);
    coalescing_state_ |= CoalColl;
}

// 组 Work 首次入组时创建，保证 allocator 登记的 Work 地址稳定。
auto work = grouped ? ensureGroupWork(devices) : initWork(devices, rank_, opType);

pre(hcclStreams, work);
if (grouped) {
    coalescedTensors_.stash(inputs);
    coalescedTensors_.stash(outputs);
    retainActualBuffersAndAllocatorRecords(work);
}

dispatchCommunication(work, grouped);

if (grouped) {
    appendOwnedPostPlan(work);
    return nullptr;  // 此示例采用空成员句柄，结束时返回整组 Work。
}

post(hcclStreams, work);
recordEndEvents(work, hcclStreams);
enqueueWorkIfEnabled(work);
return work;
```

辅助逻辑的职责：

| 辅助逻辑 | 必须完成的工作 |
| --- | --- |
| bindOrCheckGroup | 首个成员保存 device、comm、stream/执行器；后续成员校验一致 |
| ensureGroupWork | 懒创建地址稳定的组 Work；提交前不能因未记录事件而误报完成 |
| retainActualBuffersAndAllocatorRecords | 登记真实通信 buffer、隐藏 tensor、临时资源及四种内存复用模式的跟踪信息 |
| dispatchCommunication | 复用现有通信调用，保留组提交状态；不能让单个成员提前标记整组已提交 |
| appendOwnedPostPlan | 按值持有 tensor、参数和 stream，保存依赖通信结果的后处理 |

组内返回值按目标 PT 分支的调用契约适配；如果必须保留成员 Work，它们仍应使用统一组完成状态。**调用方在 end 之后等待整组，不在组内等待尚未提交的成员。**

### 3.2 endCoalescing()：建立唯一完成点

```cpp
if (coalescedComm_ == nullptr) {
    closeEmptyGroup();
    resetCoalescingState();
    return nullptr;
}

auto work = coalescedWork_;  // 复用首个成员创建的稳定组 Work。
work->hcclComms_[0] = coalescedComm_;
work->store_ = store_;
work->blockingWait_ = blockingWait_;
assignTimeoutToWork(work, options_);

work->stashed_for_allocator_safety_->stash(coalescedTensors_);
transferRemainingGroupResources(work);

// 三者必须按实际执行顺序下发到受控队列 / 通信流。
groupEnd();
runDeferredPosts(work);
recordEndEvents(work, hcclStreams);

initializeGroupFuture(work);
enqueueWorkIfEnabled(work);
resetCoalescingState();
return work;
```

关键顺序为：**资源交接 → groupEnd → 必要后处理 → 组结束事件 → 组级完成管理**。PG 状态重置后，排队任务仍需持有自己的参数和资源；组 Work 的 timeout 应覆盖实际提交过程。

### 3.3 后处理示例：AVG 除法延后

以 allreduce 的 AVG 分支为例，归约结果的除法应排在 groupEnd 之后。下面展示按值捕获资源的方式：

```cpp
auto avgPost = [buffer = tensors_cp[0], count = getSize(), stream = hcclStreams[0]]() mutable {
    c10_npu::NPUStreamGuard guard(stream);
    buffer.div_(count);
};

if (grouped) {
    deferredPosts_.emplace_back(std::move(avgPost));
} else {
    avgPost();
}
```

该代码仅表示 AVG 的除法步骤。实际实现还要覆盖格式恢复和输出回拷；不能直接延后执行原有按引用捕获局部变量的 lambda。

## 4. 资源、后处理与配套修改

### 4.1 需要由整组管理的资源

| 资源 | 管理方式 |
| --- | --- |
| 用户输入、输出 | 组内暂存，交给组级 Work |
| dtype/format 转换 buffer | 保活至通信及必要回拷建立安全完成依赖 |
| flatten、padding、view 的底层 storage | 与所属通信统一登记 |
| counts、displacements 等参数 | 使用按值持有的快照，覆盖异步访问周期 |
| allocator 记录 | 归属稳定组 Work，兼容 CLOSE、ERASE_RECORD_STREAM、ERASE_RECORD_STREAM_WITH_OPTIMIZE、AVOID_RECORD_STREAM |

资源释放沿用现有 wait、allocator 和已完成 Work 的清理协议；不以 end 的 host 返回作为释放依据。

### 4.2 具体算子的配套改动

| 路径 | 配套要点 |
| --- | --- |
| allreduce / reduce | dtype 转换、PREMUL_SUM、AVG、结果回拷 |
| allgather / reduce_scatter 列表 | flatten/padding 保活；结果复制在通信之后；处理内部 wait/fake Work |
| all_to_all / all_to_all_single | 实际 tensor 列表、split 参数、格式恢复和回拷 |
| gather / scatter | root 与非 root、本地复制、实际 Send/Recv 或 native 路径 |
| uneven 变体 | 不均匀 counts/splits、临时 buffer 及 dispatcher 的 Work 关联 |
| P2P / 专用 coalesced | 复用组完成与资源管理，回归已有下发及 recv 格式恢复 |

组内存在“后一操作依赖前一操作后处理结果”时，不能直接把所有 post 一律移到组末尾。首版应明确支持的依赖组合，必要时分段提交。

### 4.3 修改文件

| 文件 / 位置 | 修改内容 |
| --- | --- |
| ProcessGroupHCCL.cpp：collective() | **主改**：组分支、校验、计数、资源登记、跳过成员完成管理 |
| 同文件：start/endCoalescing() | 初始化、资源移交、统一提交、后处理、事件及状态重置 |
| 同文件：具体 collective、P2P、collectiveCoalesced | 调整 post、隐藏资源及外层组复用 |
| ProcessGroupHCCL.hpp / WorkHCCL | 组 Work、延迟后处理、资源集合及提交状态 |
| distributed_c10d.py | 按需适配 manager、空组、异常退出及 P2P 路由 |
| test/distributed | 普通 collective、新增后处理用例及已有路径回归 |

## 5. 使用与验证示例

直接调用 PG.allreduce，可以绕过 Python all_reduce 的 fast path 暂存，验证普通 collective() 路径。[S3]

保存为 verify_collective_coalescing.py；此示例用于验证改造后的预期行为。

```python
import os
import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
import torch_npu

local_rank = int(os.environ["LOCAL_RANK"])
torch_npu.npu.set_device(local_rank)
device = torch.device(f"npu:{local_rank}")
dist.init_process_group(backend="hccl")
pg = c10d._get_default_group()
rank = dist.get_rank()
world_size = dist.get_world_size()

x = torch.full((1024,), float(rank + 1), device=device, dtype=torch.float32)
y = torch.full_like(x, float(rank + 1))
options = c10d.AllreduceOptions()
options.reduceOp = dist.ReduceOp.SUM
options.asyncOp = True

pg._start_coalescing(device)
pg.allreduce([x], options)
pg.allreduce([y], options)
group_work = pg._end_coalescing(device)
assert group_work is not None
group_work.wait()

# 先在消费者 stream 使用结果，再拷贝到 CPU 校验。
result = x + y
expected = torch.full((1024,), float(world_size * (world_size + 1)), dtype=torch.float32)
torch.testing.assert_close(result.cpu(), expected)
dist.destroy_process_group()
```

运行命令：

```bash
torchrun --standalone --nproc_per_node=2 verify_collective_coalescing.py
```

验证入口使用 PG._start_coalescing/_end_coalescing。现有 backend._group_start/_group_end 只操作底层 group 边界，不自动建立 CoalActive 和整组 Work 的完整契约。[S1][S5]

## 6. 验收要点

| 类别 | 必验内容 | 通过标准 |
| --- | --- | --- |
| 普通 collective | 直接 PG 调用 allreduce、reduce、broadcast 等 | 确认进入普通模板的组分支，结果符合独立数学期望 |
| 复杂 collective | gather/scatter、allgather、reduce_scatter、alltoall、uneven | root、split、列表输出及回拷正确 |
| 后处理 | AVG、dtype/format 转换、flatten 输出复制 | 整组 wait 后消费结果正确 |
| 完成语义 | 多成员、提交前状态、序号、watchdog | 一个非空组只有一个完成管理单元；成员不提前完成 |
| 生命周期 | 删除源引用、allocator 压力、四种复用模式 | 无数据损坏；连续至少 1000 组后内存不随组数线性增长 |
| 已有路径 | manager fast path、P2P、专用 coalesced、普通非组调用 | 兼容回归通过，记录实际下发路径 |
| 边界与异常 | 空组、连续组、子 PG、错误退出 | 无状态残留、计数下溢或 None.wait |
| 执行顺序 | TaskQueue 开关、受支持多 stream 配置 | 实际 groupEnd、后处理、结束事件顺序可验证 |

精度沿用目标仓库现有算子/dtype 容差。Reduce 只要求 root 的归约结果正确；复制类和整数操作按接口定义精确核对。

性能同时测量 **host 下发成本与整组完成时延**，以非组模式为同环境基线，覆盖组大小 1/2/4/8/16/32、不同 tensor 大小。建议评审门槛：大 tensor median 退化不超过 5%、p95 不超过 10%；小 tensor 多成员场景报告收益和峰值内存。上述数值为建议目标，尚无目标 NPU 实测结果。

验收还需保留一次实际下发证据：多个通信位于有效 group 边界内，后处理在提交之后，最终组事件覆盖全部操作。仅有一个 Work 或正确输出不足以证明分组下发。

## 7. 交付安排

| 时间 | 交付内容 |
| --- | --- |
| 11-20 前 | collective() 组分支、组 Work、计数和事件路径 |
| 12-04 前 | tensor/allocator、后处理及复杂 collective 适配 |
| 12-18 前 | 功能、精度、压力与性能验证 |
| 12-30 前 | 2.13+ 约定分支适配、CI、文档及交付 |

## 8. 源码参考

沿用原 RFC 的固定源码快照；内容为静态设计分析，C++ 示例尚未作为补丁编译或在目标 NPU 上执行。

| 引用 | 定位 |
| --- | --- |
| [S1] | PTA master：collective、P2P、Work、start/endCoalescing |
| [S2] | PyTorch 2.13：NCCL coalescing 的状态、完成和资源管理 |
| [S3] | PyTorch 2.13：Python manager 的 fast path |
| [S4] | PTA：RunOpApiV3 与 TaskQueue |
| [S5] | PTA：原始 _group_start/_group_end 绑定 |

[S1]: https://github.com/Ascend/pytorch/blob/df7345014c2e0acd38c44334937d39eec00117f4/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L4460
[S2]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L3581
[S3]: https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/distributed/distributed_c10d.py#L2837
[S4]: https://github.com/Ascend/pytorch/blob/df7345014c2e0acd38c44334937d39eec00117f4/torch_npu/csrc/framework/OpCommand.cpp#L284
[S5]: https://github.com/Ascend/pytorch/blob/df7345014c2e0acd38c44334937d39eec00117f4/torch_npu/csrc/distributed/Init.cpp#L452


