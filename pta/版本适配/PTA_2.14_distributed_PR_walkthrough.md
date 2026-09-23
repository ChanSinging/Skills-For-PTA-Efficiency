# PTA 2.14 分布式上游 PR 适配串讲报告

## 1. 概述

### 1.1 串讲目标与基线

| 编号 | 上游 PR | 需求主题 | PTA 结论 | 本次提交覆盖 |
| --- | --- | --- | --- | --- |
| PR-A | [#187388](https://github.com/pytorch/pytorch/pull/187388) | 通过 Python entrypoints 发现并注册分布式后端 | 需要适配包元数据和注册入口 | 新增 HCCL/LCCL entrypoints；注册入口支持重复调用 |
| PR-B | [#188611](https://github.com/pytorch/pytorch/pull/188611) | 废弃序列号设置接口，保留 Backend 级 no-op | 需要删除冗余覆盖和调用，保留 getter | 删除 HCCL setter 覆盖及兼容代码中的内部调用 |
| PR-C | [#188489](https://github.com/pytorch/pytorch/pull/188489) | 自定义 Python PG 创建子组时透传 backend | 主要继承上游修复，需要回归验证 | 新增参数透传用例；本次没有复制上游路由实现 |
| PR-D | [#189359](https://github.com/pytorch/pytorch/pull/189359) | nccl2 reconfigure 容错能力向 HCCL 的需求映射 | 转新需求，涉及后端恢复语义 | 不在本次适配提交中，仅开展需求分析 |

## 2. PR-A：分布式后端 entrypoints 动态发现

### 2.1 需求摘要

上游将后端发现统一到 `torch.distributed.backends` entrypoint group。遇到尚未注册的后端名称时，PyTorch 通过安装包元数据查找入口，加载并调用注册函数，再使用注册后的工厂创建后端。

核心过程为：

```text
请求后端名称，例如 hccl
  → Backend._ensure_backend_registered("hccl")
  → 查找 torch.distributed.backends 中名为 hccl 的入口
  → entrypoint.load() 得到可调用的 registrar
  → registrar() 注册后端工厂
  → 创建 PG 时调用工厂，构造 ProcessGroupHCCL
```

“注册函数”负责登记工厂，“工厂函数”负责创建后端对象，两者职责不同。上游工厂返回值允许是 C++ Backend、Python ProcessGroup 或非成员对应的 None。HCCL 仍使用已有的 extended-api 工厂，无需把通信算子重新实现一遍。

### 2.2 是否需要适配

**需要，但适配重点是发现与注册链路。**仅依赖用户提前 `import torch_npu` 可以维持一部分原有用法，却不能完整覆盖“关闭设备自动加载后，由 c10d 按后端名称发现 HCCL”的新路径。


### 2.3 社区用例验证

上游 `test/distributed/test_c10d_common.py` 中的 `BackendEntryPointTest` 可用于验证框架发现行为：

```bash
# 在包含该 PR 的 PyTorch 测试源码目录执行。
python test/distributed/test_c10d_common.py BackendEntryPointTest -v
```

### 2.4 社区新增用例与 PTA 覆盖差距

| 社区用例 | 新增/调整 | 覆盖内容 |
| --- | --- | --- |
| `BackendEntryPointTest.test_backend_entrypoint_loads_on_availability_check` | 新增 | availability 查询触发加载，记录正确的工厂 |
| `BackendEntryPointTest.test_backend_entrypoint_loads_for_backend_config` | 新增 | BackendConfig 构造触发加载 |
| `BackendEntryPointTest.test_backend_config_device_form_registers_per_pair` | 新增 | 复合配置按各 backend 查找，不把整串配置当作一个名称 |
| PythonProcessGroupExtensionTest 的 backend 配置期望 | 调整 | 配置期望适配当前加速器 |
| test_pg_wrapper.py 中无 Gloo 的检查 | 调整 | 从旧全局可用性变量切换为函数检查 |

本次 PTA 提交没有新增 entrypoint 自动化用例。

## 3. PR-B：序列号 setter 废弃与兼容保留

### 3.1 需求摘要

上游认为各 rank 的序列号已从 0 开始，原 setter 不再需要执行初始值协商，因此清理冗余接口。必须区分 PG 和 Backend 两个层次：

| 接口位置 | 上游变化 |
| --- | --- |
| ProcessGroup 的 `_set_sequence_number_for_group` | 删除接口及 Python 绑定 |
| Backend 的 `_set_sequence_number_for_group` | 保留，调用时一次性告警并 no-op |
| 各后端的 setter 覆盖 | 删除冗余实现，继承 Backend 默认行为 |
| `_get_sequence_number_for_group` | 保留，继续用于序列号查询及失步诊断 |


### 3.2 是否需要适配

**需要进行清理，使 HCCL 继承上游统一的弃用行为。**

适用边界：该结论针对包含上游 PR 的 PyTorch 2.14。若同一源码还要构建旧 torch，旧版 Backend setter 可能具有不同默认行为，需单独审查版本兼容策略，不能直接套用 2.14 结论。

### 3.3 社区用例验证

上游 PR 给出的行为检查使用单 rank Gloo，确认：

1. PG 对象不再暴露 setter。
2. Backend 对象仍可调用 setter，告警但不抛异常。
3. getter 可用，初始序列号保持为 0。

### 3.4 社区新增用例与 PTA 覆盖差距

该 PR 没有新增自动化测试用例。
PTA 本次提交也没有新增 setter 专项测试。

## 4. PR-C：自定义 PG 子组创建透传 backend

### 4.1 需求摘要

当默认 PG 是实现了 `new_group()` 的自定义 Python ProcessGroup 时，PyTorch 会把创建子组委托给该对象。上游原先遗漏了 backend 参数，导致自定义 PG 无法感知调用者指定的后端配置。

核心修复为：

```python
default_pg.new_group(
    ranks,
    timeout=timeout,
    backend=backend,  # 新增透传
    pg_options=backend_options,
    group_name=group_name,
    group_desc=group_desc,
)
```

未显式传 backend 时，传入解析后的默认后端；显式传入 `device:backend` 配置时，应将对应配置透传给自定义 PG。

### 4.2 是否需要适配

**在使用已包含该修复的 PyTorch 2.14、且 PTA 没有覆盖这条委托路由的前提下，可直接继承上游行为；本次重点是新增回归测试。**

### 4.3 社区用例验证

上游 `PythonProcessGroupExtensionTest` 覆盖两种委托方式：`test_new_group_delegates_to_pg`和`test_new_group_delegates_to_pg_explicit_backend`

PTA 对应新增用例：

```bash
# 在 PTA 仓库根目录执行。
python test/distributed/test_new_group_backend.py -v
```

本次新增测试使用单进程 FileStore，注册 `pta_new_group_backend_test`，验证：

- `dist.new_group(ranks=[0])` 收到默认后端名称；
- `dist.new_group(ranks=[0], backend="cpu:pta_new_group_backend_test")` 收到完整显式配置；
- 两次记录与预期列表完全一致。

该测试不需要 NPU 实际通信，但依赖包含上游行为的 torch。测试文件只按主次版本判断 2.14 门槛，

### 4.4 社区新增用例与 PTA 覆盖差距

| 用例 | 社区变化 | PTA 对应覆盖 |
| --- | --- | --- |
| `test_new_group_delegates_to_pg` | 扩展已有用例，增加默认 backend 断言 | 本次单进程用例覆盖默认参数 |
| `test_new_group_delegates_to_pg_explicit_backend` | 新增，验证 `cpu:delegating,cuda:delegating` 透传 | 本次用例验证单一 `cpu:...` 显式配置 |

本次 PTA 新增的是一个测试方法，内部覆盖两个场景。尚未覆盖多设备组合字符串以及多个 rank 中的非成员返回行为；可以按后续支持范围补充，不能把现有单进程用例描述为完整多 rank 子组通信验证。

## 5. PR-D：HCCL reconfigure 恢复能力——仅需求分析

### 5.1 需求背景与目标

参考 [PyTorch #189359](https://github.com/pytorch/pytorch/pull/189359)，希望 HCCL 进程组在成员集合变化或通信器被中止后，可以重新配置成员与 rank 映射、建立新通信器，并继续执行正确的集合通信和 P2P。

这里的“恢复”以仍存活、设备上下文仍可用的进程为前提。它不等于自动重启已退出进程、自动修复硬件错误，也不等于恢复模型权重、优化器状态或重新分片训练数据。这些职责需要训练框架和调度系统协同承担。

PTA的 ProcessGroupHCCL 未提供对应的能力声明、handle 和 reconfigure 实现；仅增加 Python 查询函数或返回 True 不能提供恢复能力。

### 5.2 上游能力对需求的启示

上游 nccl2 采用“清理旧一代通信资源、建立新通信器”的恢复路径，处理了有序 handle 对应新 rank、通信代际 UUID、旧 Work/监控资源清理，以及重新初始化资源等问题。可重配置模式下的 abort 要保留恢复机会。

依据：[上游最终合入提交 2d8b81a2ec1](https://github.com/pytorch/pytorch/commit/2d8b81a2ec1)，重点文件为 `nccl2/ProcessGroupNCCLReconfigure.cpp`。

需要纠正范围：该最终提交是在已有 `test_c10d_fault_tolerance.py` 中增加 nccl2 后端覆盖和 abort 后恢复用例，并非从零新增整个测试文件。通用 reconfigure 契约已有前置工作

### 5.3 HCCL 功能需求

| 编号 | 需求 | 验收口径 |
| --- | --- | --- |
| FT-01 | 显式启用与真实能力查询 | 未实现或环境不支持时明确拒绝；普通 PG 行为保持兼容 |
| FT-02 | 获取成员 handle | 可标识参与者与通信代际；新一代不误用旧身份 |
| FT-03 | 更新成员与 rank | 有序 handles 决定新 rank；world_size、映射和通信 peer 一致 |
| FT-04 | 重新建立通信资源 | 旧通信器及相关缓存被正确隔离/清理，新一代独立建立 |
| FT-05 | abort 后可恢复 | 在可恢复故障范围内，存活进程可通过新一代 reconfigure 恢复通信 |
| FT-06 | 明确旧 Work 结果 | 未完成任务有明确失败/取消结果，不永久等待、不误报成功 |
| FT-07 | 重配后继续通信 | all_reduce、all_gather、broadcast、P2P 的数据和 rank 语义正确 |
| FT-08 | 超时与异常可诊断 | 参数错误、协调失败、设备不可恢复等情况有明确错误及有界等待 |
| FT-09 | 隔离通信代际 | 新 UUID 不复用旧 rendezvous 状态；拒绝不合法的重复 UUID |
| FT-10 | 多次恢复及退出 | 多轮重配后无持续资源泄漏，最终能够正常销毁 PG |

缩容、扩容、拆分、合并与迟到成员加入均应明确是否进入首期范围。对于被移除的 rank，要定义其旧 PG 状态和后续允许操作；不能默认它继续参与新组通信。

### 5.4 PTA 与 CANN/HCCL 的责任边界

| 层次 | 需要明确的能力 |
| --- | --- |
| 上层训练/调度系统 | 决定新成员集合、协调恢复时机、管理训练状态与进程生命周期 |
| PyTorch c10d | 提供通用能力查询、handle/reconfigure 调用及 PG 元数据维护契约 |
| PTA ProcessGroupHCCL | 实现契约，维护 rank/size、Work、通信器缓存、流事件、watchdog 和错误状态 |
| CANN/HCCL/运行时 | 提供中止/清理旧通信及重新建链所需能力，明确错误后上下文是否还能使用 |

需要确认目标 CANN/HCCL 版本是否能在同一存活进程中终止旧通信、解除等待并安全创建新通信器。如果已有能力足够，可能由 PTA 组合实现；如果错误会使设备上下文不可继续使用，或旧通信无法有界停止，则需要底层补能力或收窄支持范围。

不能把 NCCL 的 revoke、abort 等接口名称直接映射成 HCCL 已有等价能力。立项前应输出目标硬件、CANN 版本、故障类型和恢复限制的能力矩阵。

### 5.5 需求验收场景

以下为需求验收建议：

| 场景 | 对应上游语义/验收目标 |
| --- | --- |
| 成员不变的重配 | 新代际建立成功，rank/size 保持一致 |
| 重配后集合通信和 P2P | 参考 `test_reconfigure_then_all_reduce`、`test_reconfigure_then_send_recv`；HCCL 还应覆盖 all_gather |
| 去除末尾或中间 rank | 新组不依赖被移除者继续参与通信，rank 重映射正确 |
| 缩容后扩容、单成员到全组 | 多轮成员变化后通信正确 |
| 分组后合并、迟到成员加入 | 不同历史代际仍可一致建立新组 |
| abort 后重配 | 参考 `test_reconfigure_after_abort`，旧任务失败可见，新组通信恢复 |
| 重复 UUID、重复/缺失/非法 handle | 明确拒绝，不误读历史状态或无限等待 |
| 不支持的多后端 PG | 按上游契约拒绝，不出现部分后端已重配的状态 |
| 真实进程失联或链路故障 | 单独验证失败检测、旧任务退出和协调通道存活，不能用主动 abort 测试替代 |
| 多轮恢复与销毁 | 验证资源生命周期和错误状态复位 |

上游通用测试默认使用 3 个进程，适合作为缩容与 rank 重映射的基础规格；HCCL 后续测试还需明确进程与物理 NPU 的绑定，不能根据重配后的逻辑 rank 随意切换设备。

### 5.6 转需求结论

建议以“HCCL 进程组重配置与通信恢复能力”单独立项，先明确可恢复故障范围和底层能力，再确定首期支持的成员变化场景。该工作跨越后端资源生命周期及错误处理，不应纳入前三项接口兼容适配的完成范围。

当前串讲结论：**需求成立，现有提交未交付；待完成 CANN/HCCL 能力确认、接口契约评审与恢复验收范围确认。**

## 6. 串讲收口与验证记录

### 6.1 本次可以确认的结论

- PR-A：entrypoint 元数据和可重复调用注册入口已经提交；两个后端共用同一 registrar 是当前实现。
- PR-B：HCCL setter 冗余实现及兼容路径中的旧调用已经删除；getter 与序列号计数仍保留。
- PR-C：新增 CPU 自定义 PG 参数透传回归用例；行为依赖包含上游修复的 torch。
- PR-D：只转需求，不计入本次适配交付。

### 6.2 待补充的运行证据

| 检查项 | 当前可确认状态 | 需要记录的证据 |
| --- | --- | --- |
| PTA 提交与六个文件 diff | 已核对 | 提交号和构建来源 |
| entrypoint 真实 wheel 验证 | 测试方案已给出，运行结果待补 | torch/torch_npu 版本与加载路径、wheel 元数据、两种首次请求结果 |
| HCCL/LCCL 建组及通信 | 待目标环境验证 | 硬件、CANN、进程数、命令和通信结果 |
| setter 废弃兼容与 getter 回归 | 现有 getter 用例可复用，setter 需补专项验证 | 警告、序列号前后值、通信结果 |
| backend 透传回归 | 用例已提交，运行结果待补 | 明确加载 PTA 前后的测试结果 |
| HCCL reconfigure | 未实现，转需求 | 底层能力矩阵与需求评审结论 |
