# PyTorch 2.15 更新与 Ascend NPU 迁移差距分析

审计日期：2026-10-13。重点：PyTorch 2.14 → 2.15 RC4；对照 Ascend/pytorch master。包含数据并行、张量并行、流水并行、上下文并行、专家并行及通信、编译、算子、运行环境。本文将用户所说的“通行”按“通信”理解。

补充修订：2026-10-13。根据目录覆盖审计，新增并细化 CP、EP/TokenSwitch、c10d Backend/Work、对称内存和独立 transport 的重要更新及基础契约。新增内容使用同一组固定 SHA，位于 §3.5、§4.1–4.5 和 §9.1；新增 NPU 候选风险均标明静态证据与实机边界。

## 1. 结论与版本边界

**这次迁移的主线是 PyTorch/PTA 框架、异步通信与内存生命周期适配；算子优化是其中一部分。不能把 2.15 当成一批 CUDA 算子逐个移植。**

当前最值得先做的工作：

1. 修复 NPU 增强版 FSDP 的私有方法补丁冲突。它访问的上游方法在 RC4 已不存在，这是升级入口级风险。
2. 对齐通用 `Backend::abort()`。HCCL 的带可选参数、返回 bool 的方法没有覆盖上游返回 void 的无参虚函数，2.15 的 `DeviceMesh.abort()` 会让这个既有问题更容易暴露。
3. 显式冻结混合精度策略。典型 FP32 参数、BF16 计算配置在 2.15 中使用默认归约精度时，通信量可能从 BF16 变为 FP32；应先排除策略变化，再判断 HCCL 性能。
4. 验证 FSDP/DDP 的显式或异步收尾、PP 的延后等待和 NPU allocator/Work 的配合。重点是“什么时候可以读、复用、释放张量”。
5. 在测量证据支持后，优化混合 dtype 梯度打包、批量 foreach copy 和通信计算重叠。

**2.15 尚未正式发布。**截至审计日，官方 release tracker 将 GA 计划列为 2026-10-28；本报告固定 `v2.15.0-rc4`，不是对尚未发布的最终 2.15 作承诺。见[官方发布跟踪 #199813](https://github.com/pytorch/pytorch/issues/199813)。RC 后续仍可能修复、回退或改变 API。

| 对象 | 固定版本/提交 | 本报告用途 |
|---|---|---|
| PyTorch 2.14 | `2b3ec34829036a65cd9d1398ea72a0167dc37470`，v2.14.0 | 上一个正式版本基线 |
| PyTorch 2.15 | `183c033c07fad193638317573a1cd2f246621b67`，v2.15.0-rc4 / release/2.15 | 本次增量目标 |
| PyTorch main | `1efe96b0b08e796ce9aaaead8378e1518fc0ccb9`，version.txt 为 2.16.0a0 | 原始 master/main 请求的补充对照 |
| Ascend/pytorch master | `6043c355f2e321fd48642ba6bd8cf92302394de5` | NPU 当前承接情况 |
| Ascend op-plugin | `ce12970a169e0766b74a6b3a4fb6851ebd9964c7` | 父仓固定的算子子模块 |
| TorchAir | `d8cfe60b93cc57c01a86894e7f208cd1c927c07e` | 父仓固定值；该精确版本未完成子仓深审 |

GitCode master 的公开页面与 Ascend GitHub 镜像的上述 head SHA 已核对一致，因此本文使用固定 SHA 的 GitHub 文件链接提供可复查的源码证据。后续任一分支推进都不会改变本文链接对应的版本。

PTA 是外置设备扩展。它依赖上游 torch 的 autograd、DTensor、FSDP、pipeline、checkpoint 等公共逻辑，再通过 PrivateUse1、HCCL、设备接口、patch、op-plugin、TorchAir 等承接 NPU。**Ascend 仓库没有某个上游目录，不构成功能缺失证据。**

本次“完整”有明确的可复查边界：

- 完整拉取本次 GitHub compare 的 **3,129 条提交记录**，含 revert/reland；两发布分支 diverged，ahead=3,129、behind=40。因此提交数不是新增功能数，也不能直接等同于净迁移任务数。
- 对 `torch、test、aten、c10、docs、functorch` 六个核心目录做完整 tree/blob 差分，得到 **5,674 个新增/删除/修改文件**，避免 API compare 的 300 文件上限。
- 原生 `native_functions.yaml` 显式 schema 逐项比较，覆盖 2.14 的 2,585 条及 RC4 的 2,590 条；不包含 codegen 自动生成的额外变体或其他 namespace 的自定义算子。
- 完整提取 Ascend 最新成体系的 2.14 支持表 **3,320 条记录**；另形成 **55 项 2.15 重点承接判断、19 项既有能力/差距、89 条 Backend/Work 虚接口盘点**。
- 没有运行真实 NPU 集群，也未对 CANN、HCCL 固件、所有第三方组件作硬件认证。版本差分和支持文档底表的枚举，不等于两个分布式目录已经逐模块、逐契约全覆盖，也不证明所有 dtype/shape/硬件/并行组合等价。本轮补齐上述所选领域的重要更新，其他审计范围仍按目录覆盖审计跟踪。

原报告随附 Excel 的明细、标签与编号保持原统计口径；本轮未取得该外部文件，因此没有宣称已同步它。本文新增的详细矩阵和两页 PPT 已单独同步，并保留原 T15/BASE 编号。下文解释上游变化、真实承接边界和验收条件。

## 2. 2.15 最重要的并行更新

| 领域 | 2.15 变化 | NPU 的主要工作层 |
|---|---|---|
| FSDP2 | 梯度精度分离、逐参数精度策略、混合 dtype 打包、显式/异步收尾、保留 unsharded storage | PTA Python 集成、缓存/流生命周期；部分 op-plugin 融合优化 |
| DDP | 手动 backward 收尾、批量梯度 copy-out、lazy bucket allocation | 上游 reducer 可复用；PTA Future/Work/allocator 和 foreach 算子 |
| 流水并行 | 外层梯度累积、unshard lookahead、REDUCE/WAIT 分离、显式发送等待与预算、提前释放激活 | 上游 schedule + NPU FSDP/P2P/事件契约 |
| DTensor/TP | 空分片图捕获、SymInt 边界、unbind 策略修复 | 通用逻辑可继承；NPU lowering/空 collective 回归 |
| 上下文并行 | FlexCP 按实际 BlockMask 块大小分片，修复负载均衡与 AOT FX 追踪 | 上游通用修复可继承；NPU attention/mask/负载均衡/编译组合需验收 |
| 专家并行 | 必填 routing layout、expert-major 输出契约、可选 NCCL window 零拷贝及布局感知梯度缓冲区 | 复用 NPU MoE 基础，先对齐布局/权重/梯度；零拷贝单列内存与完成契约 |
| 对称内存 | PG/device 跨流排序、按 Store 的交换序号、XPU 池、多播回退及 NVSHMEM 信号/释放修复 | 分开通用协议与 CUDA/NCCL/NVSHMEM 专属路径，评估 NPUSHMEM 对应接口 |
| 独立 transport | 注册发现、Store 引导、单边字节范围 read/write、描述符、异步 Work、CUDA 流桥和可重试关闭 | 独立 NPU 内存注册与流同步后端或显式 host staging，不能由 HCCL PG 自动替代 |
| 通信/容错 | NCCL2 默认化、公共 hook/completion key、DeviceMesh abort、重配置后续增强 | ProcessGroupHCCL/Work/Store 状态机；部分需要 HCCL/NPUSHMEM |
| 编译分布式 | 设备通用化、跨流释放安全、compile_on_one_rank 流信息可移植 | PTA Dynamo/Inductor 设备接口和生成代码 |

### 2.1 FSDP 增强包装：先修初始化，再谈性能

[Ascend 增强补丁](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/fsdp/_add_fsdp_patch.py) 的安装流程先替换 `FSDPParamGroup.__init__`，然后访问：

```python
FSDPParamGroup._wait_all_gather_streams_on_event
```

该方法在 [2.14 的 FSDPParamGroup](https://github.com/pytorch/pytorch/blob/2b3ec34829036a65cd9d1398ea72a0167dc37470/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py) 中存在，但在 [RC4](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py) 中已不存在。相关职责迁入 `FSDPCommContext`，并拆分为等待事件、为通信复用释放 all-gather state、在当前流生命周期边界释放 state 等操作。

这不是可以靠改一个方法名稳妥解决的变化。新实现区分通信流复用和当前流释放，目的是防止引入反向依赖或过早复用缓冲区。NPU 增强缓存也必须按新状态机重构。

已做的验证：AST 检查确认新旧类的方法差异；将真实补丁安装函数放到隔离的 Python 桩环境中执行，得到 `AttributeError`，同时观察到 `__init__` 已被修改而“补丁已应用”标志仍为 false。这是**源码和隔离控制流验证，不是 NPU 实机测试**。

影响范围要说准确：直接命中的是从 `torch_npu.distributed.fsdp` 导出的增强 `fully_shard` 路径，不能据此断言所有原生 `torch.distributed.fsdp.fully_shard` 也必然失败。

建议改动：

- 将增强安装按上游版本隔离；在修改任何类之前预检所有依赖。
- 避免安装一半留下全局状态；失败重试和多模块调用都应幂等。
- 在原生 2.15 FSDP 可正常训练的基线上，逐项恢复缓存、分配及异步能力。
- 用完成事件/handle 的实际生命周期管理缓存归还，不能简单在函数返回时把 buffer 标为空闲。

### 2.2 混合精度：先确认通信量，再定位性能

相关变更为 [#194434](https://github.com/pytorch/pytorch/pull/194434)、[#198668](https://github.com/pytorch/pytorch/pull/198668)、[#196626](https://github.com/pytorch/pytorch/pull/196626)。

典型场景是参数原始存储 FP32、计算使用 BF16。2.15 把未分片梯度、分片梯度和归约 dtype 的关系明确区分，`reduce_dtype=None` 不再简单沿用此前的低精度计算配置。该场景可能以 FP32 归约。

若归约元素数不变：

```text
BF16 payload = 元素数 × 2 bytes
FP32 payload = 元素数 × 4 bytes
```

这意味着数据量可变为 2 倍；延迟受网络带宽、计算重叠、消息尺寸等影响，不能推导为耗时固定 2 倍。比较升级前后性能时应显式指定相同的归约策略，同时单独测试新的默认策略对精度和收敛的影响。

另一处容易误判的是混合 dtype 打包。RC4 新的 [fsdp::chunk_cat_mixed_dtype](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/fsdp/ChunkCat.cpp) 有通用组合实现：异 dtype 输入先转换至输出 dtype，再调用 `_chunk_cat.out`。因此 NPU 的 `_chunk_cat` 只接受同 dtype 输入，并不能直接推出“2.15 混合精度不可用”。

真实差距是：CUDA 的 BF16/FP32 组合有融合转换打包路径；通用实现可能产生额外转换、临时 tensor 和 kernel launch。这一项适合在 op-plugin/CANN 或 fsdp 自定义算子的 PrivateUse1 实现处优化，验收应看 cast 数、临时内存、copy-in 时间及端到端 step 时间。

### 2.3 FSDP/DDP 收尾接口改变的是调度与生命周期

| 对象 | RC4 接口/配置 | 必须验证的语义 |
|---|---|---|
| FSDP | `set_manual_backward_finalization(...)`、`finalize_backward()` | 读取梯度和下一轮计算前完成必要归约及清理 |
| FSDP | `finalize_backward(async_op=True)`、`GradientReductionHandle.wait()` | handle 保活缓冲区；wait 使消费者流安全 |
| FSDP | `set_keep_unsharded_storage(...)` | 稳定地址与常驻内存的权衡；缓存不能重复释放 |
| DDP | `require_manual_backward_finalization` | 每个实例独立管理尚未完成的同步 backward |
| DDP | `should_finalize_after_backward` | 指示是否必须等 backward 返回后再收尾 |
| DDP | `finalize_backward()` | 等待通信、写回 .grad、完成 reducer bookkeeping |

见 [RC4 FSDP 接口](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fully_shard.py) 与 [RC4 DDP](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/nn/parallel/distributed.py)。早期 PR 描述中出现的 `finalize_gradient_accumulation` 不是最终 RC4 应照抄的接口名。

NPU 已有基本异步 collective、Work、Future 和 stream/event。这次要证明的是它们组合起来满足新的契约。CPU 侧 Work 可返回，并不自动意味着另一条设备流已能安全消费结果；Python 引用结束，也不意味着内存可以立即复用。

此外，DDP 的 `batched_grad_copy` 本次扩展了 copy-out；`lazy_bucket_allocation=True` 使 reducer buffer 更多地按 backward 生命周期分配。两者都可复用上游框架实现。前者要看 NPU `_foreach_copy_` 是否走快速实现，后者要看分配器和 Work 保活，不能直接照搬 CUDA 上公布的性能或内存收益。

### 2.4 流水并行：不能只检查 schedule 名字

2.15 的关键增量是更细粒度地控制发起和等待：

- `finalize_gradients` 支持在外层累积边界统一收尾。
- `unshard_lookahead` 让 FSDP 参数预取穿插计算。
- `REDUCE_GRAD / WAIT_REDUCE_GRAD` 和 `defer_reduce_grad_wait` 推迟归约等待。
- `WAIT_SEND_F / WAIT_SEND_B` 明确发送完成点。
- `max_outstanding_sends` 给未完成发送设置预算。
- 发送完成后通过保留必要 autograd 信息提前释放前向输出。

见 [RC4 schedules.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/pipelining/schedules.py)。这些大部分是通用 Python 调度，可以随 torch 升级继承；但 HCCL P2P 的完成事件、发送源张量保活、FSDP cache 归还必须与动作顺序一致。已有 GPipe/1F1B 测试通过，也不能替代这些新组合的验证。

## 3. 通信与容错：2.15 新增了什么，哪些是旧 gap

### 3.1 新增公共虚接口

对固定版本头文件逐项比较，`Backend.hpp` 有 74 条虚方法记录，其中包含嵌套 `Options::clone`；`Work.hpp` 有 15 条。新增项如下，其余既有接口不能重复统计为 2.15 新增。

| 新增项 | 作用 | HCCL 对照判断 |
|---|---|---|
| Backend.isInitialized | 初始化状态查询 | 未见专门覆盖，需要核实延迟 communicator 状态 |
| Backend.startTimeEstimate | 开始估算阶段 | 未见覆盖；NCCL 仿真不自动适用于 HCCL |
| Backend.endTimeEstimate | 返回估算结果 | 同上 |
| Backend.supportsAbortHooks | 终止 hook 能力查询 | 自有 watchdog 不等于公共 hook |
| Backend.supportsCompletionHooks | 完成推送能力查询 | 未见覆盖 |
| Backend.registerCompletionHook | 注册完成回调 | 需要线程、锁和销毁生命周期设计 |
| Backend.unregisterCompletionHook | 注销完成回调 | 需要处理完成/注销竞态 |
| Work.getCompletionKey | 把提交与完成事件关联 | 基类返回 Work 地址；只有完成事件可能晚于 Work 生命周期时，才需不复用 key。无 override 本身不是缺口 |

证据：[RC4 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)、[Work.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Work.hpp)、[ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

“未覆盖”不总等于“不可用”。`isInitialized()` 默认 true；`getCompletionKey()` 默认 Work 地址；`supportsAbortHooks/supportsCompletionHooks/supportsTimeEstimation` 默认 false；直接调用不支持的估时或完成 hook 注册会明确拒绝。判断要把 capability、消费者和默认实现一起检查。原接口表的 89 条盘点不替代 §3.5 的调用与生命周期分析。

### 3.2 DeviceMesh.abort：应优先修复的桥接点

上游 `ProcessGroup::abort()` 通过 `Backend*` 调用无参 `void abort()`。HCCL 当前声明为：

```cpp
bool abort(c10::optional<std::string> abortReason = c10::nullopt);
```

C++ 的默认参数不会改变函数签名；这个方法没有覆盖上游的无参虚函数。基类默认无参实现为空，因此**从通用接口调用可能没有真正终止 HCCL communicator**。嵌套 `WorkHCCL::abort()` 属于另一个对象，不能补足该 PG 层缺口。

建议新增严格匹配并带 `override` 的桥接，内部调用带原因的终止流程，再验证 watchdog 退出、未完成 Work、错误传播和多 PG 清理。这里的工作主要在 PTA ProcessGroupHCCL 和 HCCL 生命周期，不在数值算子内核。

证据：[DeviceMesh](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/device_mesh.py)、[ProcessGroup](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/ProcessGroup.hpp)、上述 HCCL 头文件。此结论是源码契约判断，尚未进行真实设备故障注入。

### 3.3 #189359 属于既有基础，2.15 要看后续增强

之前关注的 [PR #189359](https://github.com/pytorch/pytorch/pull/189359) 不应整项记作 2.15 新特性；重配置基础已进入 2.14。2.15 应关注 shrink/grow 快路径、父通信器异步错误检查和 Store 隔离等后续增强，例如 [#199240](https://github.com/pytorch/pytorch/pull/199240)、[#199263](https://github.com/pytorch/pytorch/pull/199263)、[#196665](https://github.com/pytorch/pytorch/pull/196665)。

NPU 当前关键基础差距仍是公共 `supportsReconfigure/get_reconfigure_handle/reconfigure/getError` 契约。现有 `reinit_process_group` 不能自动解释为支持缩容、扩容、替换 rank。一个可靠实现还要管理：

- membership、全局/局部 rank、设备和通信器之间的映射；
- Store namespace、重试标识、实例 ID 和旧 Work 的代际；
- 失败后允许哪些状态继续、哪些必须重建；
- allocator、Window、FSDP shard、checkpoint 和 optimizer 状态如何更新。

NCCL2 的专有快路径只能作为设计参考。HCCL 是否有足够的底层原语要单独确认；没有对应原语时，先实现正确的重建方案再考虑快路径。

### 3.4 不应错误计入 gap 的几类情况

1. HCCL 已实现常用 collective、P2P、若干 coalesced 及自身 FlightRecorder，不是“没有通信能力”。
2. `*_single` 新名字可经 Backend 转发到旧实现，旧命名本身不是缺失。
3. C++ gather 的某个受限分支不等于 Python 公开 gather 全部不支持。
4. ANY_SOURCE、monitoredBarrier 等要明确比较 Gloo 还是 NCCL；不是所有后端都应实现相同能力。
5. HCCL 私有 window/subcomm/allocator 与公共 Window/split/allocateTensor 不是同一接口；名字相近也不是能力等价。
6. 自有 FR 能记录 HCCL 事件，不等于已接通 2.15 公共 completion hook。通用 FR 没有完成能力时可能只记录提交阶段，不能据此推算设备通信时间。


### 3.5 Backend/Work、functional 入口及诊断链的补充

以下按新增契约、默认实现和真实消费者组织。上游证据均为 RC4，HCCL 证据均为固定 PTA SHA。验收条目是后续要求，不是已经通过的用例。

#### C10D-01｜2.15 新增：HealthCheck 将 abort hook 接入健康状态和定向 dump

- **实际变化**：普通组创建与 split 组创建均安装 `HealthCheckHook`。它逐设备找 backend、按 backend 指针去重，只有 `supportsAbortHooks()==true` 才注册回调。abort 把 backend 名写入进程级 `HealthCheck.unhealthy_backends_`。控制面 `c10d_health_check` 返回 JSON；Python debug handler 汇总所有 rank 的不健康 backend，逐 backend 调用 `fr_dump_file`。它不是定期主动探测通信器的心跳，状态也不是每 PG 独立。
- **源码/API**：[HealthCheckHook.cpp:23](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/hooks/HealthCheckHook.cpp#L23)（attach，31 capability gate，35 注册，41 onAbort）；[HealthCheck.cpp:19](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/hooks/HealthCheck.cpp#L19)（置为不健康，34 控制面）；[distributed_c10d.py:3206](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py#L3206)、[split 安装:7038](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py#L7038)；[_debug_handlers.py:770](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/debug/_debug_handlers.py#L770)（C10dHealthCheckHandler）。
- **NPU 影响与证据限度**：固定 [ProcessGroupHCCL.hpp:254](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp#L254) 直接继承 `c10d::Backend`，hpp/cpp 均没有 `supportsAbortHooks/registerAbortHook`。因此继承 RC4 默认 false，HealthCheck 跳过 HCCL；这是一条可证的公共诊断链未接通，不能推导 HCCL 自有 watchdog 或故障处理不存在。PTA 已有带 reason 的 abort 和自身 FR，仍需公共 hook 桥接。
- **验收**：两 rank 故障/timeout 注入，HCCL 的实际终止前调用公共 abort hook；健康端点包含 hccl，相关 rank 的 `fr_dump_file?backend=hccl` 可产出文件；重复 abort、多个 PG、组销毁期间安全，重复 abort 应通过阻塞式 one-shot，避免诊断 dump 尚在进行时进程退出，并保留 dump 超时边界。

#### C10D-02｜2.15 新增：成功完成推送与 FR fallback，不是“所有 Work 已完成”

- **实际变化**：`CompletionHookArgs={completionKey, optional duration_ms}`；仅成功 Work 触发一次，失败/timeout 不触发。回调可能在 watchdog 线程及 backend 锁下运行，必须短、不取 GIL、不回调 backend。NCCL2 在队列 GC/finalize 时按成功状态推送，并用独立 State 的单调 key。`ProcessGroup` 将 completion/abort hook 转给默认 backend，pre/post hook 仍属于 PG。
- **源码/API**：[Hooks.hpp:84](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Hooks.hpp#L84)；[ProcessGroup.hpp:1138](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/ProcessGroup.hpp#L1138)；[WorkNCCL.cpp:219](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/nccl2/WorkNCCL.cpp#L219)；[WorkNCCLQueue.cpp:58](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/nccl2/WorkNCCLQueue.cpp#L58)（先释放队列锁，再 notify）。
- **FR 消费**：[FlightRecorderHook.cpp:200](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/hooks/FlightRecorderHook.cpp#L200) capability 为 true 才注册；[onPost:664](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/hooks/FlightRecorderHook.cpp#L664) 先关联 Work key，再在锁外用 `isCompleted && isSuccess` 补上“完成推送早于登记”竞态。没有推送能力时，收到 Work 即退役记录，但状态仍为 scheduled、无 duration，不持续轮询，也不会伪造 completed。null Work 的记录不退役。失败的未完成事实保留给 postmortem。
- **NPU 影响与证据限度**：固定 HCCL hpp/cpp 无 `supportsCompletionHooks/registerCompletionHook`，公共 FR 只能采用上述提交 fallback；HCCL 自有 Work 完成查询/事件不等于接通此推送契约。混合多 backend PG 尤其要核对默认 backend 和实际设备 backend 的对应关系；不能仅证明每个 backend 各自正常。
- **验收**：成功、失败、timeout 三种状态；完成先于 post-hook；注销并发完成；Work 提前释放；图 capture/replay；多个 backend 和 PG。无计时时不产生 duration；失败不会被改写为 completed；hook 与 GIL/backend 锁无死锁。

#### C10D-03｜修正已有表述：getCompletionKey 有可用默认值，不必一律覆盖

- **实际变化**：新增虚方法的默认实现是 `reinterpret_cast<uintptr_t>(this)`，不是 throw。只有完成事件可能比 Work 对象活得更久的 backend，才需要不复用的 key；NCCL2 的 Work 与 State 生命周期分离，所以覆盖成单调值。
- **源码/API**：[Work.cpp:200](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Work.cpp#L200)；[Work.hpp:138](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Work.hpp#L138)；[NCCL2:485](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/nccl2/WorkNCCL.cpp#L485)。
- **NPU 影响与证据限度**：HCCL 无 override 的事实成立，但单独不构成功能缺口。新增公共完成推送后才结合 HCCL 的 WorkMeta/watchdog 保活模型判断对象地址是否足够，不能机械要求代际 key。
- **验收**：压力下释放/重新分配 Work、异步回调延后到达及 reconfigure/旧 Work 清理；晚到的 key 不允许完成另一条新通信记录。

#### C10D-04｜2.15 新增：公共 FR 自动接入外置 backend，并把 backend/rank 隔离做完整

- **实际变化**：Python 创建时自动安装 FR hook，默认 buffer=2000，`TORCH_FR_BUFFER_SIZE` 优先于 `TORCH_NCCL_TRACE_BUFFER_SIZE`，0 禁用。按操作设备选择 recorder，跳过原生记录 backend；每 backend 独立 ring buffer。hook handle 必须由 `_world.pg_flight_recorder_hooks` 保活，destroy/abort/cleanup 时释放。attach 获得真实全局 membership，避免子组按 0..size-1 误标 rank 和覆盖 dump 文件。dump/reset/控制面增加 backend 选择参数；默认读取 gloo，而不是自动读取 HCCL。
- **源码/API**：[distributed_c10d.py:2908](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py#L2908)（2935-2940：若 backend creator 直接返回 PG 子类且无设备 backend，主动跳过）；[FlightRecorder.cpp:108](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/FlightRecorder.cpp#L108)、[FR hook:259](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/hooks/FlightRecorderHook.cpp#L259)（设备选择）、[remove:379](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/hooks/FlightRecorderHook.cpp#L379)（先清 PG/映射，再锁外 unregister，避免锁顺序反转）。
- **NPU 影响与证据限度**：固定 PTA registry helper 返回的是 HCCL Backend，不是替代整个 PG，[registry/distributed.py:4](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_init/registry/distributed.py#L4)，因此上游 PG 诊断路径有可继承基础。HCCL 原生 FR 和这里的公共 `FlightRecorder<c10::Event>` 是不同实例/集成，应验证公开 dump 是否能看到预期数据；不应笼统记为“需新增 FR”。实际启动成功、NPU Stream capture 查询和控制面文件输出仍未实机认证。
- **验收**：hccl + gloo 混合组、非连续/非排序子组 rank、创建首个 collective 即记录、buffer wrap/reset 不错误完成新条目、destroy 后 handle 消失；`backend=hccl` 读取和禁用 buffer 的行为；capture 时不查询未运行设备事件。

#### C10D-05｜2.15 新增：wait_tensors 对多输出共享 Work 去重，P2P 关联转向真实 coalesced Work

- **实际变化**：`_c10d_functional.wait_tensors` 非空输入，对每个 tensor pop Work（保留跨线程 registry 搜索），按 Work 指针去重，每 Work 只 wait 一次，返回 tensor 列表。Python coalesced all-reduce/all-gather/reduce-scatter 在 tracing 时用统一 wait，autograd wait 是 identity，Meta 实现非空检查，FX 标记副作用防 DCE。`batch_p2p_ops` 的 coalesced 路径不再登记单项 send/recv 的 Work；endCoalescing 返回的真实 Work 登记到所有结果 tensor，send 结果是空 placeholder，recv 结果是接收 tensor。非 coalesced 路径只登记各结果。
- **源码/API**：[ProcessGroup.cpp:497](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/ProcessGroup.cpp#L497)、[wait_tensors:540](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/ProcessGroup.cpp#L540)；[Functional.cpp:447](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Functional.cpp#L447)、[注册:758](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Functional.cpp#L758)；[_functional_collectives.py:661](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_functional_collectives.py#L661)、[1533](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_functional_collectives.py#L1533)、[1767](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_functional_collectives.py#L1767)。
- **NPU 影响与证据限度**：无需新增一个 HCCL 原语，通用层最终调用现有 Work.wait。固定 HCCL [supportsCoalescing:566](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp#L566) 为 true，[P2P:5133](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5133) coalescing 时返回 null，真实 Work 在 [endCoalescing:6851](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L6851) 生成；与新路由有明确结构对应。仍需证明 wait 的消费者流安全、recv 临时 format copy 在 end event 前完成，以及源 tensor 在 wait 前保活。
- **验收**：同 Work 多输出、部分输出丢弃、多次 wait、跨线程 wait、空列表拒绝；eager/compile/autograd；PP 批量 isend/irecv + 发送源提前释放/内存复用；registry 无残留，重复 wait 不重复工作，compile DCE 不删除同步。

#### C10D-06｜2.15 新增数值语义：MIN/MAX 反向增加第二次 SUM，PREMUL_SUM 入口支持对象

- **实际变化**：functional `all_reduce/coalesced` schema 的 reduce_op 从 str 扩为 Any（string 或 ReduceOp capsule）。MIN/MAX backward 先 SUM 所有 rank 梯度，再 SUM FP32 极值持有 mask 得到跨 rank tie_count，按持有者平均分梯度；NaN mask 要求输入与输出同时 NaN。它是组合算子：两次 SUM 通信 + 本地 mask/div/where，不是一次 MIN/MAX 就结束。coalesced 版本按 tensor 集合批量处理。支持的反向变为 sum/avg/premul_sum/min/max，product/bitwise 等明确拒绝。
- **源码/API**：[Functional.cpp:530](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Functional.cpp#L530)、[schema:566](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Functional.cpp#L566)；[_functional_collectives.py:715](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_functional_collectives.py#L715)、[backward:722](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_functional_collectives.py#L722)、[coalesced backward:964](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_functional_collectives.py#L964)。
- **PREMUL 重要边界**：使用携因子的 ReduceOp 对象（如 `dist.ReduceOp.PREMUL_SUM(0.5)`）；只给字符串 `premul_sum` 会走没有 supplement 的构造，被上游 [Types.hpp:62](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Types.hpp#L62) 内部检查拒绝。反向重用 PREMUL_SUM，因此上游 [doc:188](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_functional_collectives.py#L188) 明确按各 rank 相同的 scalar 因子理解正确反向范围，并警告 per-rank 或 tensor factor 的反向不正确。
- **NPU 影响与证据限度**：HCCL 已有 allreduce/coalesced/PREMUL scalar 基础，新增逻辑大部分继承。固定 HCCL [cpp:5222](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5222)、[coalesced:5500](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5500) 只读取 `double_factor`，没有 `tensor_factor` 消费；上游 [Types.hpp:32](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Types.hpp#L32) tensor 构造让 double_factor 保持 0.0。由此可以报告“旧 scalar-only 实现被新 functional 对象入口扩大暴露，tensor 因子前向有静态风险”，不能写 PREMUL 全部不支持。MIN/MAX NaN 的 HCCL 归约行为仍需实测，不能由 mask 修复推导后端必传播 NaN。
- **验收**：跨 rank 并列极值、全/部分 NaN、FP16/BF16 大规模并列数量、非 contiguous、coalesced 多 tensor、eager/compile/autograd；scalar 同因子前向反向对照数学参考；tensor 因子前向正确或显式拒绝；per-rank 或 tensor factor 的反向保留上游已声明边界；未支持的 reduction 反向明确报错。

#### C10D-07｜2.15 契约收紧：split 的初始化检查及 Store clone 所有权

- **实际变化**：`splitGroup` 对选定且去重的 backend 调 `isInitialized()`，未初始化时报错，要求创建时传 device_id 或先 collective。基类默认 true，仅 lazy backend 要覆盖；它不是对所有 backend 自动发现 communicator。子组 PrefixStore 现在直接包父 Store，不再在 PG 层 clone；隔离 child key 由 PrefixStore 负责，连接/timeout 隔离改由 backend 负责。Backend 文档要求需要阻塞/修改连接全局状态时先 clone。Python `_get_split_source` 要求请求 backend 与父实际 backend 匹配，防成员新建后端而非成员误做 NOCOLOR split；`lazy_init` 子组跳过自动 split。这些是正确性变化，不能仅写 lazy_init 增加一个选项。
- **源码/API**：[Backend.hpp:164](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp#L164)、[split 文档:697](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp#L697)；[ProcessGroup.cpp:228](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/ProcessGroup.cpp#L228)；[distributed_c10d.py:2805](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py#L2805)、[3008](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py#L3008)。Gloo split/merge 显式 [clone:806](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp#L806)；NCCL2 split child [409](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.cpp#L409) 不继承 enable_reconfigure，防共享 Store 上阻塞 rendezvous。
- **NPU 影响与证据限度**：当前 HCCL 没有公共 split 实现，属于已有 capability 边界。`isInitialized` 默认 true 不能单独当新增失败，也不能证明 HCCL lazy communicator 可 split；未来实现公共 split 必须同时满足初始化和 Store 契约。不要把 `Store.hpp/PrefixStore` 拼写修改、Hash/FileStore 容器查询重构统计成新的 NPU 通信接口。
- **验收**：未首发 collective 的父组、混合设备、backend 切换、lazy_init、子组非成员及相同调用顺序；并发兄弟组不同 timeout 不干扰父连接；显式重复 child name 拒绝或由调用者保障唯一；重配置组不得误共享阻塞连接。

#### C10D-08｜2.15 泛化已有能力：time estimator 从 NCCL 方法扩为 Backend 虚契约

- **实际变化**：2.14 已有 `supportsTimeEstimation`、`dist._time_estimator` 和 legacy NCCL start/end；2.15 才新增基类 start/end 虚方法、通用绑定，并将属性名改为 `_supports_time_estimate`。不支持的 backend 默认 false，直接 start/end 则 throw。支持者必须模拟 context 内 collective，不实际运行，end 返回微秒。NCCL2 先检查 communicator 已初始化，按 NCCL groupSimulateEnd 估算；Lazy/Wrapper 转发给主/被包 backend，PyBackend 寻找 `_start_time_estimate/_end_time_estimate` Python override。
- **源码/API**：[Backend.hpp:172](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp#L172)；[distributed_c10d.py:3858](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py#L3858)；[nccl2/ProcessGroupNCCLBackend.cpp:183](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLBackend.cpp#L183)；[PyBackend.hpp:223](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/py/PyBackend.hpp#L223)；[LazyBackend.hpp:116](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/lazy/LazyBackend.hpp#L116)。
- **NPU 影响与证据限度**：固定 HCCL 无这组实现，默认明确拒绝；这不阻止常规通信，不宜列为升级入口 P0。NCCL 仿真模型不能作为 HCCL 性能预测。未来可选择独立 HCCL 模型或保持 capability=false，不能仅用 host-clock 延迟冒充仿真微秒结果。
- **验收**：默认拒绝清晰；若支持，模拟期不更改 tensor 数据/不发设备通信，初始化拓扑匹配，单位统一，eager/Lazy/Wrapper/Python backend 行为一致；估计与实测误差单独说明。

#### C10D-09｜2.15 Python 扩展：PG reconfigure trampoline；nccl4py 是 CUDA 实现

- **实际变化**：PyProcessGroup 新增 `supportsReconfigure/get_reconfigure_handle/reconfigure` override。capability 是 Python property，先比较继承 descriptor，再用 thread_local guard 防 property 内 `super()` 重新进入虚调用。PyBackend 的本次新增是 estimator 委托与属性更名。Python Work/PyWorkHolder 的 RC4 只转发 wait/getFuture，保活 Python 对象；这部分不是 2.15 才新增完整状态转发。
- **源码/API**：[PyProcessGroup.hpp:94](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/py/PyProcessGroup.hpp#L94)、[PyWork:17](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/py/PyProcessGroup.hpp#L17)、[holder:65](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/py/PyProcessGroup.hpp#L65)；[nccl4py/backend.py:30](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_nccl4py/backend.py#L30)（CUDA event wait、多 stream future）、[CUDA 限制:140](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_nccl4py/backend.py#L140)、[注册:557](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_nccl4py/backend.py#L557)（devices=[cuda]）。
- **NPU 影响与证据限度**：HCCL 本体是 C++ Backend，不能因为新增 Python NCCL backend 而判 NPU 必须同名移植。若未来采用 Python HCCL backend，则需核对 GIL、holder 生命周期、wait/future 的流语义与公共 hook 能力；这里只给扩展契约审计，不对当前 NPU 作额外缺失声明。
- **验收**：Python capability 继承/override/super() 不递归、None/Work 返回、Python对象回收、reconfigure 异步 Work 生命周期；CUDA nccl4py 作为适用性说明；NPU 扩展只有明确要使用该机制时才列实现任务。

#### C10D-10｜2.15 实际路由变化：all_gather_object 改为两次 single-buffer all-gather

- **实际变化**：原先对 sizes 和 payload 构造多个输出 view 并调用 list all_gather；RC4 两步均调用 `all_gather_single`，最后 chunk 反序列化。它仍是组合算子：序列化 → sizes all-gather → padding → payload all-gather → 反序列化；改变的是 buffer/入口，不是新增底层 collective。
- **源码/API**：[distributed_c10d.py:4484](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py#L4484)；[Backend.hpp:423](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp#L423) 新名转旧 `_allgather_base`；固定 [HCCL.hpp:649](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp#L649)、[实现:6321](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L6321)。
- **NPU 影响与证据限度**：有基类 forwarding 和 HCCL 旧入口，缺少新名字 override 不是 gap。缓存中的 PTA Python 文件只定义 `_gather_object`，不能据此认定所有全局 monkey patch 均已检查；最终公开 all_gather_object 是否被别处覆盖仍应看固定 distributed_patches。实际 NPU 路由若继承上游，要验证 int64 sizes、uint8 payload、.max().item 的同步开销，而不是继续只测旧 list all_gather。
- **验收**：空/极小/大且不同长度对象、非连续 rank 子组、weights_only 解码、uint8 buffer 生命周期、NPU设备选择与 mixed backend，结果一致及错误边界不变；上游入口或实际 patch 二者明确选定后再验收。

#### 诊断与 Store 的既有基础及变化边界

- **2.15 HookOpName/离线 FR 增量**：dispatcher 不再把 allreduce_coalesced、allgather base/coalesced、reduce_scatter base/coalesced、alltoall base 全折成 family。见 [Hooks.hpp:16](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Hooks.hpp#L16)、[Ops.cpp:240](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Ops.cpp#L240)、[PrivateUse1 注册:323](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Ops.cpp#L323)。离线 analyzer 支持 nccl2/nccl-lazy/c10d/custom backend；未知 backend 名仅警告、仍校验 op；ANY_SOURCE 用未知源匹配、非均匀 all_to_all_single 改按全组总量校验，gather/scatter 接受 flat 或 caller-list buffer。见 [types.py:429](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/flight_recorder/components/types.py#L429)、[571](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/flight_recorder/components/types.py#L571)。NPU 的工作是用真实 HCCL dump 证明字段/操作名/子组 membership 能被新 analyzer 消费，避免误报；无须把各解析修复当作 HCCL 原语缺失。
- **NanCheck 是旧基础**：`NanCheckHook.cpp`、`NanCheck.cpp`、`NanCheck.cu` 在 2.14→RC4 没有净变化。TORCH_DIST_NAN_CHECK 仍在 PG pre-hook 检查发送侧浮点输入（broadcast/scatter 只 root），调用 dispatcher `c10d::check_for_nan`。不能把 HealthCheck 的新链条和既有 NaN 检查一起统计为新增。固定缓存未覆盖全部 PTA dispatcher 注册，是否有 PrivateUse1 check_for_nan 不作缺失判断，标待验证。
- **Store 表面变化**：Store.hpp / PrefixStore cpp/hpp / HashStore.hpp 为语法拼写修正，HashStore/FileStore 多数容器 find/contains 重构；有迁移意义的本次 Store 变化主要是上面 C10D-07 的 split ownership，以及原报告已覆盖的重配置 namespace / 独立连接。
- **仍是既有 gap**：公共 abort 签名匹配、membership reconfigure/window/split 基础、HCCL 标准 allocator 接口；2.15 新消费者可以提升优先级，但不能把所有历史 gap 重新数为 2.15 新增。

## 4. TP、CP、EP 与 checkpoint 的迁移判断

| 能力 | Ascend 当前证据 | 2.15 重点 |
|---|---|---|
| DTensor/TP | 有 tensor 策略、TP style 测试及白名单 | 空 shard、动态 shape、图捕获拓扑、unbind 别名 |
| FSDP+TP/HSDP | 有 FSDP2 和分布式 state_dict 路径 | 新梯度精度、多个通信组、异步收尾、重新分片恢复 |
| CP | 有 NPU attention 替换和 ring/context parallel 实现 | 不能把 CUDA 的 mask/变长/compile 组合默认视为 NPU 支持 |
| EP/MoE | 有 NPU 自定义 MoE 算子和 DTensor 策略 | TokenSwitch 的布局、索引和 combine 语义适配 |
| symm_mem | 有 NPUSHMEM 分配及映射 | barrier/put_signal/wait_signal 等仍有未实现路径 |
| DCP | 有上游通用存储层和 NPU 测试入口 | Fsspec 公开 API、异步 staging、保存时并发训练 |
| transport/NIXL | 2.15 有独立 transport 抽象 | 参考 NIXL 实现显式面向 CPU/CUDA；NPU 需独立适配 |

CP 尤其需要逐配置判断。已读取的 NPU 路径主要针对 4D BNSD，若使用 pse、padding_mask、prefix、实际变长长度、sink 或不同 sparse_mode，就不能只把设备字符串换成 npu。eager 可用也不自动证明 torch.compile 可用。

EP 则应先复用 NPU 已有 MoE 能力，确认输入输出布局、padding、空 expert、top-k index 类型和梯度契约。若目标是上游 TokenSwitch 的相同零拷贝 fast path，则需要进一步补足 Window/对称内存/信号同步能力，属于 PTA 与 HCCL/NPUSHMEM 联合工作。


### 4.1 CP：真正的 2.15 更新与已有算法边界

CP 核心五个文件及相邻 local_map/register_sharding 的 2.14→RC4 净差分中，只有 `_context_parallel/_attention.py` 修改。新增重点是 #198250 与 #188766；轮转、负载均衡、自定义通信及分片框架不能全部重复算成新功能。

| 候选 | 版本归属 / 具体变化 | 固定源码证据 | NPU 影响与证据限度 | 建议验收 |
|---|---|---|---|---|
| **实际 BlockMask 块大小（P1，新增修复）** | #198250：`_context_parallel_buffers` 传入 `buffer.BLOCK_SIZE`；`_create_cp_block_mask` 使用实际 Q block size 检查整除、改写 Q 索引，并保留 `(Q block, KV block)`。修复此前硬编码默认 128，含 `(256,128)` 非方形 mask 场景。 | [RC4 _attention.py L1173](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1173)、[L1232](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1232)、[L1326](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1326)；[新回归测试 L627](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/test/distributed/tensor/test_attention.py#L627)。 | 通用 Python 修复可随上游继承；这是 FlexCP mask 生成逻辑，不等于 PTA 所有 FlexAttention lowering、非默认 block 或任意 load-balancer 组合已可执行。PTA 的 NPU SDPA ring 路径也不应被误写成这次新实现。 | 2/8 卡；`(128,128)/(256,128)`；dense mask 对全局 mask 的 Q 分块；输出/梯度与单卡参考；合法/非法 Q_LEN。仍要求 `Q_LEN % (CP size * Q block size)==0`。PTRR 另有等 Q/KV block 限制，不可用非方形测试宣称 PTRR 全支持。 |
| **FlexCP + load balance + AOT FX（P1，新增修复）** | #188766：单 batch rearrange 索引用 `squeeze(0)` 替代 `[0]`，避免 functionalized make_fx 捕获 FunctionalTensor 常量后区域 Inductor 重追踪报错；`tree_flatten(..., is_leaf=lambda x: isinstance(x, BlockMask))` 防止调用方注册 BlockMask pytree 后分解成多个 leaf，导致 seq_dims 数目不匹配。 | [RC4 _attention.py L1266](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1266)、[L1488](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1488)；本地 commit `53126a784b3` 明确列出 FunctionalTensorMode 与 seq_dims 两个报错。 | 共享上游 shard/mask 逻辑能获益；PTA 已有 graph-friendly stats/autograd handler 设计，源码设计不构成 NPU TorchTitan/AOT FX/区域编译运行通过的证明。 | load balance 开关；索引 shape `(1,S)/(B,S)`；BlockMask 注册为 pytree 的调用方；functionalized make_fx→目标编译后端重追踪；eager/compile 前后向一致；无 FunctionalTensor/seq_dims 报错。 |
| Rotation / ring / restore（既有基础） | `set_rotate_method("allgather")` 或 `set_rotate_method("alltoall")`、`_AllGatherRotater`、`_AllToAllRotater`、`context_parallel/context_parallel_unshard` 在 V14 已存在；V15 此路径没有功能净差分。allgather 首次通信汇总 KV；alltoall 使用 functional `permute_tensor` 轮转。 | [RC4 _attention.py L253](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L253)、[L273](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L273)、[L1719](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1719)。PTA [import 上游算法 L12](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py#L12)、[前向 L623](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py#L623)、[反向 L725](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py#L725)。 | NPU 通过上游算法+NPU op 承接，非“没有同名上游目录”。functional collective 等待、HCCL 两种轮转及多机组合仍需实测。 | 两种 rotation；causal/noncausal；restore 顺序；前后向；TP×CP 多维 mesh；多机与通信计算重叠。 |
| Head-tail / per-document / PTRR（既有基础） | 三种 load balancer 均在 V14；文件 V14→V15 完全相同。head-tail 与 per-document 要求长度是 `2*world_size` 的倍数；PTRR 用非稀疏 KV 块数估算工作，要求 Q/KV block 相等、任务数可整分，并要求各 head mask 相同。 | [RC4 _load_balancer.py L87](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L87)、[L176](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L176)、[L300](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L300)、[L458](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L458)。 | 通用 reorder 算法可继承；不能从类存在推断 attention kernel 接受全部 mask，也不能把这些旧限制当 2.15 新增 gap。 | 混长 documents、batch 相同/不同索引；重排-恢复互逆；每 rank 布局；合法与非法整除条件；性能用真实 mask 的工作量与端到端时间确认。 |
| Custom op / CP sharding rules（既有基础） | `cplib::flex_cp_allgather` 及 backward 在 V14；前向两个 all_gather，反向两个 sum reduce_scatter；两个 custom op 均有 fake 实现，前向注册 autograd 并调用反向 custom op。CP sharding rules 暂时启用 SDPA `Shard(2)`，退出恢复 flash/efficient/cuDNN 原策略。两个文件 V14→V15 完全相同。 | [RC4 _cp_custom_ops.py L8](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_cp_custom_ops.py#L8)、[L36](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_cp_custom_ops.py#L36)、[L86](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_cp_custom_ops.py#L86)；[_sharding_rules.py L275](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_context_parallel/_sharding_rules.py#L275)。 | PTA 安装 `npu_fusion_attention_v3` / grad handler 与 NPU CP 策略，并注册/恢复原生 CP 策略；这是正面源码承接证据，仍不认证 kernel 语义/编译 lowering。 | CP 启停幂等、退出原策略恢复；functional collective/fake shape/autograd；async wait；CP 外 SDPA 不意外获得序列分片策略。 |
| local_map / register_sharding（既有邻接接口） | V14→V15 两文件完全相同。`local_map` 解包局部 tensor、可校验/重分片输入及 grad placement、可选 SPMD 检查；`register_sharding` 把自定义策略接 DTensor。不是本次新增 CP 功能。 | [RC4 _func_map.py L218](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_func_map.py#L218)、[L414](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_func_map.py#L414)；[_register_sharding.py L23](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_register_sharding.py#L23)、[L128](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/tensor/experimental/_register_sharding.py#L128)。 | PTA MoE 正在复用 register_sharding。未在报告引用是覆盖证据缺口，不是 API/NPU 功能缺失证明。 | 自定义 attention/MoE 输入输出 placement；grad placement；eager/compile；启停恢复。按实际使用接口选择测试，避免为未使用 SPMD 开关增加迁移任务。 |

#### NPU CP 的既有承接与限制

固定 PTA [_attention.py L2–12](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_attention.py#L2) 替换上游 dispatcher 注册/注销函数；[_npu_attention.py L70](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py#L70) 明确限定 4D BNSD；[L117](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py#L117) 列 pse/padding_mask/prefix/actual_seq_qlen/actual_seq_kvlen/sink；[L150](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py#L150) 限 full 与 causal sparse_mode 1/2/3；[L1002](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py#L1002) 安装 handler/策略并保存退出状态。因此不能笼统写 NPU 无 CP，也不能由 ring SDPA 已适配推断 FlexCP 任意 mask/AOT 路径已认证。

### 4.2 EP/TokenSwitch：路由布局、梯度与可选零拷贝

TokenSwitch/flat 路由及自动微分在 2.14 已存在。本次需同时更新调用方签名、适配子类和 expert-major 数据契约。`TokenSwitchNCCL` 是具体 CUDA/NCCL 实现，普通指针和窗口路径并存，不能把整个通用 EP 接口都解释成必须依赖对称内存。

| 候选 | 版本归属 / 具体变化 | 固定源码证据 | NPU 影响与证据限度 | 建议验收 |
|---|---|---|---|---|
| **expert-major / required layout（P1，新增扩展）** | #187784：`Routing.layout`、`create_routing(..., *, layout)`、新抽象 `_alloc_dispatch_outputs`。Python 只接受 `flat` 和 `expert_major`；HT expert-major tokens 仍二维 `(max_recv,H)`、weights 一维 `(max_recv,)`、idx 为 None；flat weights/idx 二维。C++ bindings 有 RANK_MAJOR 枚举，不等于 Python TokenSwitchNCCL 已支持该字符串。 | [RC4 _token_switch.py L108](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L108)、[L211](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L211)、[L227](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L227)、[L342](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L342)、[L366](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L366)。[HT expert-major 测试 L412](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/test/distributed/test_token_switch.py#L412) 要用户在 combine 前乘一维 routing weights。 | PTA 有 [permute L8](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/_moe_ops.py#L8)、[unpermute L79](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/_moe_ops.py#L79) 及梯度策略；这证明局部 MoE/DTensor 基础，不能据该文件宣称跨 rank dispatch/combine 或 TokenSwitch 适配层已经完成。建议独立 NPU TokenSwitch/语义适配层复用已有算子与 HCCL，不把 HCCL PG 传给 NCCL 类期待自动切设备。 | 两种 layout；必填/非法 layout；tuple 中 None；多 local experts、top-k>1、非均匀/零 token expert、padding；routing weights 应用一次；dispatch/combine 数值和梯度；新抽象方法的自定义子类兼容。 |
| **NCCL symm_mem 可选零拷贝（P1/P2，新增 fast path）** | #187785：`make_ep_tensor` 对 symm_mem tensor rendezvous 后 dynamic_cast 为 NCCLSymmetricMemory，取 `ncclWindow` 与视图相对 base 的 offset；不满足则普通 device-pointer 路径。dispatch 输入/输出 tokens，以及 combine 输入 expert_tokens 有 window 分支；weights/idx 与 combine 输出仍普通 EpTensor。没有提供 out 的 Python allocator 用 new_zeros，不能自动等同于窗口分配。 | [RC4 nccl_ep.cu L41](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_ep.cu#L41)、[L63](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_ep.cu#L63)、[L217](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_ep.cu#L217)、[L249](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_ep.cu#L249)；[显式/隐式 rendezvous 测试 L464](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/test/distributed/test_token_switch.py#L464)、[L524](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/test/distributed/test_token_switch.py#L524)。 | 明确是 CUDA/NCCL 具体实现；仅有 NPUSHMEM malloc/ptr 不能触发其 NCCL window 分支。NPU 若追求等效零拷贝需定义可注册设备内存/offset、remote 访问、完成/流同步及保活契约；并非所有通用 TokenSwitch 必須先补对称内存。NPUSHMEM 的信号缺口由通信项独立列证，EP C++ 此处没有直接调用其 barrier/put_signal/wait_signal，不能以此单独推导 TokenSwitch 数值路径必失败。 | 普通 buffer 对照与 symm buffer；同 PG 隐式/显式 rendezvous；offset view；input/output分别资格；跨机、buffer 复用/释放；实际 copy 数、通信重叠、端到端吞吐。追求零拷贝时要求测量/trace 证据。 |
| **既有 autograd 的布局感知分配扩展（2.15 配套变化）** | dispatch 自动分配改为 `_alloc_dispatch_outputs`，允许 weights/idx 为 None；combine backward 的输出分配也扩展为 layout-aware。完整接收缓冲区、切回原 expert 输入长度、保持原 dtype 及 dispatch/combine 自动微分均已在 2.14 存在，不重复算作新增。 | [RC4 _token_switch.py L120](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L120)、[L176](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L176)、[L198](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L198) | 适配新的抽象分配方法及可选输出；不能用 flat 的固定 tuple/dtype 逻辑处理 expert-major。out= 和 routing metadata 的旧梯度边界仍须保留。 | 完整缓冲区与切片输入、top-k>1、空 expert、自动分配/out=、每项输入梯度形状/dtype，以及权重只应用一次。 |
| **flat int64 索引（P1，2.15 中途回归修复）** | #195985 修复新 allocator 的 int32 回归，RC4 flat 自动分配的输出索引显式使用 int64；V14 使用 routing.topk_idx.new_zeros 且测试已用 int64。不是首次引入 int64 输入能力。 | [RC4 _token_switch.py L363](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L363)、[测试 L230](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/test/distributed/test_token_switch.py#L230)；[V14 L124](https://github.com/pytorch/pytorch/blob/2b3ec34829036a65cd9d1398ea72a0167dc37470/torch/distributed/_token_switch.py#L124)。 | 适配层按最终 dtype 契约；不同 NPU kernel 若要求其他 index dtype，可在边界安全转换并验收范围/成本，不能只改 tensor 标签。未深审所有 MoE kernel 配置，具体 kernel dtype 限制仍待验证。 | flat 自动分配/用户 out 的 index dtype；top-k>1；索引边界；roundtrip/梯度；转换开销。 |
| **DSO 共享 NCCLDevCommManager（P1，上游修复）** | #193942：get() 从 inline header 移到 libtorch_cuda 中的独立 cpp，避免 `-fvisibility-inlines-hidden` 让 torch._nccl_ep DSO 拿到另一张空 registry，找不到 ProcessGroup/hook 注册。registry/设备通信器基础已有，本次是跨DSO可见性修复。 | [RC4 nccl_devcomm_manager.hpp L37](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.hpp#L37)、[新 cpp L11](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.cpp#L11)；[EP 查询 L104](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_ep.cu#L104)。 | 设备专属 NCCL 修复不能直接登记为 HCCL 当前缺陷。NPU 若引入独立 EP extension/共享 registry，应验收同一进程的注册可见性、生命周期与多设备隔离；未见固定 PTA 对应 registry 深审，不作缺失结论。 | PG 初始化→extension查到同一 communicator；多设备/多PG；销毁重建；静态/动态链接与独立 DSO。 |
| TokenSwitch / flat / autograd / NCCL HT（既有基础） | V14 已有 TokenSwitch/TokenSwitchNCCL、Routing、dispatch/combine、自动分配与 out=、两方向 autograd、NCCL EP 动态导入。RC4 C++ 仍硬编码 HIGH_THROUGHPUT，未提供 LL 算法选择。docstring 中 LL+expert-major 注释不构成可用 LL 类/参数。 | [V14 _token_switch.py L195](https://github.com/pytorch/pytorch/blob/2b3ec34829036a65cd9d1398ea72a0167dc37470/torch/distributed/_token_switch.py#L195)、[L281](https://github.com/pytorch/pytorch/blob/2b3ec34829036a65cd9d1398ea72a0167dc37470/torch/distributed/_token_switch.py#L281)；[RC4 nccl_ep.cu L134](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_ep.cu#L134)；[_token_switch.py L276](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py#L276)。 | 2.15 重点是新契约与 fast path；不能称首次提供 EP 或 MoE。out= 路径无 autograd、topk_weights 是无梯度 routing metadata，在 NPU 适配中需保留。PTA unpermute grad 策略允许 probs grad，若复用需明确哪些梯度属于 TokenSwitch 接口外的专家计算。 | 自动分配/out=分别验证；完整 buffer 与slice combine 输入梯度形状；routing 句柄/metadata 保活；不要把现有 top-k=1 CUDA用例代替完整 NPU矩阵。 |

### 4.3 对称内存：协议、安全性及设备 fast path 更新

RC4 的 Python `_symmetric_memory` 为 7 文件，其中 1 修改；C++ `c10d/symm_mem` 为 40 文件，其中 5 新增、22 修改。11 个重要更新如下，同一 devicecomm 修复与 EP 共用，不重复计为两个功能。已 revert 的 `all_gather_offset` 与 symm_mem watchdog 接合不列为 RC4 保留能力。

#### S1 · 就绪检测与 XPU MemPool 扩展（P2，通用发现契约+设备扩展）

**API与2.15更新：** `is_symm_mem_enabled_for_group()` 改为检查当前 accelerator 的 allocator/backend 和 PG注册状态，不再仅检查旧 `enable_symm_mem_for_group()` 的 Python Store缓存；旧 enable 在2.14已经 deprecated，弃用本身不是2.15新增。另将 implicit MemPool 白名单从 CUDA 扩为 CUDA/XPU，并用 `torch.get_device_module(device).use_mem_pool/MemPool`，仍要求 `use_on_oom=False, no_split=True`。PR #193115/#197065。

**源码/条件：** [V15入口86–103](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_symmetric_memory/__init__.py#L86)、[白名单2155、empty2235、get_mem_pool2384–2428](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_symmetric_memory/__init__.py#L2155)。

**NPU影响与限度：** PTA已向 PrivateUse1 注册 NPUSHMEM allocator（[A cpp279–285](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.cpp#L279)），因此通用“可发现”判断可能返回True；这不证明 signal、fused kernel 或 MemPool均可用。NPU没有进入上游 implicit pool 白名单，不能据此断言 PTA 没有任何NPU MemPool。PTA allocator/构造仍调用 `get_group_info("0"/group_name)`（A cpp45–47、190），而新的发现逻辑不填充该旧缓存，需核查实际初始化消费者。

**验收：** 不调用旧 enable 的 NPU allocate/rendezvous；当前 accelerator及未注册/已销毁PG；显式和implicit pool选路、跨rank分配次序、no_split条件。初始化失败当前仅为候选风险，未经实机或完整PTA初始化链证明。

#### S2 · PG/device 范围的信号操作跨流排序（P1，修订原T15-030）

**2.15更新：** 2.14 CUDA集体只有多流警告且要求调用者串行；RC4新增 `GroupStreamGuard`，以 **PG对象身份+device** 为键，mutex覆盖launch，切换流时Event wait，退出时Event record。弱PG引用处理销毁/重建。不同channel分离信号，不再为这些内置操作提供跨流并发。PR #195947。

**源码/实现条件：** [GroupStreamGuard.hpp17–40](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/GroupStreamGuard.hpp#L17)、[cpp83–157](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/GroupStreamGuard.cpp#L83)。应用于 `CUDASymmetricMemory` 对象的 barrier/put_signal/wait_signal、CUDASymmetricMemoryOps 的6处集体（195/295/417/628/881/1019）、NCCL barrier及 `nccl_extension` 特定值信号操作（192/216）。**明确不覆盖 NVSHMEM、ncclPutSignal/ncclWaitSignal、用户raw signal pad kernel。** 同一capture context可建立图内依赖，跨capture context跳过wait并debug log，不保证不同图上下文间顺序；record错误会清除上次流状态。

**NPU影响与证据限度：** CUDAEvent/CUDAStream guard不自动作用于NPUSHMEM。A cpp128–151明确 barrier/put_signal/wait_signal 未支持；这个NPU基线缺口在2.15之前就存在，2.15新增的是上游排序/覆盖契约。需设备事件和流语义等价实现或限制该fast path，不能称“给HCCL设置backend即可继承”。

**验收：** 同PG不同stream/channel交错、两个host线程、不同PG并发、PG销毁/重建；图内fork/捕获重放及跨capture边界；按S6测试已声明支持的NPUSHMEM信号集合。原条目应将主源码链接从Python入口换为guard cpp/hpp，并保留不覆盖的范围。

#### S3 · StoreExchange 序号改按组/Store隔离（P1候选，值得独立新增）

**2.15更新：** CUDA/NCCL/NVSHMEM公共 `StoreExchange` 不再共享进程全局 seq_id；按每个组的Store对象身份记录计数，weak reference处理Store重用并以mutex保护。修复有rank不参加某子组rendezvous后，后续组键序号失配。**不使同组并发rendezvous安全**，各rank仍须同一顺序逐次发起。PR #196350。

**源码：** [V15 CUDASymmetricMemoryUtils.hpp134–229，next_seq_id200](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.hpp#L134)。

**PTA具体证据：** [A NPUSymmetricMemoryUtils.hpp17–58](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/symm_mem/NPUSymmetricMemoryUtils.hpp#L17)仍 `seq_id_++`，不是按Store计数；[A NPUSHMEM cpp14、45–56](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.cpp#L14)用一个静态 NPUStoreExchange 做各组rank映射。可定位为“同类风险候选”，不能静态直接写成所有子组已失败。

**建议/验收：** 在PTA同类Store实现评估按Store隔离；测试重叠但成员不同的组A=[0,1]、组B=[1,2]按不同参与序列rendezvous，反向顺序、多个组反复销毁/重建、Store名字复用与并发拒绝/序列规则。

#### S4 · CUDA multicast barrier 新算法及初始化共识/回滚（P2设备fast path，P1故障正确性）

**2.15更新：** 有multicast映射时 `CUDASymmetricMemory::barrier` 采用单线程 multimem release increment→本地acquire wait→计数减world_size；无multicast仍用既有CAS barrier。multicast setup新增RAII：export失败发invalidator；所有rank在import/add阶段和bind/map阶段分别交换成功状态，全组一致降级并释放句柄/映射/FD；rank0创建引用直到所有ranksetup完成才释放。优化/修复分别 PR #192861/#195596。

**源码/条件：** [V15 CUDA barrier178–217](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory.cu#L178)、[multimem辅助176–257](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory-inl.cuh#L176)、[MulticastSetup569、init_multicast759–841](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory.cu#L569)。CUDA driver+multicast编译能力及设备支持；ROCm/不支持multimem指令编译分支不可调用该helper。DMAConnectivity/CudaDMAConnectivity是2.14既有基础，此处净差分不等于新增通用DMA detector。

**NPU影响/限度：** A cpp118–126明确 NPUSHMEM对象 multicast=false/null，allocator has_multicast_support还抛未支持（258–262）。不能照搬NVLS/PTX优化；可复用“两阶段全组同意后发布、失败资源清理”的设计。是否需要NPU类似multicast由硬件/runtime能力与具体需求决定。

**验收：** 支持/禁用multicast下正确性、反复barrier/channel；任意rank export/import/add/bind/map注入失败，全组一致回退且无hang、无FD/映射泄漏；无需把CUDA硬件优化当NPU必达同名API。

#### S5 · CUDA/NCCL/NVSHMEM释放等待与故障降级（P1生命周期）

**2.15更新：** 公共 `should_skip_cuda_cleanup(device_idx)` 在释放前 device synchronize；finalizing 时直接跳过，捕获 CUDA AcceleratorError 时告警并跳过。CUDA VMM析构unmap/unbind/release由throw改warn；NCCL/NVSHMEM分配和peer资源析构同用公共判断。NVSHMEM `free` 同时清除落在该分配范围内的rendezvous缓存，避免地址复用后陈旧size/peer mapping。PR #198306/#196003。

**源码：** [V15 Utils.cpp20–36](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.cpp#L20)、[CUDA析构49–76](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory.cu#L49)、[NVSHMEM free483–502](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemory.cpp#L483)。

**NPU影响/限度：** A cpp19–29仅finalizing检查后 `Aclshmem_free`，cpp208–222按精确ptr清缓存。不能从无显式NPU synchronize就断定Aclshmem_free异步/不安全，它可能由runtime完成必要同步。需核查NPUSHMEM运行时释放契约和view/interior-pointer支持；上游CUDA专属错误检测函数不可直接继承。

**验收：** 未完成device work时释放、多stream下最后一个引用销毁、设备故障/进程退出、重复地址复用、子view的旧rendezvous cache；故障清理必须保持可诊断且不得析构terminate。

#### S6 · NVSHMEM barrier/put_signal/wait_signal 从TODO成为P2P实现（P2条件能力）

**2.15更新：** 通过新增 NVSHMEMSymmetricMemoryKernels.cu/hpp 复用CUDA CAS signal-pad kernels；检查rank/channel、timeout。**仅支持direct load/store可达peer（NVLink/P2P）；网络peer显式NYI并抛错**。PR #192579。NPUSHMEM信号缺口是已有基线，不该把这个新增误写为2.15新增HCCL原语。

**源码：** [V15 NVSHMEM对象274–322](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemory.cpp#L274)、[新launchers9–59](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemoryKernels.cu#L9)。

**NPU影响/证据：** A cpp78–82的signal-pad及device pointer构建仍TODO，cpp128–151三个方法明确未支持。allocator+peer pointer已有，不能推导信号/屏障已完成；也不能因NPU没有NVSHMEM专名就说无SHMEM基础。

**验收：** 明确NPU支持的peer拓扑；put→wait数据可见性、barrier、channel/rank边界、超时；网络peer成功能力或一致的明确拒绝；如要多流并发需额外处理（S2不覆盖NVSHMEM）。

#### S7 · NVSHMEM分配signal-pad清零竞态（P1，#196546）

**2.15更新/条件：** `nvshmem_malloc`已暴露分配，先current stream memset、stream synchronize，再 `nvshmem_barrier_all`，使peer不能在对方清零落地前发signal。文档同步明确NVSHMEM empty allocation是backend依赖的collective，每rank必须同次数/同顺序，不可继续一概说“empty非collective”。

**源码：** [V15 NVSHMEM cpp455–467](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemory.cpp#L455)、[SymmetricMemory.hpp174–184](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp#L174)。

**NPU限度/验收：** A NPUSHMEM当前尚未完成pad，不能写成可直接搬一处memset修复。完成pad协议时必须一起规定分配的collective性/发布屏障，并测不同rank延迟、首次signal、重复分配/重放、不同尺寸和次序的拒绝/超时。

#### S8 · NVSHMEM A2AV扫描/offset竞态及tile API版本适配（P1数据正确性，设备实现）

**2.15更新：** `prefixSum_warp`只在tid<n写，初始化无split tile和未写lanes的shared arrays；将out_splits_offsets的最终source offset写出拆成独立kernel，避免旧allToAllV_2d的一个block改写其他block仍读取的同一scratchpad。all_to_all_vdev_2d与offset两入口都有后续launch。PR #192300。同时 NVSHMEM_VENDOR_VERSION必须定义，>=30519切换 `tile_sum_rooted_reduce_block`，与3.7.2升级匹配（#194279）。

**源码：** [V15 nvshmem_extension.cu516–543、588–596、659–713](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu#L516)、[后续launch860及1000](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu#L860)、[tile1044](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu#L1044)。

**NPU判断/验收：** 此为CUDA/NVSHMEM具体kernel修复，不是新的通用c10d collective API；NPU自有MoE实现是否同类算法须另读其kernel，当前待核实。用空expert、nsplits<warp、极不均匀splits、padding/major_align、多个blocks反复dispatch对照输出offset与数据、数值/梯度；不要把2.14已有A2AV、tile/team管理算新功能。

#### S9 · NCCL host-side CFT端点查询（P2特定硬件能力）

**新增API：** rendezvous handle.`get_peer_cft_handle(peer)`、`get_multimem_cft_handle()` 返回(le_id, byte offset)，供自定义kernel使用device侧ncclCft put/get/reduce，无需先造ncclDevComm。PR #191685。

**源码/条件：** [V15 NCCLSymmetricMemory.cu480–529](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.cu#L480)、[nccl_dev_cap.hpp42–50](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_dev_cap.hpp#L42)、[Python绑定init.cpp1533–1552](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/init.cpp#L1533)。要求 NCCL>=2.31.2、非 ROCm device 支持及 CFT 硬件。无需创建 devicecomm 的路径要求 communicator 启用 host_cft_mode；否则预先创建 CFT-enabled ncclDevComm 也可建立查询所需端点。multimem 另需 NVLS，first multimem query 可能 collective。**handle只属于rendezvous的PG，同分配不同PG的handle不能混用**，use时不检查错组。

**NPU影响/验收：** 明确NCCL设备专属，非要求PTA同名模拟的普遍功能缺口。若产品需要NPU单边device通信，由HCCL/NPUSHMEM/CANN提供等效能力并认证组/地址契约。测支持栈、功能关闭、错组隔离、offset寻址、first-call各rank一致；不能仅替换NCCLConfig或backend名称。

#### S10 · devicecomm注册跨DSO共享（P2，EP与对称内存共用依赖）

**2.15更新：** `NCCLDevCommManager::get(device)`从inline头文件移到libtorch_cuda的cpp，避免visibility-inlines-hidden使独立torch._nccl_ep DSO拥有另一个空registry，看不见PG/hook已注册comm。PR #193942。

**源码：** [V15 hpp37–45](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.hpp#L37)、[cpp11–22](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.cpp#L11)。external NCCL comm注册wrapper和hook bridge是2.14已有，非2.15新增。

**NPU限度/验收：** 这是NCCL链接组织修复，不能据此推断PTA有相同DSO bug；NPU若建类似devicecomm registry应保证跨库单一状态、设备隔离及PG销毁撤销。TokenSwitch API/布局变化见 §4.2；本节只说明zero-copy路径共用allocator/rendezvous/window和comm registry。

#### S11 · ROCm intra-node拓扑依赖调整（P3设备构建，非NPU迁移gap）

源码在 `ROCM_VERSION >= 71400` 分支直接绑定 build-time amd_smi；较老版本保留dlopen路径。见 [V15 intra_node_comm.cpp55–99](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/intra_node_comm.cpp#L55)，PR #192520。其one/two-shot allreduce算法与topology判断非本版新增；NPU无需承接AMD库迁移。NPU拓扑/通信优化另按真实设备路径验证。

**同名信号 API 的边界：** NVSHMEM 对象成员 `barrier/put_signal/wait_signal` 的 P2P 实现，与 Python tensor 级 `symm_mem.put_signal(src, hdl, peer)` / `wait_signal(hdl, peer)` 不同。后者 RC4 仍只分派 NCCL，不能根据前者已经实现就宣称 Python 信号 API 全后端或全网络可用。[RC4 Python 信号入口](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_symmetric_memory/__init__.py#L2517)。

### 4.4 独立 transport：全部新增接口与生命周期

`_transport` 的 11 个文件均为 2.15 新增，包含公共 API、registry、Store bootstrap、描述符序列化、Work、CUDA stream 桥及 NIXL memory/transport/work。以下六组契约覆盖这些文件，独立于 c10d/HCCL collective backend。

#### TR1 · registry + one-sided API（P2按需求）

`register_transport/available_transports/new_transport`提供进程注册或 `torch.distributed.transports` entry point发现，名字小写、可控replace，factory必须得到Transport且supported；后端选中才import。NIXL内置entry point在 [V15 pyproject.toml758–759](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/pyproject.toml#L758)。[registry20–69、72–144](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/_registry.py#L20)。

`Transport.bind/connect/register_memory/read/write/read_async/write_async/unregister_memory/close`是独立单边 **byte-range** 数据路径，每端点只有一个outgoing peer，不要求PG/rank/匹配recv；shape/dtype和metadata交换/可信控制面由应用负责。同步 read/write 成功返回0；async_op 返回 Work，bind/register_memory/close 的返回类型另按 API 定义。这不是HCCL send/recv的封装，不能写“把PG backend设hccl即支持”。见 [API65–103及123–181](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/_api.py#L65)，PR #195643/#197032。

**NPU影响/限度：** registry和Protocol/ABC可作为通用扩展点继承；是否已有PTA第三方transport需实际注册证据，此次不凭目录缺失宣告不存在。验收factory发现/冲突/缺依赖/unsupported cleanup、设备限制、单边READ/WRITE字节偏移与长度、cpu控制面+NPU后端独立路由。

#### TR2 · Store/rank bootstrap（P2，通用控制面可复用）

`new_transport_rank`新适配层仅交换bind bytes；可以显式Store、非连续rank、不初始化PG，但默认rank/Store依赖默认PG。按backend+rank pair的每rankattempt计数匹配第N次调用，失败也消耗一次；PrefixStore隔离；bind/Store wait/connect/cleanup各有timeout，不改Store全局timeout；失败尝试close。**不交换remote memory descriptor、不调用collective**。见 [bootstrap22–99](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/_bootstrap.py#L22)，#198889。

**NPU影响/验收：** Store是上游通用层，不是新增HCCL原语；可用TCPStore引导自有NPUtransport。测不同pair、重复/失败attempt、非连续身份、default PG和显式无PG、timeout/半初始化close，之后另交换并认证descriptor。

#### TR3 · versioned descriptor与内存/视图生命周期（P1正确性，数据路径P2）

`RemoteBuffer.serialize/deserialize`使用schema固定JSON v1+bytes base64，不根据payload导入类/执行代码；严格检查envelope/version/backend/字段集合/重复字段/精确类型及非负int。地址descriptor授予远端访问能力，应用需授权传递。见 [serialization19–75](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/_serialization.py#L19)、[nixl/_memory17–106](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/nixl/_memory.py#L17)。

NIXL注册要求contiguous、非空、CPU/CUDA；按(ptr,byte length,device)复用registration，同时保留Tensor与storage。view控制读/写类型与byte offset/length。unregister任一alias使所有views/remote descriptors失效；pending或被stream/graph保留内存拒绝unregister；传输时校验tensor没有resize/storage替换。见 [NIXL注册179–238与校验257–279](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/nixl/_transport.py#L179)。

**NPU证据/建议：** NIXL构造66–67和tensor注册190–191明确CPU/CUDA白名单，memory_type201映射VRAM/DRAM；所读代码**无自动NPU→CPU staging**。不能把CPU transport失败/成功泛化为NPU显存RDMA。NPU backend需提供真实内存注册/descriptor/设备ID/storage保活；选择host staging须显式标性能退化和复制完成顺序。测alias、subview、越界/零长度view、空tensor拒绝、resize检测、descriptor版本/type/异常输入与重新注册新descriptor。

#### TR4 · Work完成、timeout/cancellation及notification边界（P1生命周期）

`wait_all`将Work.get_future接到asyncio，不阻塞loop；成功Future值为空list，失败也算completed；收集所有已提交work后再报操作/iterable错误。NIXL Work轮询native状态，PROC仍保留资源，状态查询异常不能凭异常断言DMA停止；每Work独占request handle，释放异常使transport进入closing。pending.get_future需要运行中的asyncio loop。见 [公共work20–104](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/_work.py#L20)、[nixl work46–99、122–158](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/nixl/_work.py#L46)。

**关键：** timeout/asyncio cancellation只是停止等待，**不取消DMA**；pending Work保留buffer；调用者应重新wait或成功close后才能复用。**源码没有上层remote notification/consume/stop-access API**。Future callback/stream flag只是本地完成通知，本地完成不证明peer已消费数据或停止访问registration。应用必须另设计peer协议（API82–91）。

**NPU验收：** 正常/失败completed，Future值及错误传播、非阻塞loop、迭代器中途失败、等待取消后重新wait、请求提交异常后仍可能DMA、poll异常、handle释放失败、超时buffer不能重用；peer notification/consume协议独立验收。不能把此Work直接等同HCCL Work的设备流完成约定。

#### TR5 · CUDA stream操作与图捕获（P2设备fast path，#198918）

`write_stream/read_stream`与普通read/write不同：host callback把transfer交给后台asyncio loop，pinned flag+cuStreamWaitValue32给后续CUDA消费者建立顺序，不占SM等待；支持graph capture/replay，64slots、callback/view持有至retire或close。要求Linux/libcuda.so.1、native GPUDirect RDMA write ordering、UVA设备映射pinned memory。失败/close后graph replay触发fatal退出，因为消费者可能已排队，不能只抛Python错误。见 [API183–220](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/_api.py#L183)、[cuda_stream42–64、91–118、142–220](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/_cuda_stream.py#L42)。

**NPU限度/验收：** 该实现显式CUDA，CPU transport通用可用不意味着NPU stream自动排序；NPU需要CANN/设备stream事件或native stream transport等价路径。普通read/write没有隐式stream顺序，应在device producer/consumer间加明确同步。测producer→transfer→consumer、capture/replay保活、slot饱和、close/replay拒绝与failure终止（隔离子进程）、硬件ordering不满足拒绝。

#### TR6 · 可重试close与资源撤销（P1生命周期）

open→closing→closed。close先关闭stream桥，置closing拒绝新操作，等待pending终态，再release request handles→deregister memory→remove remote agents；close_async 仅等待 Work futures 的阶段不阻塞 loop；stream bridge 关闭先同步执行 torch.cuda.synchronize，native cleanup 也同步执行，二者可能阻塞调用线程且不能抢占。超时/取消/释放失败保留未释放资源，只允许重试close，不可恢复提交。registration生存期不随一个Work完成结束。metadata/registration调用的timeout仅限制lock等待，不能抢占native调用。见 [NIXL110–112、150–155、444–518](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/nixl/_transport.py#L444)。

**NPU验收：** 析构/close需先协调peer停访；在flight DMA、remote仍访问时的应用协议、close timeout/取消→重试、deregister/remove-agent失败→保活、重复close、禁止新请求和registration invalidation。只设置超时时间不能证明整条close在该墙钟时间内终止，stream同步与native清理也有独立阻塞边界。

### 4.5 对称内存、DMA、fused 与 team 的既有基础

| 既有族 | RC4证据/条件 | 本次正确判断与NPU验收 |
|---|---|---|
| allocator/rendezvous/persistent alloc、signal pad大小与remote tensor | SymmetricMemory.hpp/ cpp、CUDA/NCCL/NVSHMEM各allocator；2.15只修改上述具体契约/安全性 | PrivateUse1 allocator是扩展点；NPUSHMEM已有malloc/peer mapping，不等于所有pad/fused/graph能力。验收生命周期/组/地址offset |
| fused all-gather+matmul、scaled/FP8与matmul+reduce-scatter | Python入口950/1198/1307/1445注册CUDA和XPU；Meta fallback；native heuristic1003要求CUDA/布局/M区间/env；multimem1082另需multicast | 都是2.14已有。它们是组合通信+计算/同步路径，不能当单个HCCL原语。NPU需dispatcher注册、布局/dtype/FP8/local GEMM与通信重叠端到端证据；本稿未读全PTA fused实现，不能宣告缺失 |
| low-contention collectives/CE multicast | Python1791/1901/1946/2073 CUDA注册；_low_contention_all_gather_ce_multicast 的 allocating 变体在 capture 期间拒绝，对应 out 变体使用预分配；该限制不泛化到所有 low-contention 入口 | 大部分2.14已有，此版只是pool类型修正。NPU是否提供等效低争用路径待核实；验收计算重叠下端到端吞吐，不只孤立带宽 |
| CUDA collective kernels | CUDASymmetricMemoryOps.cu1386注册CUDA；multimem sum/contiguous/multicast/12.3+；one/two-shot及reduce-scatter既有 | 此版新增guard覆盖，不等于这些算子整体新增；不可把CUDA注册直接看成PrivateUse1注册。A NPUSHMEM pad不全已明确 |
| DMA connectivity / intra_node | DMAConnectivity.hpp可注册device+connection detector；CudaDMAConnectivity.cpp128只CUDA/nvlink；intra_node_comm旧one/two-shot | 新版DMAConnectivity.cpp仅删void return，非新增NPU detector；NPU实际拓扑支持需真实注册或PTA消费者，当前待核实 |
| external NCCL comm / devicecomm bridge / nd A2A / offset RS | _nccl.py70、bridge cpp24；ops/nccl_all_to_all_nd.cu137(require>=2.29)，RS offset cpp132(require>=2.29.7) | 2.14已有NCCL专属能力。仅devicecomm singleton修复为净更新；NPU无需盲目同名搬迁 |
| NVSHMEM/rocSHMEM Triton绑定与tile/team | _shmem_triton.py17仅按torch.version.hip路由NV/ROC；需Triton+extern_lib/module init；team manager.hpp37单设备singleton | 6个Python帮助文件未变，rocshmem_extension未变，team manager仅语法注释变更；不是2.15新增NPUSHMEM Triton支持。NPU另证编译器/device library/module init、team/多device契约 |
| 工具/基础头 | CUDASymmetricMemoryTypes.hpp、env.hpp、macros.hpp、cuda_mem_pool.cpp | 本次无净功能变化；继续继承各自CUDA/ROCm与dtype条件，不创建伪迁移问题 |

## 5. 编译器：2.15 有些更新正在减少 NPU 的私有补丁

不能把这部分全部写成“Ascend 落后”。目前已有明确对应实现：

| 上游更新 | Ascend master 对应 | 判断 |
|---|---|---|
| _dynamo_backend_init | _compat/dynamo.py 对 >=2.15 挂钩 | 已有源码适配，需冷启动/幂等验证 |
| uses_gpu_cpp_wrapper | NPU DeviceOpOverrides 实现 | 已承接公共扩展点 |
| get_multi_processor_count | NpuInterface 返回 vector_core_num | 已承接 |
| get_cache_system_info | 返回设备名与 CANN 信息 | 已承接，需缓存隔离验证 |
| aten_device_type | 返回 at::kPrivateUse1 | 已承接，兼容层按版本切换 |

见 [NpuInterface](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/utils/_dynamo_device.py)、[设备 overrides](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/codegen/npu/device_op_overrides.py) 与 [兼容层](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_compat/inductor.py)。

需要继续验证的部分：

- `_inductor_backend_init`：直接 compile_fx、AOTI 和子进程入口是否也在 decomposition/cache key 读取前注册完 NPU 后端。
- `options={"npu.<key>": ...}`：是否通过 device_custom_config 正确注册、传播到 worker 并进入缓存 key。
- 跨流释放：生成的 event/wait、allocator 复用和 HCCL 异步执行必须协同。
- compile_on_one_rank：默认设备/流可以更好地跨 rank 复用，显式设备编号、stream 输入等仍有边界。
- PrecompileSession：属于需要单独认证的新能力，不应仅通过 import 测试宣布支持。
- 通信重叠估算：NPU override 有 benchmark/custom 路径，但 analytical/deterministic 等仍包含未实现分支。

AOTI、FlexAttention 已有 NPU 文档和实现，不能写成全缺；同样，其硬件、shape、dtype 和后端限制也不能省略。TorchAir 的精确子模块在本次访问条件下未完成深审，因此本报告没有把 Inductor 的结论直接推广到所有 GE/TorchAir 图模式。

## 6. 算子与其他 2.15 更新

### 6.1 显式原生 schema 净新增 5 条

本次固定文件中，2.14 到 RC4 的显式 schema 从 2,585 增加至 2,590，无显式删除或同名签名变化。新增如下：

| 新 schema | 上游主要注册 | NPU 判断与工作 |
|---|---|---|
| _philox_randint_ | CPU/CUDA | 固定 NPU 配置未见同名注册；按 key/counter RNG 语义实现，含生成变体 |
| _scaled_addmm | CUDA structured delegate | 需要量化 recipe、scale/swizzle、alpha/beta 等语义映射 |
| _scaled_addmm_ | CUDA structured delegate | 另需核对原位/别名规则 |
| _scaled_addmm.out | CUDA | 另需核对输出 dtype、形状和 out 别名 |
| _cudnn_attention_forward_no_dropout_inplace | CUDA/cuDNN | 私有设备实现入口；通常应适配上层 SDPA，而非要求同名 NPU kernel |

证据：[RC4 native_functions.yaml](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/aten/src/ATen/native/native_functions.yaml)、[NPU 注册配置](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/aten/npu_native_functions.yaml)、[固定 op-plugin 配置](https://github.com/Ascend/op-plugin/blob/ce12970a169e0766b74a6b3a4fb6851ebd9964c7/op_plugin/config/op_plugin_functions.yaml)。

这个“5”只表示上述 YAML 的显式 schema 净增量。它不包含自动生成变体、fsdp namespace 算子，也不表示只有 5 个算子行为变化。大量改动位于 kernel、decomposition、Meta、dtype 支持和性能路径。

### 6.2 其他需要进入升级检查的更新

- **数值与 dtype**：FP8 isinf/isfinite 特殊值处理、complex dropout、complex nan_to_num 分解。需检查 NPU 覆盖路径是否绕过上游修复。
- **Attention**：FlexAttention 捕获 buffer/autotune、GQA decoding 布局及 mod 能力变化；CPU AMX、CUDA cp.async、cuDNN 私有接口应与 NPU 语义适配分开。
- **激活重计算**：SAC 对 ordered effects 的保存/重放规则变化。NPU 自定义通信、RNG 和副作用算子需要正确注册 effect/alias；原始异步 Work 不适合作为通用缓存边界。
- **Profiler**：Kineto 源码组织和部分弃用配置/字段发生改变，PTA profiler 构建、包装和 trace 消费端需要回归。
- **环境**：2.15 发布矩阵以 Python 3.11 起步，3.10 二进制构建退出；Dynamo 支持 Python 3.15 的推进，不等于所有 NPU 依赖已经提供对应 wheel。
- **C++20**：2.14 已经要求，不应列为 2.15 新增破坏性变化。
- **CUDA/ROCm/Triton**：上游发布矩阵变化不是 CANN/Ascend 版本兼容的证明，应单独冻结依赖组合。

## 7. 现有支持底表能说明什么

提取 Ascend master 的 2.14 原生 API 文档得到：

| 文档标签 | A2 | A3 | A5/950DT |
|---|---:|---:|---:|
| 支持 | 3,235 | 3,235 | 2,823 |
| 不支持 | 85 | 85 | 493 |
| 未验证 | 0 | 0 | 4 |

共 3,320 条记录、3,306 个不同 API 标签，其中 1,277 条有附加限制说明。分布式主表、DDP hooks、RPC 三类合计 411 条记录。

**这些数字是文档标签分布，不是 2.15 运行通过率，也不是整个 PyTorch 的覆盖率。**底表混合了 Python 公共逻辑、CPU 行为和设备执行能力，部分条目还有矛盾：

- `ReadItem` 的重复条目给出不同 A5 标签。
- `PrepareModuleInput` 的负标签与 NPU 仓库已有测试入口并存；测试入口存在仍不等于硬件运行通过。
- `Module.npu` 标签与后端动态生成方法的代码需核对。
- export 的部分负标签不能直接覆盖 NPU AOTI 文档已存在的 export/save/load 示例。
- 量化 API 的“支持”不能解释为所有 NPU qint dtype 和量化 kernel 都支持。

应把这张表作为逐项验证起点，在 2.15 增量表中补齐硬件、CANN、执行模式、dtype/shape、测试结果，而不是计算一个看似精确的总体百分比。

## 8. 建议如何拆迁移任务

| 优先级 | 任务包 | 主要修改位置 | 完成标准 |
|---|---|---|---|
| P0 | 基础版本与环境 | build/ABI/Python/CANN 组合 | 干净环境可构建安装并启动分布式 |
| P0 | FSDP 增强包装兼容 | torch_npu/distributed/fsdp | 原生与增强入口均可运行；无部分 patch 状态 |
| P0 | 通用 abort 桥接 | ProcessGroupHCCL/Work/watchdog | 公共入口实际终止通信，故障退出有界 |
| P0 | 精度策略与 buffer 生命周期 | FSDP/DDP/PP/allocator | 数值一致，无提前读取/复用，显式/异步收尾正确 |
| P1 | 公共 c10d 能力 | Backend/Work/hooks/Options | 能力查询、实现与错误行为一致 |
| P1 | TP/CP/EP/PP 组合回归 | 分片策略、schedule、attention/MoE 适配 | 目标模型配置有明确结果与限制 |
| P1 | 性能承接 | mixed-dtype packing、foreach、overlap | 对同精度/同工作负载给出可复现收益 |
| P2 | 高阶能力 | reconfigure fast path、Window/NIXL、预编译 | 独立需求驱动，完成端到端契约 |

P0 表示应在升级门禁中优先验证或修复，并不表示该组每一项都已证明存在运行错误。P1 为主要目标能力/性能补齐；P2 为按需求推进的高级能力。

最小验收应覆盖：

1. **数值**：FP32、FP16/BF16、原始 FP32 + 低精度计算、显式/默认 reduce_dtype、混合参数精度、累积和 unused/frozen 参数。
2. **拓扑**：单卡、2 卡、典型 8 卡、多机；多维 mesh、多个 PG、非均匀/空 shard。
3. **调度**：DDP/FSDP 自动与手动收尾、FSDP 异步 handle、PP 外层累积与发送预算、多个本地 stage。
4. **执行模式**：eager、目标 compile backend、图捕获重放、state_dict 保存恢复。
5. **生命周期**：跨流读写、地址复用压力、通信尚未完成时释放用户引用、异常重置与反复初始化。
6. **性能**：固定 dtype/通信字节数/模型形状后测 step 时间、通信核时间、CPU launch、cast/pack 数、峰值与常驻内存、实际通信重叠。
7. **容错**：公开 abort、超时、异步错误传播；只有确实实现 membership reconfigure 后才宣称支持缩扩容恢复。

## 9. 与 main 的关系及证据限制

原始请求中的 main 已为 2.16.0a0。对 `torch/test/aten/c10/functorch` 五个目录，RC4 与固定 main 有 **922 个文件净差异**，已单列在 Excel。这是版本文件差异，不等于 922 项新功能；它也可能包含 release 分支专有 cherry-pick 的差别。

例如 main 的 FSDP 打包/collective copy 仍在继续演进，不能用当前 main 的签名反推 RC4。本文判断 2.15 接口时使用 RC4 文件；main 清单供后续跟踪，不混入 2.15 必做任务。

本报告没有证明以下事项：所有 NPU 产品的运行等价、CANN/HCCL 内部算法性能、精确 TorchAir 子模块的全部 converter 覆盖、所有三方训练框架与扩展的兼容。要把“源码承接”升级为“生产支持”，还需在目标环境执行第 8 节的用例，并把结果写回差距矩阵。


### 9.1 本轮补充的 main 与 RC4 边界

RC4 → 固定 main 的 c10d / distributed_c10d / nccl4py diff 为 39 文件（只用于此子范围的文件计数，不是新特性数）。

- `OptionalCollectiveConfig` 与 collective Options.config、Functional 可选 config 参数：见 [main Types.hpp:128](https://github.com/pytorch/pytorch/blob/1efe96b0b08e796ce9aaaead8378e1518fc0ccb9/torch/csrc/distributed/c10d/Types.hpp#L128)。这是 RC4 后续，不加入 2.15 RC4 必做。
- PyWorkHolder 完整 forwarding（isCompleted/isSuccess/exception/result/blockCurrentStream/abort/getFutureResult/duration/timeout/completionKey），以及 wait/synchronize 对 holder 本身做 registry 注销：见 [main PyProcessGroup.hpp:80](https://github.com/pytorch/pytorch/blob/1efe96b0b08e796ce9aaaead8378e1518fc0ccb9/torch/csrc/distributed/c10d/py/PyProcessGroup.hpp#L80)。RC4 holder 只有 wait/getFuture；完整代理不能写成 2.15 新增已具备。
- PyBackend `supports_abort_hooks` property override、register_abort_hook/unregister_abort_hook 蛇形名映射、allocate_tensor dtype/device 参数映射、options property 及 None split 返回修复均在该 main 差分，见 [main PyBackend.hpp](https://github.com/pytorch/pytorch/blob/1efe96b0b08e796ce9aaaead8378e1518fc0ccb9/torch/csrc/distributed/c10d/py/PyBackend.hpp)。原报告若补 Python backend contract，应保留 RC4 与后续的这一边界。

固定 RC4→main：CP 五文件、`_func_map.py`、`_register_sharding.py`、`_token_switch.py`、`nccl_ep.cu/.hpp/_pybind.cpp`、`nccl_devcomm_manager.cpp/.hpp`、`NVSHMEMSymmetricMemoryKernels.cu/.hpp` **无净差分**。因此上述两个 CP 修复与 EP 扩展确属 RC4 已包含，不能写成仅 main。

相邻对称内存有后续：NVSHMEMSymmetricMemory.cpp 增加 `get_group_name()`；nvshmem_extension.cu 增加 `release_nvshmem_team_pool(group_name)`。这两项属于固定 main 补充对照，不列为本次 2.15 新增。

对称内存相邻范围 RC4→固定 main 另有 18 个净变化文件，transport 无净差分。main 的 team pool、allocator 参数/注册和 collective config 演进独立跟踪，不混入本轮 RC4 迁移要求。计数按各自交叉范围统计，不与两目录 72 个差分直接相加。

## 附录 A：2.15 重点迁移清单

以下条目与 Excel 的编号一致。状态区分已承接、接口冲突、性能差距、通用继承和待验证，不将所有条目都算作缺失功能。

### T15-001 · 增强版 fully_shard 私有补丁与 2.15 不兼容

**P0｜FSDP2｜源码确认接口冲突**

NPU 包装访问 FSDPParamGroup._wait_all_gather_streams_on_event；RC4 已删除该方法，相关职责迁至 FSDPCommContext。安装补丁时可触发 AttributeError，且此前已替换 __init__。

**建议修改**：重构增强补丁，按版本隔离；先验证原生 fully_shard；补丁整体安装须原子化、可重入，禁止只补同名空函数。

**责任层**：PTA Python/FSDP。**验收**：分别调用 torch.distributed.fsdp.fully_shard 与 torch_npu.distributed.fsdp.fully_shard；检查首次/重复调用、失败重试和多模块训练。

**证据**：[PR #196460](https://github.com/pytorch/pytorch/pull/196460)；[PR #196724](https://github.com/pytorch/pytorch/pull/196724)；[A _add_fsdp_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/fsdp/_add_fsdp_patch.py)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/fsdp/__init__.py)；[V15 _fsdp_param_group.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py)。

### T15-002 · reduce_dtype=None 的梯度精度语义改变

**P0｜FSDP2｜上游行为改变**

FP32 参数 + BF16 计算的典型配置，默认归约跟随原始梯度策略，可从 BF16 变为 FP32；通信字节量可翻倍，并不等于通信耗时翻倍。

**建议修改**：迁移时显式记录 param_dtype、grad_dtype、reduce_dtype；用相同精度策略比较性能；是否显式 BF16 归约由收敛要求决定。

**责任层**：训练框架/算法。**验收**：对照 2.14 的显式 BF16 与显式 FP32 归约；测通信字节数、梯度误差、吞吐和 loss。

**证据**：[PR #194434](https://github.com/pytorch/pytorch/pull/194434)；[PR #198668](https://github.com/pytorch/pytorch/pull/198668)；[PR #197504](https://github.com/pytorch/pytorch/pull/197504)；[V14 _fsdp_api.py](https://github.com/pytorch/pytorch/blob/2b3ec34829036a65cd9d1398ea72a0167dc37470/torch/distributed/fsdp/_fully_shard/_fsdp_api.py)；[V15 _fsdp_api.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_api.py)；[V15 _fsdp_param_group.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py)。

### T15-003 · 混合 dtype 梯度 copy-in 与融合打包

**P1｜FSDP2｜通用回退存在；融合性能有差距**

fsdp::chunk_cat_mixed_dtype 为非 CUDA 提供 CompositeExplicitAutograd：先把异 dtype 输入转换到输出 dtype，再调用 _chunk_cat.out。CUDA BF16/FP32 可融合转换打包。NPU 不是因此必然报错，但可能增加临时内存和启动次数。

**建议修改**：优先量测混合 dtype 组；必要时实现该 fsdp 算子的 PrivateUse1 融合内核，或按 dtype 分桶；保留别名和 out 版本计数语义。

**责任层**：PTA 分发 + op-plugin/CANN。**验收**：BF16/FP32 混组、同 dtype 输入/不同 out dtype、空组边界、非整除分片；统计 cast 数量、峰值内存和 kernel 时间。

**证据**：[PR #198668](https://github.com/pytorch/pytorch/pull/198668)；[PR #196626](https://github.com/pytorch/pytorch/pull/196626)；[V15 ChunkCat.cpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/fsdp/ChunkCat.cpp)；[V15 ChunkCat.cu](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/fsdp/ChunkCat.cu)；[O ChunkCatKernelOpApi.cpp](https://github.com/Ascend/op-plugin/blob/ce12970a169e0766b74a6b3a4fb6851ebd9964c7/op_plugin/ops/opapi/ChunkCatKernelOpApi.cpp)。

### T15-004 · 逐参数混合精度策略

**P1｜FSDP2｜继承后需验证**

MixedPrecisionPolicy 新增 param_dtype_override_fn；可保留部分参数原始精度，进而产生混合打包、归约类型和缓存组合。

**建议修改**：使用上游策略解析；检查 NPU 特殊格式、all-gather 输出解析和内存缓存键，不复制 CUDA 实现。

**责任层**：PTA FSDP/训练框架。**验收**：BF16 Linear + FP32 norm/bias；冻结后解冻参数；HSDP/DTensor 参数组合。

**证据**：[PR #196626](https://github.com/pytorch/pytorch/pull/196626)；[V15 _fsdp_api.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_api.py)；[V15 _fsdp_collectives.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py)；[A _add_fsdp_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/fsdp/_add_fsdp_patch.py)。

### T15-005 · 调用线程显式 finalize_backward

**P1｜FSDP2｜上游能力可继承；流语义待验**

RC4 最终接口是 set_manual_backward_finalization 与 finalize_backward，早期 PR 文案 finalize_gradient_accumulation 已不能作为最终 API。

**建议修改**：在优化器读取 .grad 前完成 finalization；核对同步关闭/恢复、重复调用、跨迭代和图捕获约束。

**责任层**：训练框架 + PTA Stream/Event。**验收**：连续 no_sync 累积、同步 backward、异常重置、HSDP 部分 all-reduce 延迟的拒绝路径。

**证据**：[PR #196640](https://github.com/pytorch/pytorch/pull/196640)；[V15 _fully_shard.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fully_shard.py)；[V15 _fsdp_state.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_state.py)。

### T15-006 · 异步梯度收尾与 GradientReductionHandle

**P0｜FSDP2｜继承后需验证**

finalize_backward(async_op=True) 将缓冲区保活和流同步推迟至 handle.wait；NPU 自有缓存提前复用会破坏该生命周期。

**建议修改**：让缓存释放受完成事件/handle 生命周期约束；将 HCCL Work 完成、设备流可读和 Python 对象释放分别校验。

**责任层**：PTA FSDP/Allocator/ProcessGroupHCCL。**验收**：延迟 wait、多组并发、优化器读取前 wait、丢弃 handle/异常、图捕获与重放。

**证据**：[PR #196724](https://github.com/pytorch/pytorch/pull/196724)；[V15 _fully_shard.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fully_shard.py)；[V15 _fsdp_param_group.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py)；[A _add_fsdp_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/fsdp/_add_fsdp_patch.py)。

### T15-007 · 跨 reshard 保留未分片 storage

**P1｜FSDP2｜继承后需验证**

set_keep_unsharded_storage 以更高常驻内存换稳定地址与减少分配；与 NPU 增强缓存叠加后不能直接套用原释放时机。

**建议修改**：作为独立开关评估；验证地址稳定性、缓存重复持有和 CPU offload 组合约束。

**责任层**：PTA FSDP/Allocator。**验收**：开关前后峰值/常驻内存、地址稳定、长时间迭代、reshard_after_forward 各配置。

**证据**：[PR #198417](https://github.com/pytorch/pytorch/pull/198417)；[V15 _fully_shard.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fully_shard.py)；[A _add_fsdp_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/fsdp/_add_fsdp_patch.py)。

### T15-008 · 归约输出跨流保活与 all-reduce hook 生命周期

**P0｜FSDP2｜上游修复可继承；能力标记需确认**

新增针对提前释放内存后端的 _needs_record_stream_on_free 能力路径，并确保 all-reduce hook 使用的输出保活；不能只看到修复已合入就认为所有 NPU 缓存已覆盖。

**建议修改**：检查 NPU allocator 的实际释放/复用模型及能力标记；自建 FSDP 缓存也必须遵守消费者流。

**责任层**：PTA Allocator/FSDP。**验收**：不同计算/通信/优化器流，混合精度 cast 后缓冲区，allocator 压力复用与通信 hook。

**证据**：[PR #193686](https://github.com/pytorch/pytorch/pull/193686)；[PR #198804](https://github.com/pytorch/pytorch/pull/198804)；[V15 _fsdp_collectives.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py)；[A _add_fsdp_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/fsdp/_add_fsdp_patch.py)。

### T15-009 · 推理、单卡字节拷贝与图捕获边界修复

**P1｜FSDP2｜上游修复可继承**

修复 inference_mode unshard、单卡 byte payload 拷贝、pending all-gather 与设备流衔接，避免把这些视为需要新 HCCL 算子。

**建议修改**：纳入 2.15 NPU 回归集，重点验证 byte dtype 和设备无关 Stream/Event 路径。

**责任层**：PTA FSDP/测试。**验收**：world_size=1/2、inference_mode、混合精度 byte payload、图捕获及 pending unshard。

**证据**：[PR #197327](https://github.com/pytorch/pytorch/pull/197327)；[PR #199677](https://github.com/pytorch/pytorch/pull/199677)；[PR #199733](https://github.com/pytorch/pytorch/pull/199733)；[PR #196348](https://github.com/pytorch/pytorch/pull/196348)；[V15 _fsdp_collectives.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py)；[V15 _fsdp_param_group.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py)。

### T15-010 · 调用方控制 backward 收尾

**P1｜DDP｜上游能力可继承；HCCL 异步需验证**

新增 require_manual_backward_finalization、should_finalize_after_backward 和 finalize_backward。每个 DDP 实例分别收尾；自动模式默认不变。

**建议修改**：按 should_finalize_after_backward 决定能否在 hook 提前收尾；核查 NPU communication hook/Future 和梯度写回。

**责任层**：训练框架 + PTA HCCL Work。**验收**：桶重建、static_graph、unused 参数、no_sync、多个 DDP 实例；缺失/重复 finalize 应明确报错。

**证据**：[PR #196651](https://github.com/pytorch/pytorch/pull/196651)；[V15 distributed.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/nn/parallel/distributed.py)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

### T15-011 · 批量 bucket-to-grad copy-out

**P1｜DDP｜NPU 已有 _foreach_copy_；性能有条件**

既有 batched_grad_copy 开关扩展到 copy-out；未定义/未使用梯度等保留原路径。NPU foreach copy 的跨 dtype 快路径受 CANN 版本和 dtype 组合限制。

**建议修改**：先开启配置测 kernel 数与正确性，确认 aclnn 快路径；无需先改 all-reduce 内核。

**责任层**：训练框架 + op-plugin/CANN。**验收**：gradient_as_bucket_view=False、set_to_none、unused 参数、混合 dtype；CANN 9.1.0 前后路径。

**证据**：[PR #190524](https://github.com/pytorch/pytorch/pull/190524)；[V15 distributed.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/nn/parallel/distributed.py)；[O ForeachCopyKernelOpApi.cpp](https://github.com/Ascend/op-plugin/blob/ce12970a169e0766b74a6b3a4fb6851ebd9964c7/op_plugin/ops/opapi/ForeachCopyKernelOpApi.cpp)。

### T15-012 · 反向按需分配 reducer bucket

**P1｜DDP｜上游能力可继承；内存收益待测**

lazy_bucket_allocation=True 为可选模式；减少 bucket 常驻，不减少参数、优化器状态或通信数据量。

**建议修改**：对照常驻内存、峰值和吞吐；检查 NPU 缓存分配器及异步 Work 引用，不能引用 CUDA 生产数据作为 NPU 收益。

**责任层**：PTA Allocator/DDP。**验收**：首轮桶重建、eval/no_grad、不同 bucket_cap_mb、梯度视图和 manual finalization 组合。

**证据**：[PR #199110](https://github.com/pytorch/pytorch/pull/199110)；[V15 distributed.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/nn/parallel/distributed.py)；[A ProcessGroupHCCL.cpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp)。

### T15-013 · 跨 pipeline step 的外层梯度累积

**P1｜流水并行｜上游能力可继承；NPU 集成待验**

schedule 的 finalize_gradients 允许把收尾延至外层累积边界，主要对接 FSDP 的显式收尾。

**建议修改**：统一微批、schedule step、梯度累积和 optimizer step 四个边界；避免重复归约或提前读梯度。

**责任层**：训练框架/PP/FSDP。**验收**：多个 schedule.step 累积一次更新，与无流水参考数值比较。

**证据**：[PR #196641](https://github.com/pytorch/pytorch/pull/196641)；[V15 schedules.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/pipelining/schedules.py)；[A _pipelining_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/pipelining/_pipelining_patch.py)。

### T15-014 · 错峰 unshard 与预取前瞻

**P1｜流水并行｜上游能力可继承；收益待测**

unshard_lookahead 与 max_active_stages 分离，使 FSDP unshard 穿插 compute，而非一次集中 all-gather。

**建议修改**：在 HCCL 多 PG/多流下测真实重叠，限制同时驻留的未分片参数。

**责任层**：训练框架 + PTA 通信调度。**验收**：1F1B/interleaved、多本地 stage、lookahead 扫描；记录 all-gather 等待和峰值内存。

**证据**：[PR #196706](https://github.com/pytorch/pytorch/pull/196706)；[V15 schedules.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/pipelining/schedules.py)；[V15 _fsdp_param_group.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py)。

### T15-015 · 延后 FSDP 梯度归约等待

**P0｜流水并行｜上游能力可继承；缓存生命周期风险**

REDUCE_GRAD/WAIT_REDUCE_GRAD 与 defer_reduce_grad_wait 把发起/等待分开；部分共享 comm context 的 stage 组合受限制。

**建议修改**：先修复增强 FSDP 补丁，再验证 schedule 的 handle 管理；不能只接通 Python 参数。

**责任层**：PTA FSDP/PP/HCCL。**验收**：通信慢于计算、多个 stage 并发、共享 comm context 的拒绝路径和内存复用压力。

**证据**：[PR #196725](https://github.com/pytorch/pytorch/pull/196725)；[V15 schedules.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/pipelining/schedules.py)；[V15 _fully_shard.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fully_shard.py)；[A _add_fsdp_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/fsdp/_add_fsdp_patch.py)。

### T15-016 · 显式发送等待与 outstanding send 预算

**P1｜流水并行｜上游能力可继承；P2P 完成语义待验**

新增 WAIT_SEND_F/WAIT_SEND_B 和 max_outstanding_sends；需要将发送张量保活至 Work 真正完成。

**建议修改**：用 HCCL send/recv 的事件完成语义对齐 schedule；验证预算过小时依赖检查和死锁风险。

**责任层**：PTA ProcessGroupHCCL/PP。**验收**：跨节点、不等长 stage、微批大量排队、预算边界、isend 后立即复用源张量。

**证据**：[PR #196726](https://github.com/pytorch/pytorch/pull/196726)；[PR #196727](https://github.com/pytorch/pytorch/pull/196727)；[V15 schedules.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/pipelining/schedules.py)；[V15 stage.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/pipelining/stage.py)；[A ProcessGroupHCCL.cpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp)。

### T15-017 · 发送完成后释放前向输出

**P1｜流水并行｜上游能力可继承；组合有限制**

利用 GradientEdge 保留反向入口，缩短激活张量生命周期；DDP/自定义 backward 等路径存在保护或回退。

**建议修改**：保留上游适用条件，核实 NPU FX patch、P2P Work 和 autograd edge 的组合。

**责任层**：PTA PP/Autograd。**验收**：zero-bubble、显式 send wait、DDP stage、自定义 backward；内存与梯度一致性。

**证据**：[PR #196963](https://github.com/pytorch/pytorch/pull/196963)；[PR #196464](https://github.com/pytorch/pytorch/pull/196464)；[V15 schedules.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/pipelining/schedules.py)；[V15 stage.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/pipelining/stage.py)；[A _pipelining_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/pipelining/_pipelining_patch.py)。

### T15-018 · DeviceMesh.abort 暴露通用 abort 接口未覆盖

**P0｜c10d/HCCL｜源码确认接口冲突**

ProcessGroup 通过 Backend* 调用 void abort()；HCCL 声明 bool abort(optional<string>)，不覆盖该无参虚函数。上游默认无参 abort 为空实现。WorkHCCL::abort 是另一层，不能替代。

**建议修改**：提供严格 override 的 void abort() 桥接并保留带原因内部函数；串联状态机、watchdog 和 communicator abort。

**责任层**：PTA ProcessGroupHCCL + HCCL。**验收**：通过公开 DeviceMesh.abort/ProcessGroup.abort 触发故障退出；多 PG、未初始化组、通信中断和退出时间上限。

**证据**：[PR #189655](https://github.com/pytorch/pytorch/pull/189655)；[V15 device_mesh.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/device_mesh.py)；[V15 ProcessGroup.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/ProcessGroup.hpp)；[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

### T15-019 · Backend.isInitialized 能力入口

**P1｜c10d/HCCL｜新增接口未见 HCCL 覆盖**

2.15 Backend 新增初始化状态查询，基类默认 true，并不主动检查 communicator。HCCL 未单独覆盖此方法本身不是运行缺陷；若实现公共 split，需结合其延迟创建 communicator 的状态正确覆盖。见 §3.5 C10D-07。

**建议修改**：明确 PG 已构造、某设备 communicator 已初始化与整体可用三个状态；按调用需求补实现。

**责任层**：PTA ProcessGroupHCCL。**验收**：bind device、未首次 collective、首次失败、子组初始化后的状态。

**证据**：[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

### T15-020 · 通信耗时估算 begin/end 接口

**P2｜c10d/HCCL｜新增接口未见 HCCL 覆盖**

2.15 将既有 NCCL 估算方法扩为公共 Backend 的 startTimeEstimate/endTimeEstimate 虚契约，并接通 NCCL2/Lazy/Wrapper/Python backend。结果单位为微秒，模拟范围内不得实际发通信；HCCL 默认 capability=false、直接调用明确拒绝。见 §3.5 C10D-08。

**建议修改**：短期使用基准测量或自定义模型；长期通过能力查询接入 HCCL 的估时能力。

**责任层**：PTA HCCL/Inductor + HCCL。**验收**：设备数、拓扑、dtype、消息尺寸对估值误差；估算接口不得发起错误的真实 collective。

**证据**：[PR #192854](https://github.com/pytorch/pytorch/pull/192854)；[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)；[A overlap_scheduling.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/fx_passes/overlap_scheduling.py)。

### T15-021 · 通用完成/终止 hook 与 Work completion key

**P1｜c10d/HCCL｜新公共能力未见 HCCL 对齐**

2.15 新增 supportsAbortHooks/supportsCompletionHooks、完成 hook 注册/注销及 Work.getCompletionKey。固定 HCCL 未接公共 hook capability，HealthCheck 会跳过，公共 FR 只能保留 scheduled 且无 duration。completion key 有 Work 地址默认值，未覆盖不能单独判缺失；只有晚到事件超过对象生命周期时才要求不复用 key。见 §3.5 C10D-01–04。

**建议修改**：接通成功-only 完成推送、失败终止 hook 和线程安全注销；按 Work/事件实际生命周期评估是否需不复用 key。完成 hook 内不得取 GIL、不得回调 backend；abort hook 按独立契约执行。

**责任层**：PTA ProcessGroupHCCL/可观测性。**验收**：先完成后注册竞态、重复完成、失败不误标成功、销毁时注销、多组 key 唯一。

**证据**：[PR #192233](https://github.com/pytorch/pytorch/pull/192233)；[PR #194830](https://github.com/pytorch/pytorch/pull/194830)；[PR #194831](https://github.com/pytorch/pytorch/pull/194831)；[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)；[V15 Work.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Work.hpp)；[V15 FlightRecorderHook.cpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/hooks/FlightRecorderHook.cpp)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

### T15-022 · 通用 FlightRecorder hook

**P1｜可观测性｜NPU 有自有 FR；公共路径语义不完整**

通用 hook 可记录 dispatcher 路径；无 completion 推送能力时，收到 Work 即退役记录但保持 scheduled、无 duration，不轮询或伪造 completed。有推送时还要处理完成先于 post-hook 的竞态。图捕获不可盲目查询设备事件，dump 要显式选择 backend。见 §3.5 C10D-02/04。

**建议修改**：保留 HCCL FR；按需接通通用完成/abort 协议和捕获状态，统一 dump 的后端归属。

**责任层**：PTA Profiler/ProcessGroupHCCL。**验收**：正常/超时/异步错误、图捕获、多个后端 PG、trace 与硬件实际结束对齐。

**证据**：[PR #192233](https://github.com/pytorch/pytorch/pull/192233)；[PR #193239](https://github.com/pytorch/pytorch/pull/193239)；[PR #192075](https://github.com/pytorch/pytorch/pull/192075)；[V15 FlightRecorderHook.cpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/hooks/FlightRecorderHook.cpp)；[A optional_features.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_init/core/optional_features.py)；[A test_flight_recorder.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/test/distributed/test_flight_recorder.py)。

### T15-023 · nccl 默认转向 nccl2；nccl-legacy 回退

**P2｜c10d/NCCL2｜CUDA 专属实现变化**

默认 CUDA backend 的实现切换不代表 HCCL 名字或配置也应切换；迁移目标是统一 c10d 契约及其高层能力。

**建议修改**：按 Backend/Work 接口对齐 HCCL；不要把 NCCL2 源文件整体翻译成 HCCL 调用。

**责任层**：PTA 架构/通信。**验收**：保持 backend='hccl'，逐项能力测试；核实多后端组的路由。

**证据**：[PR #192281](https://github.com/pytorch/pytorch/pull/192281)；[V15 distributed_c10d.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py)；[V15 ProcessGroupNCCL.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp)。

### T15-024 · shrink/grow 快路径及父通信器错误检查

**P1｜容错/重配置｜依赖既有重配置能力；HCCL 尚有基础缺口**

#189359 的重配置框架已在 2.14；2.15 加强快路径、split/shrink 异步错误收敛。NCCL 原语及版本门槛不能假定 HCCL 对等。

**建议修改**：先补 handle/UUID/instance-id、generation、成员映射和失败回滚；再评估 HCCL 快路径可行性。

**责任层**：PTA c10d + HCCL + 训练编排。**验收**：同成员重试、缩容/扩容/替换 rank、旧 Work 完成、并发失败、rank 重映射、恢复后梯度。

**证据**：[PR #199240](https://github.com/pytorch/pytorch/pull/199240)；[PR #199263](https://github.com/pytorch/pytorch/pull/199263)；[V15 ReconfigureNCCL.cpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/nccl2/ReconfigureNCCL.cpp)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)；[A distributed_c10d.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/distributed_c10d.py)。

### T15-025 · split Store 隔离与连接复用

**P1｜容错/重配置｜HCCL 公共 split/Options 契约待补**

上游强化子组 Store 前缀隔离与连接共享；HCCL 私有子通信器接口并不提供相同 split/reconfigure 语义。

**建议修改**：把 Store 命名空间、clone 选项、父子组生命周期和成员一致性纳入设计。

**责任层**：PTA ProcessGroupHCCL/Store。**验收**：并发创建多子组、相同 rank 不同组、Store 超时隔离、重配置中的阻塞调用。

**证据**：[PR #196665](https://github.com/pytorch/pytorch/pull/196665)；[V15 distributed_c10d.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py)；[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

### T15-026 · PG tensor allocator 在 NCCL2 的承接

**P1｜c10d/HCCL｜公共能力与 HCCL 私有分配路径未统一**

supportsTensorAlloc/allocateTensor 接口早已存在；2.15 NCCL2 补承接。HCCL getMemAllocator/registerMemPool 不自动满足该接口。

**建议修改**：把可由 PG 分配的内存注册、对齐、释放和对称性契约接通；功能先允许普通 allocator 回退。

**责任层**：PTA Allocator/ProcessGroupHCCL + HCCL。**验收**：FSDP alloc_from_pg、释放次序、图捕获、不同 dtype/尺寸、pool 关闭时未完成 Work。

**证据**：[PR #192855](https://github.com/pytorch/pytorch/pull/192855)；[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)；[V15 _fsdp_collectives.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

### T15-027 · 显式 lazy_init 选项

**P2｜c10d/HCCL｜RC 修复需对照后端路由**

RC 补丁允许绑定设备同时避免过早创建 NCCL communicator；HCCL 需判断是否有同类应用需求，不能推断通用 lazy 默认行为全面改变。

**建议修改**：核查 backend factory 的 options 透传与初始化时序；按设备后端分别实现。

**责任层**：PTA 设备注册/ProcessGroupHCCL。**验收**：初始化无额外显存、首次 collective 行为、失败前后状态与日志。

**证据**：[PR #200020](https://github.com/pytorch/pytorch/pull/200020)；[PR #200291](https://github.com/pytorch/pytorch/pull/200291)；[V15 distributed_c10d.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/distributed_c10d.py)；[A distributed.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_init/registry/distributed.py)。

### T15-028 · transport 注册接口与 NIXL 后端

**P2｜分布式传输｜NIXL 路径对 NPU 有显式设备限制**

新增独立单边 byte-range read/write 抽象、注册发现、Store 引导、版本化描述符、Work、CUDA 流桥和关闭协议。NIXL 参考实现只注册 CPU/CUDA 内存，没有自动 NPU host staging；PG backend=hccl 不能替代独立 transport。见 §4.4 TR1–TR6。

**建议修改**：单独设计 NPU transport 后端或扩展 NIXL 设备注册；明确 D2H staging 回退及其性能。

**责任层**：PTA 传输层 + CANN/外部运行时。**验收**：设备内存注册、跨节点单边 read/write、描述符/视图保活、超时后重新等待、关闭重试和显式 host staging。远端 consume/stop-access 通知须由应用另建协议，本地 Work 完成不代替它。

**证据**：[PR #195643](https://github.com/pytorch/pytorch/pull/195643)；[PR #197032](https://github.com/pytorch/pytorch/pull/197032)；[V15 _api.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/_api.py)；[V15 _transport.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_transport/nixl/_transport.py)。

### T15-029 · TokenSwitch expert-major 与零拷贝 dispatch/combine

**P1｜专家并行/MoE｜NPU 有自有 MoE；上游零拷贝路径非直接可用**

2.15 新增必填 layout=flat|expert_major、新抽象输出分配方法及布局感知梯度缓冲区。expert-major weights 一维、idx=None；flat allocator 的 int64 是中途回归修复。NCCL window 零拷贝只在有资格的 token 缓冲区启用，普通指针路径仍存在，combine 输出仍走普通 device-pointer 路径。Ascend 的 MoE 分片基础不能直接证明跨 rank TokenSwitch 适配已完成。见 §4.2。

**建议修改**：先复用 NPU MoE 算子对齐新布局/权重/梯度。为等效零拷贝设计 NPU 内存注册、offset、远端访问、流完成及保活契约；信号能力按具体路径需求补齐。

**责任层**：PTA DTensor/MoE + op-plugin/CANN/HCCL。**验收**：top-k int64、expert-major 布局、padding/空 expert、dispatch/combine 梯度与重叠。

**证据**：[PR #187784](https://github.com/pytorch/pytorch/pull/187784)；[PR #187785](https://github.com/pytorch/pytorch/pull/187785)；[PR #195985](https://github.com/pytorch/pytorch/pull/195985)；[V15 _token_switch.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/_token_switch.py)；[A _moe_ops.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/_moe_ops.py)；[A NPUSHMEMSymmetricMemory.cpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.cpp)。

### T15-030 · 按 PG 对对称内存通信流串行化

**P1｜对称内存｜CUDA/NCCL 路径不能直接继承为 NPUSHMEM 等价**

2.15 新增 GroupStreamGuard，按 PG 对象+device 用 mutex/Event 串行 CUDA 内置 signal-pad 操作与部分 NCCL 操作。它不覆盖 NVSHMEM、ncclPutSignal/ncclWaitSignal 或 raw pad kernel，并跳过跨 capture context 的 wait。NPU 既有 NPUSHMEM 分配/映射不能自动继承这个 CUDA guard；其成员信号方法仍明确未支持。见 §4.3 S2/S6。

**建议修改**：先明确 NPU 对称内存操作集合与流一致性，再接入编译器/TP/MoE fast path。

**责任层**：PTA SymmetricMemory + HCCL/NPUSHMEM。**验收**：多个 PG、多流交错、signal/屏障、捕获重放、跨机一致性。

**证据**：[PR #195947](https://github.com/pytorch/pytorch/pull/195947)；[RC4 GroupStreamGuard.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/GroupStreamGuard.hpp)；[GroupStreamGuard.cpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/symm_mem/GroupStreamGuard.cpp)；[固定 NPUSHMEMSymmetricMemory.cpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.cpp)。

### T15-031 · 空张量操作在图捕获中保留

**P1｜DTensor/TP｜上游通用修复可继承**

不均匀分片时某 rank 的 padding 为零；此前 eager identity 快路径会让不同 rank 捕获不同图。

**建议修改**：验证 NPU Dynamo/TorchAir/Inductor 的 zero-size lowering，不把通用分片修复重复搬到算子侧。

**责任层**：PTA 编译器/DTensor。**验收**：各 rank 分片长度不同、空 shard、动态 shape、forward/backward 图拓扑一致。

**证据**：[PR #195641](https://github.com/pytorch/pytorch/pull/195641)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/__init__.py)。

### T15-032 · 符号形状下尾部 rank 可为空分片

**P1｜DTensor/TP｜上游通用修复可继承**

例如长度 5 分到 4 个 rank，SymInt 边界使用钳制，避免 narrow 得到负长度。

**建议修改**：将此问题加入 TP/FSDP 编译回归；同时验证 HCCL 对零长 collective 的所有 rank 调用一致性。

**责任层**：PTA DTensor/HCCL。**验收**：dim=5/world=4、unbacked SymInt、空 tensor、跨 rank trace 一致。

**证据**：[PR #198168](https://github.com/pytorch/pytorch/pull/198168)；[A test_tp_style.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/test/distributed/tensor/parallel/test_tp_style.py)。

### T15-033 · unbind 使用单维策略传播

**P2｜DTensor/TP｜上游规则更新可继承**

unbind 所在维度若已分片，不能为了便利隐式重分布，否则破坏 view-like 语义。

**建议修改**：确认 NPU 自定义策略注册没有覆盖该规则；验证别名、stride 和 backward。

**责任层**：PTA DTensor/算子策略。**验收**：被分片/未分片维度 unbind、非连续张量、多维 mesh、梯度回传。

**证据**：[PR #198536](https://github.com/pytorch/pytorch/pull/198536)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/__init__.py)。

### T15-034 · FsspecReader/Writer 公开及异步 staging 缓存

**P1｜Checkpoint｜存储层通用能力可继承**

fsspec 实现转为公开 API，Writer 暴露 cache_staged_state_dict 以支持 async_save；不等于 NPU D2H staging 已验证。

**建议修改**：复用存储后端，验证 NPU tensor staging 的 stream/event 与 pinned host buffer 行为。

**责任层**：PTA Checkpoint/IO。**验收**：异步保存时继续更新参数、缓存复用、存储异常、恢复 reshard、CPU staging 完整性。

**证据**：[PR #188698](https://github.com/pytorch/pytorch/pull/188698)；[V15 state_dict_saver.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/checkpoint/state_dict_saver.py)；[V15 staging.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/checkpoint/staging.py)。

### T15-035 · SAC 保留已注册 ordered effects

**P1｜激活重计算｜上游语义修复；NPU 自定义副作用需声明**

SAC 不应无意重放有序副作用；compiled MUST_RECOMPUTE 对不安全效果会拒绝。原始 c10d Work 返回值不是合法缓存边界，functional collectives 才是推荐图边界。

**建议修改**：正确注册 NPU 自定义 op 的 effect/alias；统一通信与随机数的重算策略。

**责任层**：PTA Autograd/编译器/自定义算子。**验收**：通信只执行预期次数、RNG 可复现、MUST_SAVE/MUST_RECOMPUTE、图模式错误信息。

**证据**：[PR #196956](https://github.com/pytorch/pytorch/pull/196956)；[A distributed_c10d.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/distributed_c10d.py)。

### T15-036 · 显式 grad_dtype 配置可见性

**P1｜Autograd｜通用元数据语义改变**

需区分用户显式配置的 grad_dtype 与默认推导；影响 FSDP 混合精度及梯度累积，不属于新增 HCCL collective。

**建议修改**：检查自定义 autograd/参数包装是否保留 grad_dtype；按 RC4 API 写测试。

**责任层**：PTA Autograd/训练框架。**验收**：leaf/non-leaf 查询、显式 None/FP32、BF16 参数、梯度累积与序列化。

**证据**：[PR #190852](https://github.com/pytorch/pytorch/pull/190852)；[PR #197504](https://github.com/pytorch/pytorch/pull/197504)；[V15 _fsdp_api.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/distributed/fsdp/_fully_shard/_fsdp_api.py)。

### T15-037 · 后端解析前初始化钩子

**P1｜Dynamo｜Ascend 已有 2.15 适配**

_compat/dynamo.py 对 >=2.15 安装 _dynamo_backend_init，并对旧版保留 optimize 包装；是已承接项。

**建议修改**：保留版本分支与幂等初始化，验证首次编译、后端解析重复触发和 TorchAir 不可用回退。

**责任层**：PTA Dynamo/TorchAir。**验收**：冷启动、不同 import 顺序、同进程重复 compile、初始化失败重试。

**证据**：[PR #192345](https://github.com/pytorch/pytorch/pull/192345)；[A dynamo.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_compat/dynamo.py)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/dynamo/__init__.py)。

### T15-038 · PrivateUse1 后端延迟初始化钩子

**P1｜Inductor｜新入口可用；NPU 现有加载链需核对**

上游在 device module 查找 _inductor_backend_init；Ascend 有自有 lazy loader/注册链，现有路径存在不代表所有直接 AOTI/compile_fx 入口都对齐。

**建议修改**：统一各入口在 decomposition/cache key 使用前完成注册；已提前注册的情形避免重复初始化。

**责任层**：PTA Inductor/注册层。**验收**：torch.compile、直接 compile_fx、AOTI、子进程编译，检查首次注册顺序与失败重试。

**证据**：[PR #192896](https://github.com/pytorch/pytorch/pull/192896)；[V15 common.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/_inductor/codegen/common.py)；[A _dynamo.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/utils/_dynamo.py)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/__init__.py)。

### T15-039 · 设备 C++ wrapper 与硬件属性扩展钩子

**P2｜Inductor｜Ascend 已有对应实现**

NPU DeviceOpOverrides 实现 uses_gpu_cpp_wrapper；NpuInterface 实现 get_multi_processor_count，>=2.15 不再套旧版补丁。

**建议修改**：按上游正式钩子回归，减少重复 patch；不要把已回退的早期 PR 方案当成 RC4 功能。

**责任层**：PTA Inductor。**验收**：Python/C++ wrapper、不同 SoC vector_core_num、子进程编译和设备选择。

**证据**：[PR #190615](https://github.com/pytorch/pytorch/pull/190615)；[A inductor.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_compat/inductor.py)；[A _dynamo_device.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/utils/_dynamo_device.py)；[A device_op_overrides.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/codegen/npu/device_op_overrides.py)。

### T15-040 · 缓存系统信息与 ATen device type 扩展

**P1｜Inductor｜Ascend 已有对应实现**

NpuInterface.get_cache_system_info 返回设备名/CANN；aten_device_type 返回 at::kPrivateUse1，兼容层按 2.15 切回上游机制。

**建议修改**：验证 CANN/SoC 变化能正确隔离缓存，避免升级后复用旧编译产物。

**责任层**：PTA Inductor/缓存。**验收**：不同 CANN、SoC、compile options、跨进程缓存复用与失效。

**证据**：[PR #193908](https://github.com/pytorch/pytorch/pull/193908)；[PR #193904](https://github.com/pytorch/pytorch/pull/193904)；[A _dynamo_device.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/utils/_dynamo_device.py)；[A device_op_overrides.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/codegen/npu/device_op_overrides.py)；[A inductor.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_compat/inductor.py)。

### T15-041 · 按设备命名空间传递 compile options

**P1｜Inductor｜新公共机制；NPU 配置注册待全入口验证**

上游支持 options={'<device>.<key>': value}，要求 backend 注册 device_custom_config；不能仅凭 NPU config 对象存在就宣布全入口可用。

**建议修改**：确认注册参数、子进程传播、AOTI 与缓存 key 一致；继续支持既有配置时避免双份状态。

**责任层**：PTA Inductor/配置。**验收**：npu.* 选项、无效 key、worker 传播、后端切换、缓存命中隔离。

**证据**：[PR #194998](https://github.com/pytorch/pytorch/pull/194998)；[V15 common.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/_inductor/codegen/common.py)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/__init__.py)；[A _dynamo.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/utils/_dynamo.py)。

### T15-042 · 注册设备 Stream/Event 与 PrivateUse1 tensor 构造器

**P1｜Dynamo｜增量增强；NPU 已注册 DeviceInterface**

Stream/Event 的基础通用化早在 2.14；2.15 延续完善类型发现及 NPU Tensor class 进入图的路径。

**建议修改**：删除重复补丁前做多入口追踪回归，避免将该领域全部算成 2.15 首次支持。

**责任层**：PTA Dynamo。**验收**：torch.npu.Stream/Event、tensor class 构造、当前设备/stream guard、多设备图缓存。

**证据**：[PR #194343](https://github.com/pytorch/pytorch/pull/194343)；[PR #195432](https://github.com/pytorch/pytorch/pull/195432)；[A dynamo.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_compat/dynamo.py)；[A _dynamo_device.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/utils/_dynamo_device.py)；[V15 user_defined.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/_dynamo/variables/user_defined.py)。

### T15-043 · 跨流释放安全推广到 accelerator

**P0｜Inductor｜上游基础能力可继承；NPU 实现需验**

编译器调度中的跨流同步/释放依赖推广至多加速器；仍依赖设备 overrides 和 allocator 的实际语义。

**建议修改**：检查 NPU 生成事件、wait 和 storage 复用的位置，特别是通信计算重叠路径。

**责任层**：PTA Inductor/Allocator。**验收**：并行图、多流异步通信、地址复用压力、graph capture、长时间数值一致性。

**证据**：[PR #197187](https://github.com/pytorch/pytorch/pull/197187)；[A device_op_overrides.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/codegen/npu/device_op_overrides.py)；[A overlap_scheduling.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/fx_passes/overlap_scheduling.py)。

### T15-044 · compile_on_one_rank 的流观测可跨 rank 复用

**P1｜编译分布式｜新优化需 NPU 多 rank 验证**

默认设备/流的观测可使用 rank 相对信息；显式设备索引、stream 输入等仍有边界，不能理解为任意图只需编译一次。

**建议修改**：验证 NPU raw stream、设备索引和缓存 artifact 的 rank 无关性；对不可移植图明确回退。

**责任层**：PTA Dynamo/Inductor/分布式。**验收**：各 rank 不同 device id、默认/自定义流、显式设备常量、图一致性和首轮编译耗时。

**证据**：[PR #196939](https://github.com/pytorch/pytorch/pull/196939)；[PR #196940](https://github.com/pytorch/pytorch/pull/196940)；[A _dynamo_device.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/utils/_dynamo_device.py)；[A device_op_overrides.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/codegen/npu/device_op_overrides.py)。

### T15-045 · PrecompileSession 多图捕获与 artifact

**P2｜预编译｜实验能力；NPU 未做运行认证**

提供调用方驱动的多图捕获，涉及图断点续接和前/反向产物；存在 DDPOptimizer 等受限场景。

**建议修改**：按 NPU backend 的产物格式、设备依赖和缓存生命周期建立最小链路，再评价冷启动收益。

**责任层**：PTA Dynamo/Inductor/TorchAir。**验收**：多 graph break、训练 backward、导出加载、进程重启、设备型号变化与错误回退。

**证据**：[PR #198137](https://github.com/pytorch/pytorch/pull/198137)；[PR #198136](https://github.com/pytorch/pytorch/pull/198136)；[PR #197989](https://github.com/pytorch/pytorch/pull/197989)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/dynamo/__init__.py)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/__init__.py)。

### T15-046 · FlexAttention 布局、autotune 与 mod 增强

**P1｜Attention｜Ascend 已有实现但存在硬件/形状边界**

2.15 更新涉及 inline asm mod、捕获 buffer autotune、GQA decoding 布局。NPU FlexAttention 依赖 Triton Ascend，文档限定部分 A5 型号；CUDA inline asm 不能照搬。

**建议修改**：复用 NPU lowering，按实际硬件/shape 扩展；分别校验 score_mod/mask_mod、GQA 和 backward。

**责任层**：PTA Inductor + Triton Ascend。**验收**：静态/动态头维、head_dim 下界、block mask、GQA、前后向与 autotune 缓存。

**证据**：[PR #193459](https://github.com/pytorch/pytorch/pull/193459)；[PR #194555](https://github.com/pytorch/pytorch/pull/194555)；[PR #198543](https://github.com/pytorch/pytorch/pull/198543)；[A overview.md](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/docs/feature/flex_attention/overview.md)；[V15 flex_attention.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/nn/attention/flex_attention.py)；[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/__init__.py)。

### T15-047 · SDPA/CPU FlashAttention/CUDA 内核改进

**P1｜Attention｜部分设备专属；按语义判断迁移**

CPU AMX 和 CUDA cp.async 改进没有直接 NPU 代码可搬；bottom-right 因果 mask 等语义修复需检查 NPU attention 是否存在同类差异。

**建议修改**：将语义与 kernel 实现分开：Q>K、变长、mask 梯度先对参考结果，性能再定位 NPU kernel。

**责任层**：op-plugin/CANN + PTA Attention。**验收**：Q>K/Q<K、causal 对齐、变长、FP16/BF16/FP32、前后向边界。

**证据**：[PR #191780](https://github.com/pytorch/pytorch/pull/191780)；[PR #193632](https://github.com/pytorch/pytorch/pull/193632)；[PR #198922](https://github.com/pytorch/pytorch/pull/198922)；[V15 functional.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/nn/functional.py)；[A _npu_attention.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py)。

### T15-048 · 新增 _philox_randint_ 原生 schema

**P1｜算子/API｜未见固定 NPU 注册配置承接**

RC4 native_functions.yaml 为 CPU/CUDA 注册，NPU 原生与 op-plugin 配置未见该名字；自动生成功能/出参变体需另核查。

**建议修改**：按需求新增 NPU counter-based RNG 实现与 Meta/分发；不能用普通 randint 替换而忽略 key/counter 可复现语义。

**责任层**：op-plugin/CANN + PTA RNG。**验收**：key 确定性、low/high、整数 dtype、图捕获重放与多 rank RNG。

**证据**：[V15 native_functions.yaml](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/aten/src/ATen/native/native_functions.yaml)；[A npu_native_functions.yaml](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/aten/npu_native_functions.yaml)；[O op_plugin_functions.yaml](https://github.com/Ascend/op-plugin/blob/ce12970a169e0766b74a6b3a4fb6851ebd9964c7/op_plugin/config/op_plugin_functions.yaml)。

### T15-049 · 新增 _scaled_addmm 三个 schema

**P1｜算子/API｜未见固定 NPU 注册配置承接**

functional/in-place/out 三项新增，CUDA scaled GEMM 携带 scale/recipe/swizzle/contraction_dim；NPU 自有量化 matmul 不能仅按名字判为等价。

**建议修改**：定义逐 recipe 对应关系，支持 bias/alpha/beta/输出别名；可先组合实现，再做融合 kernel。

**责任层**：PTA 算子分发 + op-plugin/CANN。**验收**：FP8/低比特 scaling recipe、scale 布局、alpha/beta、in-place/out alias、数值与性能。

**证据**：[V15 native_functions.yaml](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/aten/src/ATen/native/native_functions.yaml)；[O op_plugin_functions.yaml](https://github.com/Ascend/op-plugin/blob/ce12970a169e0766b74a6b3a4fb6851ebd9964c7/op_plugin/config/op_plugin_functions.yaml)。

### T15-050 · 新增 cuDNN attention 内部 inplace schema

**P2｜算子/API｜CUDA 专属；非必补同名 NPU API**

_cudnn_attention_forward_no_dropout_inplace 属于 cuDNN 具体实现入口；NPU 应对齐上层 attention 语义而非 cuDNN 私有名字。

**建议修改**：若模型直接调用私有入口，改到公开 SDPA/NPU attention 适配层；只在确有依赖时提供桥接。

**责任层**：训练框架/Attention。**验收**：公开 SDPA 等价输出、mask、变长及预分配输出需求。

**证据**：[V15 native_functions.yaml](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/aten/src/ATen/native/native_functions.yaml)。

### T15-051 · FP8 isinf/isfinite 与 complex dropout

**P2｜算子/数值｜通用修复存在；NPU 覆盖路径待验**

无 infinity 编码的 FP8 类型需要正确 isinf/isfinite；complex dropout 和 nan_to_num 分解增强仍受 NPU 基础 dtype/算子支持约束。

**建议修改**：确认 PrivateUse1 覆盖没有绕开修复；支持范围按 dtype/SoC 测，不以 CPU 通用 API 文档代替设备证明。

**责任层**：op-plugin/CANN + PTA 分解规则。**验收**：FP8 特殊值、NaN、complex 梯度、eager/compile 一致性。

**证据**：[PR #197444](https://github.com/pytorch/pytorch/pull/197444)；[PR #195373](https://github.com/pytorch/pytorch/pull/195373)；[PR #190428](https://github.com/pytorch/pytorch/pull/190428)；[V15 functional.py](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/nn/functional.py)；[O op_plugin_functions.yaml](https://github.com/Ascend/op-plugin/blob/ce12970a169e0766b74a6b3a4fb6851ebd9964c7/op_plugin/config/op_plugin_functions.yaml)。

### T15-052 · Kineto 入主仓与实验配置清理

**P1｜Profiler｜需构建/包装兼容性检查**

Kineto 源码组织改变并清理部分已弃用字段；NPU profiler 的公共包装和导出格式需要跟进，不能只检查 CPU import。

**建议修改**：对 PTA profiler bindings、构建路径和 trace JSON 消费端回归；以最终字段定义为准。

**责任层**：PTA Profiler/构建。**验收**：import/profile/start/stop/export、CPU+NPU 时间线、旧配置错误信息、FR 联动。

**证据**：[PR #198648](https://github.com/pytorch/pytorch/pull/198648)；[PR #198262](https://github.com/pytorch/pytorch/pull/198262)；[PR #198265](https://github.com/pytorch/pytorch/pull/198265)；[PR #193042](https://github.com/pytorch/pytorch/pull/193042)；[A A:setup.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/setup.py)。

### T15-053 · Python 3.10 二进制构建退出；Python 3.15 支持推进

**P0｜运行环境｜发布矩阵改变；需匹配 PTA/CANN wheel**

2.15 发布矩阵下界为 Python 3.11；Dynamo 3.15 支持不自动证明 torch_npu、CANN 或三方扩展已有对应 wheel。

**建议修改**：冻结 Python/torch/torch_npu/CANN/编译器组合；升级前检查扩展 ABI 和依赖 wheel。

**责任层**：发布/构建/三方生态。**验收**：干净环境安装与 import、自定义 C++ 扩展构建、Dynamo smoke test、多进程启动。

**证据**：[PR #198233](https://github.com/pytorch/pytorch/pull/198233)；[PR #178393](https://github.com/pytorch/pytorch/pull/178393)；[PR #199356](https://github.com/pytorch/pytorch/pull/199356)；[V15 V15:RELEASE.md](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/RELEASE.md)；[A A:setup.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/setup.py)；[A A:version.txt](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/version.txt)。

### T15-054 · C++20 与 GPU 依赖矩阵边界

**P1｜运行环境｜避免误算新增差距**

C++20 在 2.14 已是要求；2.15 CUDA/ROCm/Triton 矩阵更新是上游 GPU 发布配置，不能据此认定 CANN/Ascend 支持同一版本。

**建议修改**：分开维护 PyTorch 构建要求与 NPU 依赖矩阵；核查 Triton Ascend 的 API/IR 兼容性。

**责任层**：PTA 构建/Triton Ascend。**验收**：C++20 toolchain、扩展 ABI、Triton lowering/compiler integration。

**证据**：[V14 V14:RELEASE.md](https://github.com/pytorch/pytorch/blob/2b3ec34829036a65cd9d1398ea72a0167dc37470/RELEASE.md)；[V15 V15:RELEASE.md](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/RELEASE.md)；[A A:COMPATIBILITY.md](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/COMPATIBILITY.md)。

### T15-055 · 2.15 原生 API 承接证据尚不完整

**P0｜发布与文档｜文档基线仍是 2.14**

当前 master 已声明多 PyTorch 版本构建，但最新成体系原生 API 支持清单仍位于 pytorch_2-14-0；版本号并不是全部新特性支持证明。

**建议修改**：建立 2.15 增量支持表，按 A2/A3/A5、eager/compile、dtype/shape 记录实测与条件。

**责任层**：PTA 测试/文档/发布。**验收**：每条 P0/P1 项有硬件、依赖版本、用例、结果与证据链接。

**证据**：[A A:version.txt](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/version.txt)；[A A:README.md](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/README.md)。


## 附录 B：既有能力与差距

以下项目用于保持 master/main 全景，不应全部算作 2.15 新增工作。

### BASE-001 · PTA 与上游是设备插件关系

**P0｜架构｜对比口径**

Ascend/pytorch 的主体为 torch_npu、patch、op-plugin、TorchAir 与运行时集成；不是一份应含全部 torch 目录的上游 fork。

**建议修改**：按公共能力与后端契约比对，避免目录缺失=功能缺失。

**责任层**：架构。**验收**：固定版本及 submodule SHA，分开 eager、compile、硬件依赖。

**证据**：[A A:README.md](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/README.md)；[A A:.gitmodules](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/.gitmodules)；[A A:version.txt](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/version.txt)。

### BASE-002 · 基础 collective 和 P2P

**P1｜c10d/HCCL｜已有实现**

broadcast/allreduce/reduce/allgather/reduce_scatter/alltoall/send/recv 及若干 coalesced 路径已实现，不能将并行/通信整体判为空白。

**建议修改**：把 shape、dtype、拓扑、stream 与错误语义作为差距维度。

**责任层**：PTA HCCL/测试。**验收**：常用 collective 的同步/异步、单机/多机、连续/非连续和不同 dtype。

**证据**：[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)；[A ProcessGroupHCCL.cpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp)。

### BASE-003 · canonical *_single 名称兼容

**P2｜c10d/HCCL｜已有基类兼容**

Backend 的新旧 all_gather/reduce_scatter/all_to_all 方法可通过转发调用旧方法；HCCL 保留旧命名不自动构成缺失。

**建议修改**：逐一检查实际转发链；只有最终未实现或语义不同才记缺口。

**责任层**：PTA HCCL。**验收**：公开 API 与 functional collective 均验证，防止分发绕过兼容层。

**证据**：[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

### BASE-004 · 公共 membership reconfigure

**P1｜容错/重配置｜源码未见公共实现**

HCCL 未覆盖 supportsReconfigure/get_reconfigure_handle/reconfigure/getError；reinit_process_group 主要恢复既有组，不等于成员变化重配置。

**建议修改**：实现 PTA 状态机与 HCCL 生命周期协同；把 rank 映射、Store、旧 Work generation 一起设计。

**责任层**：PTA + HCCL + 训练编排。**验收**：缩扩容/替换、训练恢复、错误幂等、故障超时与重复通信器清理。

**证据**：[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)；[A distributed_c10d.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/distributed_c10d.py)；[A distributed.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_init/registry/distributed.py)。

### BASE-005 · 公共 Window/RMA

**P1｜c10d/HCCL｜私有近似能力不能替代公共契约**

HCCL windowRegisterAndExchange/getWindowMem 与 c10d::Window 的注册、通信和同步接口不是同一协议；supportsWindow/new_window 未见覆盖。

**建议修改**：优先确定应用需求，再设计 Window 适配与 HCCL/NPUSHMEM 底层能力。

**责任层**：PTA + HCCL/NPUSHMEM。**验收**：put/get/信号/窗口销毁、跨机、异步完成、可重配置窗口一致性。

**证据**：[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)；[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)。

### BASE-006 · split/shrink 与 Options.clone/getBackendOptions

**P1｜c10d/HCCL｜公共能力未完整对齐**

私有 HCCL subcomm 不等于标准 split/shrink；缺少公开 options 克隆会影响组派生、超时和成员配置传播。

**建议修改**：补能力查询、选项复制和父子组边界，避免直接复制所有 NCCL 参数。

**责任层**：PTA ProcessGroupHCCL。**验收**：多次 split、父组销毁、不同 timeout/stream options、成员重排。

**证据**：[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)；[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)。

### BASE-007 · 高级 Future/时序/错误查询

**P1｜HCCL Work｜部分基础实现；高级接口缺口**

WorkHCCL 实现 wait/isCompleted/getFuture 等；未见 getFutureResult/getDuration/getTimeout/getSequencenumber 等覆盖。上游 blockCurrentStream 默认实现直接使用 CUDA stream，不能直接当 NPU 路径。

**建议修改**：按真实上层调用逐项补能力或明确拒绝；为 NPU 提供设备流阻塞语义。

**责任层**：PTA Work/可观测性。**验收**：wait 与 stream wait 区别、Future 回调、失败传播、超时、完成 key 和事件计时。

**证据**：[A ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)；[V15 Work.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Work.hpp)；[V15 Work.cpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Work.cpp)。

### BASE-008 · list-coalesced allgather 与 gather 边界

**P1｜HCCL collective｜条件实现/未见覆盖**

allgather_coalesced 和 into_tensor_coalesced 不是同一接口；C++ gather 带兼容模式/SoC 分支，Python 层另有实现。

**建议修改**：按公开入口逐条校验，不把某 C++ throw 分支扩大成所有 gather 均不可用。

**责任层**：PTA HCCL。**验收**：各 coalesced 变体、gather Python/C++入口、SoC 与兼容开关组合。

**证据**：[A ProcessGroupHCCL.cpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp)；[A distributed_c10d.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/distributed_c10d.py)。

### BASE-009 · recvAnysource/monitoredBarrier/位归约

**P2｜HCCL collective｜对比对象需区分**

HCCL recvAnysource 抛未实现；但 NCCL 也不提供所有 Gloo 特性。monitoredBarrier 可用 Gloo 控制组，不宜算为 NCCL 等价迁移必补。

**建议修改**：按应用调用和参考后端列需求，位归约/特殊 ReduceOp 单独测试。

**责任层**：训练框架/PTA HCCL。**验收**：Gloo 控制面+HCCL 数据面、ANY_SOURCE 与明确 src、AVG/位归约实际支持。

**证据**：[A ProcessGroupHCCL.cpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp)；[V15 Backend.hpp](https://github.com/pytorch/pytorch/blob/183c033c07fad193638317573a1cd2f246621b67/torch/csrc/distributed/c10d/Backend.hpp)。

### BASE-010 · NPUSHMEM 的完整同步协议

**P1｜对称内存｜源码存在明确未实现路径**

allocator/地址映射已存在，但 barrier/put_signal/wait_signal 和部分 multicast 路径未完整实现。

**建议修改**：将分配、跨 rank 映射、信号、屏障与 kernel 内访问分别验收；不能称为完全无对称内存，也不能称完全对齐。

**责任层**：PTA SymmMem + NPUSHMEM。**验收**：生命周期、signal 顺序、跨机、group/channel、多流、图捕获。

**证据**：[A NPUSHMEMSymmetricMemory.hpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.hpp)；[A NPUSHMEMSymmetricMemory.cpp](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.cpp)。

### BASE-011 · DTensor/TP/MoE 基础能力

**P1｜张量/专家并行｜已有适配与测试**

存在 tensor、MoE 策略、自定义算子及 TP style 测试；部分 Python 高层能力直接来自安装的 torch。

**建议修改**：在已有能力上补 placement/dtype/shape/compile 组合；白名单只表示已验证范围。

**责任层**：PTA DTensor + op-plugin。**验收**：TP+FSDP、sequence parallel、loss parallel、MoE、非均匀 shard、state_dict。

**证据**：[A __init__.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/__init__.py)；[A _moe_ops.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/_moe_ops.py)；[A test_tp_style.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/test/distributed/tensor/parallel/test_tp_style.py)；[A dtensor_supported_apis.md](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/docs/zh/api/native_api/dtensor_supported_apis.md)。

### BASE-012 · CP attention 适用范围

**P1｜上下文并行｜已有实现但限制明确**

NPU 实现主要支持 4D BNSD；pse/padding_mask/prefix/实际变长长度/sink 等参数有限制，causal/load-balance 与 sparse_mode 有条件，compile 支持不能从 eager 推断。

**建议修改**：迁移前按模型 attention 配置对照；需要新组合时协调 attention kernel 与 CP Python 算法。

**责任层**：PTA CP + op-plugin/CANN。**验收**：causal/noncausal、变长、mask、4D布局、load_balance、前后向、多机、compile。

**证据**：[A _attention.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_attention.py)；[A _npu_attention.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py)。

### BASE-013 · GPipe/1F1B/interleaved 等基础

**P1｜流水并行｜已有适配**

Ascend 有 FX/pipelining patch；上游 Python schedule 大量可继承；缺口主要是新 schedule 与通信/内存生命周期组合认证。

**建议修改**：围绕 2.15 新动作扩展回归，而不是重建整套 pipeline 框架。

**责任层**：PTA PP/训练框架。**验收**：GPipe、1F1B、interleaved、zero-bubble，多 stage、多微批与 HCCL P2P。

**证据**：[A _pipelining_patch.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/pipelining/_pipelining_patch.py)。

### BASE-014 · 存储、分布式状态与 RPC 组合

**P1｜Checkpoint/RPC｜有实现；硬件矩阵不完整**

存在 FSDP state_dict、RPC 注册与 DCP 文档条目；CPU 通用逻辑和 NPU tensor staging/transport 必须分别验证。

**建议修改**：补异步 staging、重分片恢复、RPC 设备映射和 tensor 生存期用例。

**责任层**：PTA Checkpoint/RPC。**验收**：保存时更新参数、跨 mesh 恢复、异常恢复、RPC CPU/NPU tensor及多进程退出。

**证据**：[A test_fully_shard_state_dict.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/test/distributed/fsdp2/test_fully_shard_state_dict.py)；[A backend_registry.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/distributed/rpc/backend_registry.py)。

### BASE-015 · Inductor overlap 的估时模式

**P1｜编译/通信重叠｜部分能力明确受限**

NPU override 提供 benchmark/custom 途径，但 analytical compute/collective 与 deterministic 路径含未实现异常。

**建议修改**：先建立 NPU 实测模型，再决定补分析模型；不能把 pass 存在当作所有模式可用。

**责任层**：PTA Inductor/HCCL 性能。**验收**：各 estimator 模式、调度重排合法性、通信重叠率与端到端吞吐。

**证据**：[A overlap_scheduling.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/fx_passes/overlap_scheduling.py)。

### BASE-016 · NPU AOTI 部署范围

**P1｜AOTI/Export｜已有文档；硬件有限定**

AOTI 文档示例使用 torch.export；支持范围偏 A5/950DT，不能据某些原生 API 表的 export 不支持项断言整个 export 链不存在。

**建议修改**：按硬件/模型/自定义算子拆 export 捕获、编译、打包和运行四阶段测试。

**责任层**：PTA Inductor/AOTI。**验收**：save/load、动态 shape、C++ runtime、target SoC、custom op 与设备 stream。

**证据**：[A overview.md](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_inductor/docs/feature/aoti/overview.md)。

### BASE-017 · 公共 Python API 与设备执行能力

**P1｜量化/稀疏/复杂 dtype｜文档标签不可替代设备矩阵**

量化 API 中不少属于 CPU 图变换；NPU 注册层显式排除部分 qint dtype。FP8/低比特 NPU 自定义算子能力不等同于 torch.ao 全路径原生支持。

**建议修改**：按算子、dtype、布局、量化 recipe、稀疏格式和 eager/compile 建矩阵。

**责任层**：op-plugin/CANN/PTA。**验收**：公开 API 到最终 kernel 的 dispatch 追踪、CPU fallback 和数值范围。

**证据**：[A backend.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_init/registry/backend.py)；[O op_plugin_functions.yaml](https://github.com/Ascend/op-plugin/blob/ce12970a169e0766b74a6b3a4fb6851ebd9964c7/op_plugin/config/op_plugin_functions.yaml)。

### BASE-018 · API 表重复与相互矛盾

**P1｜支持文档｜文档证据存在冲突**

ReadItem 的 A5 标签有重复冲突；PrepareModuleInput 文档与已有测试文件不一致；Module.npu 标签与动态生成方法也需核对。测试存在不代表已经通过。

**建议修改**：修正文档并关联测试版本与实际硬件结果；不要自动把缺页或负标签升级为确定代码缺陷。

**责任层**：PTA 测试/文档。**验收**：以每条 source 行和测试入口建立核查单。

**证据**：[A test_tp_style.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/test/distributed/tensor/parallel/test_tp_style.py)；[A backend.py](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/torch_npu/_init/registry/backend.py)。

### BASE-019 · TorchAir 精确子模块尚未深审

**P1｜子模块/依赖｜明确证据边界**

父仓固定 TorchAir SHA 未在可访问 GitHub 镜像检出；本报告不拿另一个 TorchAir head 冒充该版本。op-plugin 固定 SHA 已读取。

**建议修改**：后续在目标构建环境补审该 TorchAir SHA 及 CANN/Triton 版本，完善 GE 动态图/分布式编译矩阵。

**责任层**：PTA/TorchAir/发布。**验收**：submodule checkout 精确 SHA、编译与转换器清单、端到端模型覆盖。

**证据**：[A A:.gitmodules](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/.gitmodules)；[A A:COMPATIBILITY.md](https://github.com/Ascend/pytorch/blob/6043c355f2e321fd48642ba6bd8cf92302394de5/COMPATIBILITY.md)。


## 附录 C：交付清单及使用方法

- **2.15重点**：55 项，先按优先级和责任层筛选。
- **既有能力与差距**：19 项，防止将已有实现误判为缺失或将旧 gap 重复计为 2.15 新增。
- **c10d接口**：89 条虚接口记录；“未覆盖”必须结合基类默认行为解释。
- **原生API底表**：3,320 条原始支持记录，保留产品标签、限制和源码行链接；基线为 2.14 文档。
- **2.15提交清单**：3,129 条 compare 提交，保留 revert；关键词分类仅用于导航。
- **2.15文件差异**：六个核心目录的 5,674 个净文件变化。
- **main额外差异**：五个核心目录相对 RC4 的 922 个文件变化。
- **ATen新增**：5 条显式 schema，以及 NPU 承接判断。

建议在矩阵副本增加“负责人、目标版本、实机结果、测试链接、关闭日期”作为执行跟踪字段。本文件中的“责任层”是技术分工建议，不代表具体团队已经接受任务。


## 附录 D：本轮补充范围与证据使用

- CP：五个核心实现文件及 local_map/register_sharding 邻接接口，区分两项新增修复与既有算法。
- EP/TokenSwitch：路由签名、两种输出布局、梯度缓冲区、索引回归、普通指针/窗口适用性和跨 DSO devicecomm。
- c10d：§3.5 的十组接口/消费者核查，并补 HookOpName、NaN 检查、Store 变化的非新增边界。
- 对称内存与 transport：58 个 RC4 文件（7+40+11），39 个净变化文件（1+27+11）；该集合与 c10d 范围相交，不重复相加。
- 所有新增事实仍按固定 Git 对象和 PTA 源码判断；候选风险与验收建议不视为已复现故障或已通过认证。外部 Excel 的 55 项原编号保持原统计，未取得附件时不宣称同步。
