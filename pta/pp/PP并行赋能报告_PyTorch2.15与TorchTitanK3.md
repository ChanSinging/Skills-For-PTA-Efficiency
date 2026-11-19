# PP 并行赋能报告：PyTorch 2.15、 TorchTitan 与 batch_isend_irecv算子通信

## 一、batch_isend_irecv 算子通信：PP 叠加 TP 死锁分析

PP 通过批量 P2P 发送、接收激活和梯度。分析 `batch_isend_irecv` 相关通信时，除了核对邻居和收发顺序，还要检查底层 group/coalescing 区间是否混入了其他线程的通信。**不同进程组并不自动意味着 group 执行状态相互隔离。**

以下案例来自 **Ascend 910B2 × 8、CANN 9.1.0-T101、torch 2.9.0+cpu / torch_npu 2.9.0.post9** 的独立复现。复现用 `_coalescing_manager` 构造 PP 的通信合并区间，分析批量 P2P 与 TP 集合通信并发时的机制；不是后文 2.15 特性测试或 K3 训练的新增实测结果。

### 1.1 TaskQueue 怎样让 PP 与 TP 通信混入同一 group

业务中，后台线程执行 PP 的批量发送/接收，主线程执行 TP 的 AllReduce 等集合通信。默认 `TASK_QUEUE_ENABLE=1`、`PER_STREAM_QUEUE=0` 时，同一设备上不同线程的通信调用汇到同一个队列消费线程执行。

后台线程打开 PP 的 group 区间后，主线程此时发起的 TP 通信也在同一消费线程执行，因而进入尚未关闭的 group。虽然 PP、TP 使用不同进程组，group 状态仍在执行线程上被共用，最终混入点对点通信和集合通信，超出材料所引用的 HCCL group 使用约束。

本次日志显示，两条 AllReduce 入组时先小后大，出组提交时却先大后小；其他 TP Rank 没有进入该 group，仍按程序顺序提交：

| 对照项 | Rank 0 | 其他 TP Rank |
| --- | --- | --- |
| 程序调用顺序 | 4KB → 1MB | 4KB → 1MB |
| 实际提交顺序 | **1MB → 4KB** | **4KB → 1MB** |
| 结果 | 同一通信位置的数据量无法匹配，双方互相等待 | 同一通信位置的数据量无法匹配，双方互相等待 |

**因果链：TaskQueue 汇聚不同线程 → TP 通信混入 PP group → 本次组内提交顺序改变 → 与其他 Rank 顺序失配 → 死锁。**

日志表明 group 已完成提交，因此不是“通信完全没有下发”。完成事件提前触发、主线程继续运行是伴随现象；死锁的直接原因是通信顺序失配。大包先发的对照场景可以通过，说明该混用不一定每次失败，但不能据此认为它可靠。

### 1.2 为什么 GPU / NCCL 同类写法未出现该问题

材料分析的 GPU / NCCL 路径在各自发起线程执行调用，group 状态按线程隔离，没有将不同线程的通信汇到同一 TaskQueue 消费线程的过程。因此，后台线程的 PP group 不会收进主线程的 TP 通信。这解释了本次场景的平台差异；分析重点是调用线程和 group 作用范围，不能简单归因于驱动版本。

### 1.3 配置影响与已验证的规避方法

| 配置 | 本次验证中的行为 | 处理建议 |
| --- | --- | --- |
| `TASK_QUEUE_ENABLE=1`、`PER_STREAM_QUEUE=0`（默认） | PP group 可能混入 TP 通信，小包→大包场景死锁 | 避免依赖上述并发写法 |
| `TASK_QUEUE_ENABLE=1`、`PER_STREAM_QUEUE=1` | 未出现该死锁，但 group 操作与收发落到不同队列，批量 P2P 退化为逐条发送 | 不作为正式修复，需评估语义与性能 |
| `TASK_QUEUE_ENABLE=0` | 通信回到各自发起线程；四组对照场景均通过 | 已验证的临时规避方案，需评估关闭队列优化后的性能 |

现场可在启动业务进程前设置：

```bash
export TASK_QUEUE_ENABLE=0
```

这个案例说明：**排查 PP 通信长等待时，要同时核对线程、队列、group 边界及各 Rank 的实际通信顺序，不能只看 Python 调用顺序或 `Work.wait()` 是否返回。** 上述配置是已有环境中的规避结果，不能直接视为其他构建的修复结论。

案例依据：[客户简版结合文档](../tq_1_pp死锁/PP叠加TP死锁问题分析-客户简版.md) · [客户分析与复现证据](../tq_1_pp死锁/CUSTOMER-BRIEF-hccl-coalescing-deadlock.md)

## 二、PP 并行原理

### 2.1 一次训练 step 怎样在不同卡上执行

PP 沿模型深度切分网络。**Stage 是一段模型，PP rank 是承载 stage 的进程，microbatch 是被依次送入流水线的数据单元。** 当每个 PP rank 承载多个 stage 时，这些 stage 通常称为虚拟 stage。单个 microbatch 仍要依序经过整条模型。多个 microbatch 错开后，不同卡才能同时工作。

```text
microbatch m：  tokens → Stage 0 ── 激活 ──→ Stage 1 → loss
反向传播：               Stage 0 ←─ 激活梯度 ─ Stage 1 ← ∂loss
每个 stage 在本地计算自己的参数梯度；有 DP/FSDP 时，按各自的 DP 组同步梯度。
```

以 8 卡 `PP2 × DP-shard4` 为例，有两段模型，每段由四个 rank 分片。K3 实验里的 EP4 从 dense DP 区域划出，world size 仍是 8。

### 2.2 从 GPipe 到 Zero-Bubble

下面是两级 PP、3 个微批的理想示意。F、B 均按一拍计算，略去通信。数字代表微批编号。同一列表示两个 rank 同时执行。

| 调度 | PP rank | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPipe | 0 | F0 | F1 | F2 | · | · | B2 | B1 | B0 |
| GPipe | 1 | · | F0 | F1 | F2 | B2 | B1 | B0 | · |
| 1F1B | 0 | F0 | F1 | · | B0 | F2 | B1 | · | B2 |
| 1F1B | 1 | · | F0 | B0 | F1 | B1 | F2 | B2 | · |

- **GPipe** 把 forward 跑完再做 backward。stage 0 在 t2 已有 3 个微批的激活等待反向。若 stage 均衡且忽略通信，设 stage 数为 P、微批数为 M，理想气泡比例约为 `(P−1)/(M+P−1)`。增加 M 能摊薄气泡，也会改变激活驻留量或单微批计算形状。
- **1F1B** 预热后交替前反向。示意里 stage 0 最多有 2 个未做反向的微批，节省激活驻留。两种调度在这个理想例子里都需要 8 拍。
- **Interleaved1F1B** 每 rank 放多个虚拟 stage。PP4、每 rank 两 stage 时，逻辑 stage 映射为 `0,1,2,3,0,1,2,3`，有跨轮次的 `3→0` 跳转。切分更细带来调度空间，也会增加 stage 跳数和管理开销。
- **InterleavedZeroBubble（IZB）/ ZBVZeroBubble** 将 backward 拆成输入梯度 `I` 和权重梯度 `W`。优先算 I，使上游能继续反传，W 可延后填空档。激活或重算所需状态可能要留到 W。ZBV 采用 V 形放置，例如 PP4 的 `0,1,2,3,3,2,1,0`，转折在 rank 3 本地。**DualPipeV** 也用 V 形，并安排前向与反向重叠。真实气泡和吞吐取决于各段 F/I/W 的耗时、通信和显存约束。

### 2.3 对照 PyTorch 源码读一遍 step

| 位置 | 职责 | 排查入口 |
| --- | --- | --- |
| `_IR.py` / `stage.py` | `pipeline()` 通过 export 和切点生成 stage。手动方式把各段模型交给 `PipelineStage` | 层、embedding、head 放在哪个 stage，I/O 的 shape、dtype、梯度属性和位置参数是否匹配 |
| `microbatch.py` / `schedule.step()` | 从整批切微批，也可接收预切的 `arg_mbs`、`kwarg_mbs`、`target_mbs` | 微批数、标签所在 stage、损失归一化和 `scale_grads` 是否一致 |
| `schedules.py` | 排列 F/B 或 F/I/W。多 stage runtime 将逻辑动作扩展成 SEND/RECV、FSDP UNSHARD/RESHARD/REDUCE 等动作 | gap 之前在等邻居、参数 all-gather，还是本地计算 |
| `stage.py` / `_p2p.py` / `_backward.py` | 初始化边界元数据、发收激活和梯度、执行本地反向 | 首步停在 metadata 时结合上下游日志，区分先发异常与接收端等待 |

手写 stage 可以提供输入、输出和梯度样例来确定边界，也可由运行时推断。组合 DTensor 时，还要让接收端按正确的 mesh 和 placements 重建本地表示。排查数值时，先对齐输入、初始权重、有效 token 和梯度归一化，再逐个比输出、梯度、参数更新。排查显存时，把**激活存活、P2P buffer、FSDP 已 unshard 参数**分别量化，后面三类 2.15 特性分别作用于这些对象。

原理资料：[PP 代码导读](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/pta/pp/pipelining_code_guide.md) · [PyTorch 2.15 PP API](https://docs.pytorch.org/docs/2.15/distributed.pipelining.html) · [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241)

## 三、PyTorch 2.15 PP 特性与上游用例

### 3.1 正式发布特性与代表性断言

按发布说明展开为 12 个能力点。下表的用例链接固定到 `v2.15.0`。上游机制由测试源码核对，NPU 适配结果见下一节。CUDA 图标注、后端 split 支持和上层 PP 调度的验证范围各自独立。

| 能力 | 运行时变化 | 代表用例和验证点 |
| --- | --- | --- |
| Per-edge P2P [#196666](https://github.com/pytorch/pytorch/pull/196666) | 启用后，按实际有向物理边建立 child group。同一对 rank 的两个方向分组，本地转折直接交接。2.14 的 `pipeline_per_direction_p2p` 改名为 `pipeline_per_edge_p2p`，旧名无别名，**已经有issue跟踪** | [loop 建组轮次](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L202)、[非 WORLD 父组](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule_multiproc.py#L2060)、[普通调度对拍](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule_multiproc.py#L2078)、[V 形梯度对拍](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule_multiproc.py#L2144) |
| Stage forward context [#196462](https://github.com/pytorch/pytorch/pull/196462) | `register_forward_context(factory)` 用含 stage/microbatch 索引的上下文包住 forward，可用于标记与观察 | [单 stage context](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_stage.py#L221)、[交错调度 context](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule_multiproc.py#L456) |
| 激活存活期 [#196464](https://github.com/pytorch/pytorch/pull/196464) | `analyze_pipeline_activation_liveness` 根据 F→B 或 F→W 计算逻辑 slot。调用方可据此规划复用 | [已结束 slot 可复用](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L763)、[DualPipeV 复合动作](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L954)。测试验证计划，实际分配由调用方完成 |
| 按需分配接收 buffer [#196463](https://github.com/pytorch/pytorch/pull/196463) | RECV 时分配，消费后清理，异常时回滚本轮未消费项 | [接收和消费生命周期](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L604)、[构造失败回滚](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L652) |
| 提前释放前向输出 [#196963](https://github.com/pytorch/pytorch/pull/196963) | 合法条件下在 send 完成后释放前向输出 tensor，以 `GradientEdge` 保留反向入口 | [释放后反向数值](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_backward.py#L333)、[send 完成前后所有权](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_stage.py#L442) |
| 显式等待发送 [#196726](https://github.com/pytorch/pytorch/pull/196726) | `WAIT_SEND_F/B` 将 send 的完成点写入调度计划，**已经有issue跟踪** | [WAIT lowering](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L1915)、[自定义调度显式 wait](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule_multiproc.py#L1834) |
| 发送预算 [#196727](https://github.com/pytorch/pytorch/pull/196727) | `max_outstanding_sends` 限制每 rank 未完成的发送批次，降低发送 buffer 堆积 | [发送峰值预算](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L2273)、[三种交错调度 × 预算 × 切批方式](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule_multiproc.py#L896) |
| FSDP 参数驻留 [#193972](https://github.com/pytorch/pytorch/pull/193972) | `max_active_stages` 控制目标 unsharded 参数驻留窗口，复合动作可有临时例外 | [窗口影响 lowering](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L1650) |
| FSDP unshard 前瞻 [#196706](https://github.com/pytorch/pytorch/pull/196706) | `unshard_lookahead` 控制提前发起多少个不同 stage 的 unshard。与参数驻留上限分别调节 | [full/auto/逐 rank 策略](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L1685)、[四卡 full 与 (1,1) 数值对拍](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule_multiproc.py#L1587) |
| FSDP 延后归约等待 [#196725](https://github.com/pytorch/pytorch/pull/196725) | `defer_reduce_grad_wait` 把 wait 推迟到下次归约前或 schedule 收尾，为重叠留出时间 | [WAIT_REDUCE_GRAD lowering](https://github.com/pytorch/pytorch/blob/v2.15.0/test/distributed/pipelining/test_schedule.py#L2312) |
| 跨 step 梯度累积 [#196641](https://github.com/pytorch/pytorch/pull/196641) | 对 FSDP stage，前几次 `step(finalize_gradients=False)` 累积，最后一次 True 后做一次 optimizer step | [上游 PR 实现与验证](https://github.com/pytorch/pytorch/pull/196641)，PTA 另做对照 eager 梯度与一次 SGD 更新的四卡用例 |
| CUDA graph 调度标注 [#195072](https://github.com/pytorch/pytorch/pull/195072) | CUDA graph 开启 `enable_annotations=True` 时，trace 可关联到 schedule 动作 | [上游 PR 与使用示例](https://github.com/pytorch/pytorch/pull/195072)，NPU 图等效标注单独验证 |

发布依据：[PyTorch 2.15.0 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) · [官方发布博客](https://pytorch.org/blog/pytorch-2-15-release-blog/)

### 3.2 这轮 PTA 跑了什么

按 `v2.14.0` 与 `v2.15.0` 的四份上游测试文件对照，同文件同名方法迁移不计入新增。**82 条新增或替换方法**分布于 `test_schedule.py`（51）、`test_schedule_multiproc.py`（9）、`test_stage.py`（17）、`test_backward.py`（5）。已有用例里的参数增强另计。NPU 适配使用真实 HCCL，保留 rank 布局和原数学断言。

| 口径 | 2026-11-02 实测记录 |
| --- | --- |
| 82 条方法 | 76 PASS（54 CPU/Mock、22 NPU），5 ERROR，1 条 NCCL-lazy 专属用例不适用且未执行 |
| 展开后 130 个实例 | 122 PASS、5 ERROR、3 SKIP。3 个 SKIP 来自同一参数化方法前一变体报错 |
| 已有用例增强 | 发送预算 None/4 × 三种调度 × 自动/预切微批，12 个四卡实例通过 |
| FSDP 与 PP 组合 | 四卡 DP2×PP2 的 lookahead 对拍、外层累积，以及延后等待组合通过。用的是原生 `fully_shard`，定向组合覆盖 FP32 小模型 |
| 图与性能 | 普通 NPU 图 capture/replay 数值通过。NPU graph API 在受测版本不接受 `enable_annotations`。这轮没有测试调度性能或峰值显存收益 |

5 条 ERROR 都在 per-edge 的后端能力检查处，受测 HCCL 缺少 PyTorch 标准 `split_group` 支持。关闭 per-edge 的普通四卡 PP 有通过记录。正式适配涉及 `ProcessGroupHCCL` 的子组、rank 映射和生命周期。测试构建为 torch `2.15.0+cpu`（`d0f2af8b`）、torch_npu `2.15.0+git1a25e6b`、Ascend 910B2。档案核对了 PP 目录 12 个 Python 文件与正式版一致，C++ 后端仍按受测构建记录。

实测依据：[82 条逐例清单及复现入口](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/pta/pp/PyTorch_2.15_PP_feature_npu_patch.md:255) · [HCCL split 适配评审与验收设计](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/PR196666_PTA_A5_adaptation.md)

### 3.3 分享时演示的两条上游用例

在 PyTorch **源码 checkout** 的 `v2.15.0` 测试环境运行下列命令。第一条为 CPU/Mock，用来读 slot 分配断言。第二条需要上游支持的四卡加速器环境，测试 harness 自行启动 worker。NPU 执行使用上面实测清单中的适配版及对应 launcher。

```bash
python test/distributed/pipelining/test_schedule.py ScheduleTest.test_pipeline_activation_liveness_reuses_completed_slots
python test/distributed/pipelining/test_schedule_multiproc.py ScheduleTest.test_unshard_lookahead_fsdp_parity
```

## 四、TorchTitan K3 用例与训练任务

### 4.1 从 PP 单链路到 K3 7B 训练的适配

- **模型跨 stage。** K3 的 AttnRes 状态是 `block_residual_TND [T,N,D]`。T 为微批 token，N 为已有 block 状态数，D 为 hidden dimension。stage 与下一 stage 交接 hidden 和 residual stack。最后 stage 才做最终 AttnRes 和 loss。Loop 放置可在同一 rank 的虚拟 stage 间复用历史块，只发接收方缺少的块。普通 1F1B 每 rank 一 stage，仍发整栈。当前 K3 的 block cache 依赖 loop 放置，V 形实验使用 `attn_res_cache=False` 发整栈。 [K3 PP AttnRes 设计](D:/Dataall/dev/open-source/titan/k3/torchtitan/models/kimi_k3/pipeline_parallel/PP_ATTN_RES_CACHE.md)
- **算子设备适配。** Short causal conv 与 KDA 从 CUDA 路径迁到 NPU reference、分块/native 和融合实现。单算子要保住 depthwise 语义、packed 文档重置、跨 chunk 递推和梯度。训练 launch 要看实际 backend 和源码指纹。KDA 的选择由设备与配置决定，NPU 单卡、FSDP 和 PP 都会遇到同一类要求。 [A5 调试总结](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/Kimi_K3_A5_NPU_Debug_Summary_20261027.md:250) · [KDA hybrid 补丁](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/a5_kda_hybrid_patch.py)
- **运行时与集群。** 早期 metadata 兼容 hook 仅切换 NPU stage 的 object metadata 收发模式并加日志，训练激活的 P2P 路径照常。64 卡迁移则依靠恢复各节点宿主路径上的 editable Triton-Ascend、统一网卡和端口配置、清理旧进程后重启。诊断顺序是依赖与编译、通信组、首步 metadata、前反向与 optimizer step。 [metadata 兼容实现](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/a5_pp_metadata_compat.py) · [八机迁移记录](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/Kimi_K3_8Node_64Rank_NPU_Bringup_20261115.md:97)

### 4.2 已执行的任务和结果

7B 实验使用 **K3 7.47B、13 层、32 个 routed experts、top-2** 配方，TorchTitan 0.4.0 + TorchTitan-Ascend，torch/torch_npu 2.15，Ascend 950DT。下表的 `T × M` 为**每 DP rank 每微批的 token 槽位 × PP 微批数**。实验主要用于短训、调度和资源对照。

| 用例 | 配置 | 完成情况与指标 |
| --- | --- | --- |
| 早期 910B2 1F1B | 8 卡 PP8、DP-shard1，24 层 text debug，torch 2.14 dev。首轮 2048×8，二轮 2048×16，两轮 Full AC | 首轮 10/10 步，loss 12.51644→3.38300。二轮 100/100 步，12.52020→2.07423，稳态约 22.2 s/step。二轮同时更换 KDA 分块实现、微批数和编译路径 |
| 7B 单机基准 | 8 卡 DP-shard4 × PP2，EP4，32768×8，1F1B + Full remat | 原生 EP 和 MoonEP 配对复测均完成 10 步。原生 29.0609 s、4510 名义 tok/s/卡、74.97 GiB reserved。MoonEP 26.6525 s、4918 tok/s/卡、83.56 GiB |
| 7B 双机训练 | 16 卡 DP-shard8 × PP2，EP4，32768×8，1F1B + Full remat | 10/10 步，约 29.8 s/step，4400–4413 名义 tok/s/卡，报告显存 70.5–79.2 GiB |
| IZB 显存边界 | 8 卡 DP-shard4 × PP2，EP4，7B | 无 AC 的 2048×4 完成 10 步，约 55.5–56.7 GiB。4096×4 第 4 步在 KDA 反向附近失败。Replayable AC 的 2048×4 首步约 79.1 GiB 后 OOM |
| V 形调度验证 | 8 卡、1024×4、MoonEP + Default remat，关闭 AttnRes cache | ZBV 与 DualPipeV 均 10/10 步。ZBV 2.1750 s、942 名义 tok/s/卡、38.48 GiB reserved。DualPipeV 1.4155 s、1447 tok/s/卡、36.58 GiB |
| 八机链路 demo | 64 卡 DP-shard32 × PP2，EP4，debug 模型，2048×2，1F1B | 2/2 步，8 台均正常退出。末级 loss 8.14445→7.96801。首级的负数为占位值 |
| 八机 7B 目标任务 | 64 卡同 mesh，7B、32768×8、1F1B + Full remat，计划 10 步 | 截至八机档案，这个组合尚未启动。已取得的是 64 卡 debug demo 与 16 卡 7B 目标预算两份证据 |

实验依据：[早期 10 步](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/DEBUG_REPORT_kimi_k3_npu_1f1b.md) · [早期 100 步](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/DEBUG_REPORT_kimi_k3_npu_1f1b_run2.md) · [Zero-Bubble 与重计算](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/docs/kimi_k3_zero_bubble_pp_activation_remat.md:125) · [MoonEP 三组对照](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/Kimi_K3_MoonEP_PP_Comparison_20261115.md:35) · [64 卡 demo 与目标任务](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/Kimi_K3_8Node_64Rank_NPU_Bringup_20261115.md:129)

### 4.3 怎么解释结果，怎么复现

**32k×8 已验证的配方是 1F1B + Full remat。** 单机 MoonEP 配对实验双方开启 expandable segments，step 3–10 平均步耗时降低 8.29%，名义吞吐提升 9.04%，最大 reserved 上升 8.59 GiB。原始分配器设置下 MoonEP 在第 5 步 OOM。单机名义全局预算为 `32768 × 8 × 4 = 1,048,576` slots/step，配对日志每步有效 token 仅 2289–2962。32768 是微批 token 槽位预算，这组最大 context length 为 2048。吞吐使用槽位计算，HBM 口径以 PyTorch reserved 为主，日志 MFU 使用 A100 回退峰值。

**Zero-Bubble 与重计算需要按策略组合验证。** F/I/W 让部分状态活到 W，Replayable AC 两次反传时的重放与保留图会增加显存压力。V 形本轮只有 16,384 slots/step，且使用 MoonEP + Default remat。它证明了短程组合能运行，目标预算、专家回放覆盖率和 Full 策略还需验证。TorchTitan GPU CI 有 Llama3 的 IZB/ZBV + Full remat 用例。NPU 日志加载的 `199884 / 200238 / 200199` 是 TorchTitan 进程内兼容 backport，NPU K3 的各组合结果以实际日志为准。 [GPU CI 配方](D:/Dataall/dev/open-source/titan/k3/tests/integration_tests/features.py:415) · [兼容补丁实现](D:/Dataall/dev/open-source/titan/k3/torchtitan/_torch_compat/_pipelining_edits.py:7)

| 复现入口 | 参数或查证点 |
| --- | --- |
| 单机 7B 基准 | `run_kimi_k3_7b_pp.sh`，`CONFIG=kimi_k3_7b_npu_1f1b_ac K3_TOKENS=32768 K3_MBS=8 K3_STEPS=10` |
| MoonEP 受控对照 | 实验目录用 `run-expandable-comparison.sh` 和 `comparison_recipe.py`。对照 step 3–10 的 `step_end` 与全 rank reserved |
| 双机或八机 | 双机配置 `kimi_k3_7b_npu_1f1b_ac_2node`。八机脚本每节点传入自己的 node rank，demo 用 `kimi_k3_debugmodel_npu_8node_demo` 与 2048×2×2；7B 目标配置为 `kimi_k3_7b_npu_1f1b_ac_8node` |
| 验收记录 | 保存 torch/torch_npu 构建、解析后的 schedule、stage mapping、末级 loss、各 rank 步数和退出状态。比较吞吐时再固定数据、packing、token 预算、remat 和分配器 |

复现依据：[单机配置与命令](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/docs/kimi_k3_zero_bubble_pp_activation_remat.md:381) · [MoonEP 复现入口](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/Kimi_K3_MoonEP_PP_Comparison_20261115.md:228) · [八机启动手册](D:/Dataall/dev/open-source/Skills-For-PTA-Efficiency/torchtitan/k3_train/Kimi_K3_8Node_64Rank_NPU_Bringup_20261115.md:192) · [八机启动脚本](D:/Dataall/dev/open-source/titan/k3/run_kimi_k3_7b_pp_8node.sh)

### 4.4 DP/FSDP 与 PP 的选择及局限性

**策略选择：**FSDP/ZeRO-3 能满足显存和通信要求时，优先不引入 PP。若机间带宽受限，参数收集、梯度同步无法被计算掩盖，可评估机间 PP、机内 FSDP/TP；多层累计占用超显存时，也可沿深度切分。但单个 Block 自身放不下，仍需层内切分、算子分块或卸载，单靠 PP 不够。

**传输内容：**PP 前向主要传 stage 边界的激活，反向传对应激活梯度，通常不传整段模型参数；DP/FSDP 通信仍独立存在。通信量取决于微批大小、序列长度、隐藏维度和精度。K3 还传 AttnRes 历史残差栈，不能笼统认为流量很小。

**主要局限：**PP 增加调度和排障复杂度，并可能产生流水线气泡、吞吐损失及显存不均衡；最慢 stage 限制全局速度，激活和收发 buffer 也会占用显存。K3 应在相同有效 token、全局 batch 和精度下，对照实测吞吐、峰值显存及通信等待后选择。

参考：[PyTorch PP](https://docs.pytorch.org/docs/2.15/distributed.pipelining.html#why-pipeline-parallel) · [K3 残差传输设计](D:/Dataall/dev/open-source/titan/k3/torchtitan/models/kimi_k3/pipeline_parallel/PP_ATTN_RES_CACHE.md)
