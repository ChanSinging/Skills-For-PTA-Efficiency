# PyTorch 2.15 PP 新增特性与 NPU 用例适配、执行情况分析

## 1. 范围、实测环境与结果摘要

本报告只分析 **PyTorch 2.15 新上线PP特性及新增/强化用例**。已在用户服务器 `179.174.1.2` 的 `cxy-pta` 容器、最终指定的 **titan_2.15** 环境完成实测并回填。先前torch215中的探索性CPU结果不重复计入下列正式统计。

| 环境项 | 实际取证 |
| --- | --- |
| Python | `/home/cxy/conda/envs/titan_2.15/bin/python`，Python 3.12 |
| torch | `2.15.0+cpu`，Git `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e` |
| torch_npu | `2.15.0+git1a25e6b` |
| NPU | Ascend 910B2，8卡可见；测试限定物理4–7号卡，进程内逻辑0–3 |
| 驱动工具 | npu-smi 26.1.1 |
| CANN路径 | `/home/cxy/conda/cann-9.2.0` |
| HCCL测试超时 | HCCL_CONNECT_TIMEOUT=120、HCCL_EXEC_TIMEOUT=120 |
| 上游测试基线 | 正式 `v2.15.0`，`31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457` |
| 运行时代码一致性 | 服务器torch的Git SHA不同，但PP目录全部12个Python文件按统一换行计算的SHA256与正式基线一致；不据此声称整个torch/C++实现相同 |
| 取证完成时间 | `2026-11-02T19:57:44.490272+08:00`（北京时间；原日志保留服务器时间） |

**82条新增/替换方法记录的最终结果：76条通过，其中54条CPU/Mock、22条NPU；5条ERROR，均为per-edge P2P的HCCL标准split_group缺口；1条NCCL-lazy专属用例不直接适用于HCCL，未伪装成SKIP。** 展开参数后实际运行130个unittest实例：122通过、5报错、3因同一参数化方法前一变体失败而SKIP。方法数与参数实例数分别统计。

另外完成：发送预算既有方法增强的12个四卡参数实例全部通过；两组四卡DP2×PP2补充测试（外层累积、延后归约+前瞻组合）四rank均通过。NPU普通图回放通过，但NPU graph API不接受CUDA的 `enable_annotations` 参数，图标注等效适配仍未完成。

## 2. 2.15 正式发布的 PP 特性总表

依据：[官方2.15 Release](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) 与 [官方发布博客的分布式训练章节](https://pytorch.org/blog/pytorch-2-15-release-blog/)。官方Release的8组PP条目展开为下列12项工程能力。博客将PP和FSDP2并列介绍；这里只保留影响PP编排的部分，不把独立混合精度等能力算成PP新增。官方仍标注API Unstable。

| 编号 | 新上线能力 | 对应PR | NPU适配判断 | 本次执行 |
| --- | --- | --- | --- | --- |
| PP-01 | 按有向rank边建立P2P通信组 | [#196666](https://github.com/pytorch/pytorch/pull/196666) | 相关CPU/Mock通过；5条四卡per-edge方法ERROR，均复现HCCL不支持标准split_group。 | 见实测结果/日志 |
| PP-02 | Stage forward context与调用元信息 | [#196462](https://github.com/pytorch/pytorch/pull/196462) | 3条单NPUcontext方法及四卡interleaved context方法通过。CompileCounter场景通过不等于TorchAir代码生成认证。 | 见实测结果/日志 |
| PP-03 | 激活存活期分析公开接口 | [#196464](https://github.com/pytorch/pytorch/pull/196464) | 5条CPU/Mock存活期分析方法通过；未测量NPU峰值内存收益或证明storage实际复用。 | 见实测结果/日志 |
| PP-04 | 接收缓冲区即时分配与消费释放 | [#196463](https://github.com/pytorch/pytorch/pull/196463) | recv状态机与事务回滚CPU/Mock方法通过；四卡PP执行成功。未单独进行allocator压力和长期地址复用测试。 | 见实测结果/日志 |
| PP-05 | 发送完成后提前释放前向输出 | [#196963](https://github.com/pytorch/pytorch/pull/196963) | 5条NPU GradientEdge方法、10条单NPU输出保留/释放方法及四卡发送后输出释放方法通过。未测量显存节省比例。 | 见实测结果/日志 |
| PP-06 | 显式WAIT_SEND_F/WAIT_SEND_B | [#196726](https://github.com/pytorch/pytorch/pull/196726) | WAIT_SEND计划/退休单测通过，四卡自定义前向显式send-wait方法通过。 | 见实测结果/日志 |
| PP-07 | 未完成发送预算max_outstanding_sends | [#196727](https://github.com/pytorch/pytorch/pull/196727) | 预算计划单测通过；四卡既有方法增强的12个实例通过：3种schedule×None/4预算×自动/预切微批。没有将预算1/2标为已测。 | 见实测结果/日志 |
| PP-08 | FSDP stage驻留上限max_active_stages | [#193972](https://github.com/pytorch/pytorch/pull/193972) | lowering方法通过；四卡PP+FSDP在max_active_stages=2下通过。未完成各上限值的性能/峰值显存曲线。 | 见实测结果/日志 |
| PP-09 | FSDP unshard前瞻unshard_lookahead | [#196706](https://github.com/pytorch/pytorch/pull/196706) | 四卡原生PP+FSDP用例通过，比较full与(1,1)前瞻的输出、loss、本地分片grad；另有补充eager参考验证。 | 见实测结果/日志 |
| PP-10 | FSDP梯度归约等待延后defer_reduce_grad_wait | [#196725](https://github.com/pytorch/pytorch/pull/196725) | 计划单测通过；补充四卡defer_reduce_grad_wait=True、lookahead=(1,1)与外层累积组合测试通过，未测通信重叠性能收益。 | 见实测结果/日志 |
| PP-11 | 跨schedule.step的外层梯度累积 | [#196641](https://github.com/pytorch/pytorch/pull/196641) | 本轮新增四卡DP2×PP2定向用例通过：两次step的finalize_gradients=False/True，逐参数梯度及一次SGD更新与eager参考一致。 | 见实测结果/日志 |
| PP-12 | 调度动作图trace标注enable_annotations | [#195072](https://github.com/pytorch/pytorch/pull/195072) | 补充NPU图回放数值通过；NPU graph不接受enable_annotations，CUDA图标注能力未证明在NPU成立。 | 见实测结果/日志 |

## 3. 新特性实现、用例及 NPU 适配分析

### PP-01 按有向rank边建立P2P通信组

**实现变化：** 配置改为 pipeline_per_edge_p2p；基于逻辑stage到物理rank的映射建立有向边组、缓存和预连接。旧 pipeline_per_direction_p2p 不是兼容别名。

**目标收益：** 隔离不同方向/物理边的通信，并统一初始化、mixed-backend、子组timeout与设备归属。

**NPU适配与验证范围：** 本次只将测试设备/后端门控迁移为NPU/HCCL，保留真实supports_splitting检查，没有Mock成True或绕过它。五条四卡用例都执行到原生split检查并报错；这是已复现的后端契约缺口，默认不启用per-edge的普通PP不由此判失败。

**上游对应测试：** [P2PInitializationTest.test_edge_groups_validate_split_support_before_reading_options](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L363)；[PerEdgeScheduleTest.test_non_world_pipeline_subgroups](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L2060)；[PerEdgeScheduleTest.test_grad_with_per_edge](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L2078)。

**验收目标：** 至少4卡；loop/V映射、非world PP子组和cpu:gloo+npu:hccl混合父组。验证所有参与rank进入一致建组轮次、继承正确timeout、输出与梯度parity。

**本次执行：** 相关CPU/Mock通过；5条四卡per-edge方法ERROR，均复现HCCL不支持标准split_group。 [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-060.log)

### PP-02 Stage forward context与调用元信息

**实现变化：** 新增PipelineStageInfo和register_forward_context(factory)；提供stage_index、microbatch_index、is_metadata_inference。注册句柄管理生命周期，context覆盖真正forward和代表性元数据探测。

**目标收益：** 按stage/微批挂接上下文，明确探测执行与训练执行，支持异常清理与compiled module包装。

**NPU适配与验证范围：** 将原CPU/Gloo单rankcontext测试迁移为NPU/HCCL，并迁移四卡interleaved测试。保留enter/exit、metadata标志、异常与compiled包装断言；编译用例仍采用原CompileCounter，不替代TorchAir或NPU图验证。

**上游对应测试：** [PipelineStageForwardContextTest.test_forward_context](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L221)；[PipelineStageForwardContextTest.test_forward_context_lifecycle_and_exceptions](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L298)；[PipelineStageForwardContextTest.test_forward_context_wraps_compiled_module](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L338)；[ScheduleTest.test_interleaved_schedule_forward_context](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L456)。

**验收目标：** 核对每个微批enter/exit、metadata标志、重复注册/移除、异常退出与无注册零开销；再验证NPU编译与多stage索引。

**本次执行：** 3条单NPUcontext方法及四卡interleaved context方法通过。CompileCounter场景通过不等于TorchAir代码生成认证。 [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-057.log)

### PP-03 激活存活期分析公开接口

**实现变化：** 新增analyze_pipeline_activation_liveness及PipelineActivationLiveness结果类型，按调度动作分析激活存活、granularity和可复用slot。

**目标收益：** 在运行前评估调度的激活峰值及复用机会。分析结果不等于运行时已经复用NPU storage。

**NPU适配与验证范围：** 原计划/数据结构算法测试在CPU运行，无须添加HCCL原语。通过仅证明分析结果的区间/slot逻辑，不代表运行时NPU已复用storage。

**上游对应测试：** [ScheduleTest.test_pipeline_activation_liveness_reuses_completed_slots](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L763)；[ScheduleTest.test_pipeline_activation_liveness_granularity](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L820)；[ScheduleTest.test_pipeline_activation_liveness_overlap_is_order_independent](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L911)；[ScheduleTest.test_pipeline_activation_liveness_with_dual_pipe_v](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L954)；[ScheduleTest.test_pipeline_activation_liveness_validation](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1095)。

**验收目标：** 计划前后动作不变；非法粒度/错误stage应拒绝；分别验证1F1B、interleaved和DualPipeV的存活区间、峰值和复用slot。

**本次执行：** 5条CPU/Mock存活期分析方法通过；未测量NPU峰值内存收益或证明storage实际复用。 [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-024.log)

### PP-04 接收缓冲区即时分配与消费释放

**实现变化：** recv buffer按实际接收需求建立和消费，校验状态转换，失败时回滚已分配/已登记批次。

**目标收益：** 减少提前驻留的接收buffer，降低多微批/多stage内存压力。

**NPU适配与验证范围：** 保留CPU/Mock状态转换和事务回滚断言；NPU多卡用例使用真实HCCL。常规PP路径已执行，独立的多流allocator压力、长期复用和显存收益未测。

**上游对应测试：** [ScheduleTest.test_stage_recv_buffer_allocation_and_consumption](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L604)；[ScheduleTest.test_recv_info_rejects_invalid_state_transitions](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L626)；[ScheduleTest.test_stage_recv_construction_is_transactional](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L652)；[ScheduleTest.test_timestep_recv_validation_releases_prior_batches](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L739)；[PipelineStageMetadataInferenceTest.test_recv_metadata_reinit_rejects_owned_buffers](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L130)。

**验收目标：** 先运行正常/重复消费/非法状态/局部失败回滚单测；再4卡多轮数据校验，统计峰值内存并检查结束后buffer drained。

**本次执行：** recv状态机与事务回滚CPU/Mock方法通过；四卡PP执行成功。未单独进行allocator压力和长期地址复用测试。 [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-019.log)

### PP-05 发送完成后提前释放前向输出

**实现变化：** 输出发送真正retire后释放可释放的Python Tensor根，反向以GradientEdge等保持必要图关系；末stage输出、自定义dw_builder和tensor subclass等路径有保留条件。

**目标收益：** 降低前向输出常驻时间，同时保持反向数值。不是send提交后立即释放所有activation。

**NPU适配与验证范围：** 启用已注册的PrivateUse1/NPU autograd变体；将输出释放单测的输入、嵌套Linear权重及单rank进程组迁移到NPU/HCCL。单rank描述符/释放测试不等于跨卡发送，另以四卡StageTest覆盖真实发送与反向。

**上游对应测试：** [StageBackwardTests.test_stage_backward_from_gradient_edge](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_backward.py#L333)；[StageBackwardTests.test_stage_backward_input_from_gradient_edge](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_backward.py#L430)；[OutputSlotReleaseTest.test_output_released_when_send_retires](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L442)；[OutputSlotReleaseTest.test_last_stage_output_never_released](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L471)；[StageTest.test_schedule_releases_output_before_backward](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L868)。

**验收目标：** 单卡逐参数grad对照Tensor-rooted backward；4卡分别测send完成前/后弱引用、批量目的地、反向先消费、输出subclass、连续重复地址复用和内存下降。

**本次执行：** 5条NPU GradientEdge方法、10条单NPU输出保留/释放方法及四卡发送后输出释放方法通过。未测量显存节省比例。 [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-001.log)

### PP-06 显式WAIT_SEND_F/WAIT_SEND_B

**实现变化：** 调度IR新增发送等待动作，pending-send tracker持有Work与buffer，支持round-trip、lowering、模拟、异常drain及显式等待跨自定义overlap。

**目标收益：** 将发送完成与buffer释放/后续计算的依赖显式化。

**NPU适配与验证范围：** 算法单测保留原Mock逻辑，四卡runtime用例将backend门控改为真实NPU/HCCL可用性检查。保留Work所有权、错误退休与显式等待断言，不将同步安全退化当性能收益。

**上游对应测试：** [TestSchedulePlan.test_pending_send_tracker_owns_and_retires_send](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1890)；[TestSchedulePlan.test_wait_send_runtime_errors](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2028)；[TestSchedulePlan.test_explicit_wait_owns_send_across_custom_overlap](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2053)；[TestSchedulePlan.test_pending_send_drained_after_action_error](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2092)；[CustomSchedulesTest.test_pipeline_schedule_runtime_eval_explicit_send_waits](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L1834)。

**验收目标：** 正常等待、重复/缺失等待、未知microbatch、action抛错后drain；4卡前向/反向发送均核对数据与源tensor保活。

**本次执行：** WAIT_SEND计划/退休单测通过，四卡自定义前向显式send-wait方法通过。 [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-059.log)

### PP-07 未完成发送预算max_outstanding_sends

**实现变化：** 对未retire的发送数量设置上限，插入/调整WAIT_SEND并检查可达性、环依赖与不可满足的预算。

**目标收益：** 约束P2P积压和源tensor驻留，提供内存与吞吐之间的调节项。

**NPU适配与验证范围：** 在NPU/HCCL上执行原test_grad_with_manual_interleaved的全部12个参数实例：Interleaved1F1B/LoopedBFS/InterleavedZeroBubble，预算None/4，pre_split False/True。保留两轮输出、loss、梯度及适用路径的send所有权断言。

**上游对应测试：** [TestSchedulePlan.test_send_budget_caps_forward_and_backward_sends](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2150)；[TestSchedulePlan.test_send_budget_uses_reachability_for_independent_receive](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2189)；[TestSchedulePlan.test_send_budget_rejects_cyclic_wait_move](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2215)；[TestSchedulePlan.test_max_outstanding_sends_validation](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2259)；[ScheduleTest.test_grad_with_manual_interleaved](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L896)。

`test_grad_with_manual_interleaved` 是既有方法新增预算配置，不按“新增方法名”重复计数。

**验收目标：** 比较None/1/2输出与grad；负数、bool、浮点应按契约拒绝；记录每rank最大pending、峰值内存、step耗时及无死锁。

**本次执行：** 预算计划单测通过；四卡既有方法增强的12个实例通过：3种schedule×None/4预算×自动/预切微批。没有将预算1/2标为已测。 [日志](PyTorch_2.15_PP实测证据/execution/budget.log)

### PP-08 FSDP stage驻留上限max_active_stages

**实现变化：** 将多stage调度中的unshard驻留上限参数化，控制lowering过程的同时活跃stage。

**目标收益：** 对PP+FSDP参数展开峰值和通信重叠进行权衡。

**NPU适配与验证范围：** 通用lowering检查直接执行；实际四卡PP+FSDP采用原生torch.distributed.fsdp.fully_shard、max_active_stages=2。未认证PTA增强fully_shard包装器和其他上限的性能。

**上游对应测试：** [TestSchedulePlan.test_max_active_stages_is_used_for_lowering](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1650)；[TestSchedulePlan.test_dual_pipe_overlap_keeps_atomic_stages_resident](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1703)。

**验收目标：** 多stage/rank设不同上限，检查计划和实际同时unshard数量；DualPipe原子动作不得因上限拆错，输出和grad不变。

**本次执行：** lowering方法通过；四卡PP+FSDP在max_active_stages=2下通过。未完成各上限值的性能/峰值显存曲线。 [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-029.log)

### PP-09 FSDP unshard前瞻unshard_lookahead

**实现变化：** 控制跨计算动作的unshard预取前瞻，支持full与按rank策略，校验预lowered计划和非法策略。

**目标收益：** 减少同时展开参数与过早预取，平衡FSDP通信和计算。

**NPU适配与验证范围：** 按上游布局执行4卡DP2×PP2、每PP rank两个stage，保留full与逐rank前瞻对照。额外小模型用eager参考验证累积梯度/参数更新，仍不外推至所有dtype、TP或图组合。

**上游对应测试：** [TestSchedulePlan.test_unshard_lookahead_policies](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1685)；[TestScheduleLowering.test_unshard_lookahead_one_lowers_steady_state](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2701)；[ScheduleTest.test_unshard_lookahead_fsdp_parity](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L1587)。

**验收目标：** full对照(1,1)：unshard位置应变化，末rank输出/loss和每stage本地分片grad一致且非零；再补eager参考与内存测量。

**本次执行：** 四卡原生PP+FSDP用例通过，比较full与(1,1)前瞻的输出、loss、本地分片grad；另有补充eager参考验证。 [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-058.log)

### PP-10 FSDP梯度归约等待延后defer_reduce_grad_wait

**实现变化：** 将梯度归约发起与等待分离，lowering引入WAIT_REDUCE_GRAD，避免归约同步过早阻塞计算。

**目标收益：** 增加归约与PP计算的重叠机会，改变的是调度和完成依赖。

**NPU适配与验证范围：** 原lowering不变式单测通过；新增四卡定向场景开启defer_reduce_grad_wait=True并组合(1,1)lookahead，末步finalize后比较全参数梯度与SGD更新。该组合通过不是单因素性能消融。

**上游对应测试：** [TestSchedulePlan.test_wait_reduce_grad_round_trip](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1877)；[TestSchedulePlan.test_defer_reduce_grad_wait_lowering](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2312)；[TestSchedulePlan.test_defer_reduce_grad_wait_schedule_invariants](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2430)。

**验收目标：** 开关对照多step输出、grad与更新参数；检查归约未完成不能optimizer.step，异常/提前退出的handle保活和最终wait。

**本次执行：** 计划单测通过；补充四卡defer_reduce_grad_wait=True、lookahead=(1,1)与外层累积组合测试通过，未测通信重叠性能收益。 [日志](PyTorch_2.15_PP实测证据/execution/extra_fsdp_defer.log)

### PP-11 跨schedule.step的外层梯度累积

**实现变化：** step新增finalize_gradients参数；多个schedule运行可在最后一次才完成梯度收尾，组合FSDP梯度累积。

**目标收益：** 让调用方控制梯度收尾和optimizer边界，并为图捕获式累积提供编排基础。

**NPU适配与验证范围：** 上游PP测试目录没有直接传该参数的既有回归，本轮额外编写并执行定向脚本补齐。采用FP32、两批数据、显式全局loss归一化与scale_grads=False，非末步不清grad/不更新；不声称新增脚本已合入PTA正式测试集。

**上游对应测试：** PP测试目录未检出直接参数覆盖；本轮已补充并执行第5.1节的外层累积定向用例。

**验收目标：** 新增4卡interleaved+FSDP用例：两个batch分两次step，False/True，与合并batch参考逐参数grad和一次optimizer更新对比；增加异常中断与NPU图回放变体。

**本次执行：** 本轮新增四卡DP2×PP2定向用例通过：两次step的finalize_gradients=False/True，逐参数梯度及一次SGD更新与eager参考一致。 [日志](PyTorch_2.15_PP实测证据/execution/extra_fsdp.log)、[补充脚本](PyTorch_2.15_PP实测证据/extra_fsdp.py)

### PP-12 调度动作图trace标注enable_annotations

**实现变化：** 调度动作内部增加mark_kernels标签；CUDA graph捕获侧通过enable_annotations=True启用图trace标注，不是schedule新增参数。

**目标收益：** 便于把图中的kernel/通信与stage/microbatch/action对应，辅助分析内存和重叠。

**NPU适配与验证范围：** 调度action内部使用torch.cuda.graph_annotations.mark_kernels；enable_annotations是CUDA graph捕获侧选项，不是schedule构造参数。实测NPU普通图可以回放，但torch.npu.graph(..., enable_annotations=True)返回不支持该关键字。普通图回放通过不能替代PP图trace标注通过。

**上游对应测试：** PP测试目录未检出直接参数覆盖；本轮已执行第5.1节的NPU图能力探测，完整PP图标注仍待适配验证。

**验收目标：** 新增annotations开关对照：数值不变，trace中stage/microbatch/action可关联；捕获和多次回放数据一致，收集NPU profiler证据。

**本次执行：** 补充NPU图回放数值通过；NPU graph不接受enable_annotations，CUDA图标注能力未证明在NPU成立。 [能力探测结果](PyTorch_2.15_PP实测证据/extra_annotations.json)

## 4. 实测阻塞、测试适配与结果解释

### 4.1 per-edge P2P：五条四卡用例实际复现标准split缺口

NPU-PP-060～064分别覆盖混合父backend、CPU stage初始化、非world子组、普通per-edge梯度及V型调度。五条独立进程的错误均指向正式PP `_p2p.py:270`：

```text
RuntimeError: Pipeline P2P edge groups require backend 'hccl' to support split_group
```

设备和后端门控已适配，运行的是实际HCCL，不是因原nccl/xccl装饰器被跳过。保留该错误，没有将supports_splitting改为True，也没有替换为绕过建组的测试。这是五条ERROR的产品能力原因；默认关闭per-edge的普通四卡PP用例已通过。

### 4.2 原生PP+FSDP通过的范围

上游lookahead用例及本轮补充脚本均使用原生 `torch.distributed.fsdp.fully_shard`。通过的组合为四卡DP2×PP2、FP32、每PP rank两个stage；对照full/(1,1)前瞻，并补充两步外层累积、延后归约、梯度和SGD更新参考。没有认证PTA增强fully_shard入口、CPU offload、所有dtype或完整训练模型的NPU图捕获。

### 4.3 本次测试适配内容

- 多进程测试：将原backend白名单装饰器替换为真实NPU可用且HCCL已注册的检查；保留4卡、rank/stage/mesh和原断言。
- GradientEdge：使用原device-type机制注册出的PrivateUse1/NPU实例；CPU结果单独统计。
- context/输出释放单测：CPU tensor和Linear权重迁移NPU，单rankGloo改为HCCL；涉及嵌套模块的权重也迁移。
- 使用新进程隔离每条多卡方法，避免前一方法失败导致整类后续方法被poison_pill跳过。某方法自身参数化变体失败后产生的3个SKIP如实保留。
- NCCL-lazy专属用例保留其设备语义，记录不适用，不改成“伪HCCL通过”。

调试轮纠正过执行器动态模块名、CANN连接超时下限和嵌套模块device遗漏；这些不计入产品失败。最终JSON用NPU-PP-077重跑PASS覆盖该适配错误，原始执行日志与修正说明仍保留。

### 4.4 正式轮统计及边界

| 统计口径 | 结果 |
| --- | --- |
| 新增/替换方法定位 | 82条，76 PASS、5 ERROR、1 NCCL专属不适用 |
| PASS的方法分布 | 54 CPU/Mock、22 NPU；单卡NPU单测不等于四卡HCCL |
| 展开后的unittest实例 | 130个：122 PASS、5 ERROR、3 SKIP |
| 发送预算既有方法增强 | 另执行12个四卡实例，全部PASS，不混入82条新增定位 |
| 外层累积定向补充 | 4rank均PASS：finalize False/True、eager梯度和一次SGD更新 |
| 延后归约组合补充 | 4rank均PASS：defer_reduce_grad_wait=True+(1,1)lookahead+外层累积 |
| NPU普通图 | 捕获/回放数值PASS；不是PP端到端图性能测试 |
| CUDA图trace标注的NPU等效支持 | NPU graph不接受enable_annotations；仍需适配，不标PASS |
| 内存与吞吐收益 | 本轮没有性能测量，不填写节省比例或加速比 |

## 5. 2.15 新增测试逐项 NPU 适配及执行清单

AST按“文件+类+test方法名”差分得到 **88 条新定位**；其中 **6 条仅为同文件同方法名的类归属迁移**，剔除后保留 **82 条新增/替换定位**。数量是原始方法数，不包含parametrize生成的全部实例数，也不等于全新场景数。per-direction→per-edge等语义改造计入替换定位。

另列既有方法增强和需补的直接回归。每条关联第3节的特性判据；下表已回填正式轮的实际结果。“原PTA同名覆盖”仍指适配前的仓库；本轮隔离副本的运行结果在末列单独记录。

| ID / 特性 | 上游新增/替换用例（正式版源码） | NPU适配与执行判断 | 原PTA同名覆盖 | 本次执行 |
| --- | --- | --- | --- | --- |
| NPU-PP-001<br>PP-05 | [StageBackwardTests.test_stage_backward_from_gradient_edge](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_backward.py#L333) | 已启用PrivateUse1/NPU设备变体，保留GradientEdge/梯度断言。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-001.log) |
| NPU-PP-002<br>PP-05 | [StageBackwardTests.test_stage_backward_mixed_edge_and_tensor_outputs](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_backward.py#L362) | 已启用PrivateUse1/NPU设备变体，保留GradientEdge/梯度断言。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-002.log) |
| NPU-PP-003<br>PP-05 | [StageBackwardTests.test_stage_backward_edge_keeps_python_autograd_function_alive](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_backward.py#L403) | 已启用PrivateUse1/NPU设备变体，保留GradientEdge/梯度断言。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-003.log) |
| NPU-PP-004<br>PP-05 | [StageBackwardTests.test_stage_backward_input_from_gradient_edge](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_backward.py#L430) | 已启用PrivateUse1/NPU设备变体，保留GradientEdge/梯度断言。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-004.log) |
| NPU-PP-005<br>PP-05 | [StageBackwardTests.test_stage_backward_input_edge_requires_output_grads](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_backward.py#L457) | 已启用PrivateUse1/NPU设备变体，保留GradientEdge/梯度断言。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-005.log) |
| NPU-PP-006<br>PP-01 | [P2PInitializationTest.test_schedule_builds_and_preconnects_one_directed_group_map](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L100) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-006.log) |
| NPU-PP-007<br>PP-01 | [P2PInitializationTest.test_setup_requires_consistent_local_stage_metadata](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L146) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-007.log) |
| NPU-PP-008<br>PP-01 | [P2PInitializationTest.test_p2p_initialization_state_is_independent_from_metadata](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L182) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-008.log) |
| NPU-PP-009<br>PP-01 | [P2PInitializationTest.test_loop_assignment_uses_four_disjoint_split_rounds](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L202) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-009.log) |
| NPU-PP-010<br>PP-01 | [P2PInitializationTest.test_repeated_two_rank_assignment_uses_one_physical_pair](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L224) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-010.log) |
| NPU-PP-011<br>PP-01 | [P2PInitializationTest.test_shared_preconnect_exercises_each_physical_pair_once](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L235) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-011.log) |
| NPU-PP-012<br>PP-01 | [P2PInitializationTest.test_v_assignment_excludes_same_rank_turn_and_wraparound](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L269) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-012.log) |
| NPU-PP-013<br>PP-01 | [P2PInitializationTest.test_assignment_requires_contiguous_valid_stage_mapping](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L295) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-013.log) |
| NPU-PP-014<br>PP-01 | [P2PInitializationTest.test_edge_groups_inherit_timeout_and_filter_only_mixed_backends](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L301) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-014.log) |
| NPU-PP-015<br>PP-01 | [P2PInitializationTest.test_edge_groups_validate_split_support_before_reading_options](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L363) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-015.log) |
| NPU-PP-016<br>PP-01 | [P2PInitializationTest.test_edge_group_cache_distinguishes_stage_device](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L395) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-016.log) |
| NPU-PP-017<br>PP-01 | [P2PInitializationTest.test_fake_edge_groups_do_not_retain_their_parent](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L437) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-017.log) |
| NPU-PP-018<br>PP-01 | [P2PInitializationTest.test_edge_groups_delegate_split_policy_to_torchcomms](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L452) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-018.log) |
| NPU-PP-019<br>PP-04 | [ScheduleTest.test_stage_recv_buffer_allocation_and_consumption](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L604) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-019.log) |
| NPU-PP-020<br>PP-04 | [ScheduleTest.test_recv_info_rejects_invalid_state_transitions](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L626) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-020.log) |
| NPU-PP-021<br>PP-04 | [ScheduleTest.test_stage_recv_construction_is_transactional](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L652) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-021.log) |
| NPU-PP-022<br>PP-04 | [ScheduleTest.test_same_rank_recv_assignment_is_transactional](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L706) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-022.log) |
| NPU-PP-023<br>PP-04 | [ScheduleTest.test_timestep_recv_validation_releases_prior_batches](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L739) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-023.log) |
| NPU-PP-024<br>PP-03 | [ScheduleTest.test_pipeline_activation_liveness_reuses_completed_slots](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L763) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-024.log) |
| NPU-PP-025<br>PP-03 | [ScheduleTest.test_pipeline_activation_liveness_granularity](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L820) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-025.log) |
| NPU-PP-026<br>PP-03 | [ScheduleTest.test_pipeline_activation_liveness_overlap_is_order_independent](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L911) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-026.log) |
| NPU-PP-027<br>PP-03 | [ScheduleTest.test_pipeline_activation_liveness_with_dual_pipe_v](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L954) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-027.log) |
| NPU-PP-028<br>PP-03 | [ScheduleTest.test_pipeline_activation_liveness_validation](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1095) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，13实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-028.log) |
| NPU-PP-029<br>PP-08 | [TestSchedulePlan.test_max_active_stages_is_used_for_lowering](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1650) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-029.log) |
| NPU-PP-030<br>PP-09 | [TestSchedulePlan.test_unshard_lookahead_policies](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1685) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-030.log) |
| NPU-PP-031<br>PP-08 | [TestSchedulePlan.test_dual_pipe_overlap_keeps_atomic_stages_resident](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1703) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-031.log) |
| NPU-PP-032<br>PP-09 | [TestSchedulePlan.test_unshard_lookahead_rejects_invalid_values](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1744) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，9实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-032.log) |
| NPU-PP-033<br>PP-09 | [TestSchedulePlan.test_unshard_lookahead_preserves_non_prefetch_work](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1758) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，5实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-033.log) |
| NPU-PP-034<br>PP-09 | [TestSchedulePlan.test_unshard_lookahead_rejects_prelowered_schedule](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1862) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-034.log) |
| NPU-PP-035<br>PP-09 | [TestSchedulePlan.test_full_tuple_accepts_prelowered_schedule](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1870) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-035.log) |
| NPU-PP-036<br>PP-10 | [TestSchedulePlan.test_wait_reduce_grad_round_trip](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1877) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-036.log) |
| NPU-PP-037<br>PP-06 | [TestSchedulePlan.test_wait_send_round_trip](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1882) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-037.log) |
| NPU-PP-038<br>PP-06 | [TestSchedulePlan.test_pending_send_tracker_owns_and_retires_send](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1890) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-038.log) |
| NPU-PP-039<br>PP-06 | [TestSchedulePlan.test_wait_send_lowering](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1915) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-039.log) |
| NPU-PP-040<br>PP-06 | [TestSchedulePlan.test_validate_send_waits](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1965) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，4实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-040.log) |
| NPU-PP-041<br>PP-06 | [TestSchedulePlan.test_wait_send_simulation](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L1969) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-041.log) |
| NPU-PP-042<br>PP-06 | [TestSchedulePlan.test_wait_send_runtime_errors](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2028) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，5实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-042.log) |
| NPU-PP-043<br>PP-06 | [TestSchedulePlan.test_explicit_wait_owns_send_across_custom_overlap](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2053) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-043.log) |
| NPU-PP-044<br>PP-06 | [TestSchedulePlan.test_pending_send_drained_after_action_error](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2092) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-044.log) |
| NPU-PP-045<br>PP-07 | [TestSchedulePlan.test_send_budget_caps_forward_and_backward_sends](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2150) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-045.log) |
| NPU-PP-046<br>PP-07 | [TestSchedulePlan.test_send_budget_preserves_non_wait_actions](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2169) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-046.log) |
| NPU-PP-047<br>PP-07 | [TestSchedulePlan.test_send_budget_uses_reachability_for_independent_receive](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2189) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-047.log) |
| NPU-PP-048<br>PP-07 | [TestSchedulePlan.test_send_budget_rejects_cyclic_wait_move](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2215) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-048.log) |
| NPU-PP-049<br>PP-07 | [TestSchedulePlan.test_send_budget_rejects_unsatisfied_limit](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2236) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-049.log) |
| NPU-PP-050<br>PP-07 | [TestSchedulePlan.test_zero_send_budget_accepts_schedule_without_sends](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2247) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-050.log) |
| NPU-PP-051<br>PP-07 | [TestSchedulePlan.test_max_outstanding_sends_validation](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2259) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，3实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-051.log) |
| NPU-PP-052<br>PP-07 | [TestSchedulePlan.test_max_outstanding_sends_applies_to_runtime_schedule](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2273) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，5实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-052.log) |
| NPU-PP-053<br>PP-10 | [TestSchedulePlan.test_defer_reduce_grad_wait_lowering](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2312) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-053.log) |
| NPU-PP-054<br>PP-10 | [TestSchedulePlan.test_defer_reduce_grad_wait_schedule_invariants](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2430) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-054.log) |
| NPU-PP-055<br>PP-09 | [TestScheduleLowering.test_unshard_lookahead_one_lowers_steady_state](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2701) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-055.log) |
| NPU-PP-056<br>PP-09 | [TestScheduleLowering.test_overlap_unshards_all_stages_in_atomic_action](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule.py#L2725) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-056.log) |
| NPU-PP-057<br>PP-02 | [ScheduleTest.test_interleaved_schedule_forward_context](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L456) | 已适配NPU/HCCL后端门控，实际四卡执行，保留原断言。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-057.log) |
| NPU-PP-058<br>PP-09 | [ScheduleTest.test_unshard_lookahead_fsdp_parity](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L1587) | 已适配NPU/HCCL后端门控，实际四卡执行，保留原断言。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-058.log) |
| NPU-PP-059<br>PP-06 | [CustomSchedulesTest.test_pipeline_schedule_runtime_eval_explicit_send_waits](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L1834) | 已适配NPU/HCCL后端门控，实际四卡执行，保留原断言。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-059.log) |
| NPU-PP-060<br>PP-01 | [PerEdgeScheduleTest.test_mixed_parent_filters_to_stage_backend](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L2014) | 已适配四卡NPU/HCCL；真实执行在标准split_group能力检查处报错。 | 未发现该类.方法 | ERROR（1实例，HCCL缺split） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-060.log) |
| NPU-PP-061<br>PP-01 | [PerEdgeScheduleTest.test_mixed_parent_cpu_stage_initializes_retained_backends](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L2037) | 已适配四卡NPU/HCCL；真实执行在标准split_group能力检查处报错。 | 未发现该类.方法 | ERROR（1实例，HCCL缺split） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-061.log) |
| NPU-PP-062<br>PP-01 | [PerEdgeScheduleTest.test_non_world_pipeline_subgroups](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L2060) | 已适配四卡NPU/HCCL；真实执行在标准split_group能力检查处报错。 | 未发现该类.方法 | ERROR（1实例，HCCL缺split） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-062.log) |
| NPU-PP-063<br>PP-01 | [PerEdgeScheduleTest.test_grad_with_per_edge](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L2078) | 已适配四卡NPU/HCCL；真实执行在标准split_group能力检查处报错。 | 未发现该类.方法 | ERROR（4实例，HCCL缺split） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-063.log)；含3个实际SKIP |
| NPU-PP-064<br>PP-01 | [PerEdgeScheduleTest.test_grad_with_v_schedule](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L2144) | 已适配四卡NPU/HCCL；真实执行在标准split_group能力检查处报错。 | 未发现该类.方法 | ERROR（1实例，HCCL缺split） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-064.log) |
| NPU-PP-065<br>PP-01 | [NCCLLazyP2PInitializationTest.test_dual_pipe_v_preconnects_physical_peers](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_schedule_multiproc.py#L2244) | NCCL-lazy专属语义，未伪装成HCCL等价用例。 | 未发现该类.方法 | 不适用，未运行，非SKIP [记录](PyTorch_2.15_PP实测证据/results_final.json) |
| NPU-PP-066<br>PP-01 | [PipelineStageBackendWarningTest.test_eager_nccl_warning](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L85) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，4实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-066.log) |
| NPU-PP-067<br>PP-01 | [PipelineStageMetadataInferenceTest.test_metadata_p2p_uses_directed_edge_groups](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L102) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-067.log) |
| NPU-PP-068<br>PP-04 | [PipelineStageMetadataInferenceTest.test_recv_metadata_reinit_rejects_owned_buffers](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L130) | CPU/Mock原逻辑与断言已执行，不据此认证NPU通信。 | 未发现该类.方法 | PASS（CPU/Mock，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-068.log) |
| NPU-PP-069<br>PP-02 | [PipelineStageForwardContextTest.test_forward_context](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L221) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，6实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-069.log) |
| NPU-PP-070<br>PP-02 | [PipelineStageForwardContextTest.test_forward_context_lifecycle_and_exceptions](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L298) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-070.log) |
| NPU-PP-071<br>PP-02 | [PipelineStageForwardContextTest.test_forward_context_wraps_compiled_module](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L338) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-071.log) |
| NPU-PP-072<br>PP-05 | [OutputSlotReleaseTest.test_output_released_when_send_retires](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L442) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-072.log) |
| NPU-PP-073<br>PP-05 | [OutputSlotReleaseTest.test_output_released_after_batched_destination_sends](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L458) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-073.log) |
| NPU-PP-074<br>PP-05 | [OutputSlotReleaseTest.test_last_stage_output_never_released](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L471) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-074.log) |
| NPU-PP-075<br>PP-05 | [OutputSlotReleaseTest.test_forward_only_keeps_no_backward_root](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L484) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-075.log) |
| NPU-PP-076<br>PP-05 | [OutputSlotReleaseTest.test_dw_builder_keeps_output](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L495) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-076.log) |
| NPU-PP-077<br>PP-05 | [OutputSlotReleaseTest.test_tensor_subclass_output_kept](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L504) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-077.log) |
| NPU-PP-078<br>PP-05 | [OutputSlotReleaseTest.test_retire_after_backward_consumed_the_entry](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L525) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-078.log) |
| NPU-PP-079<br>PP-05 | [OutputSlotReleaseTest.test_split_backward_drops_edge_roots](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L532) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-079.log) |
| NPU-PP-080<br>PP-05 | [OutputSlotReleaseTest.test_send_after_release_is_rejected](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L557) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-080.log) |
| NPU-PP-081<br>PP-05 | [OutputSlotReleaseTest.test_duplicate_pending_send_is_rejected](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L565) | 已迁移NPU tensor/权重和单rankHCCL；描述符单测不等于跨卡通信。 | 未发现该类.方法 | PASS（NPU，1实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-081.log) |
| NPU-PP-082<br>PP-05 | [StageTest.test_schedule_releases_output_before_backward](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/test/distributed/pipelining/test_stage.py#L868) | 已适配NPU/HCCL后端门控，实际四卡执行，保留原断言。 | 未发现该类.方法 | PASS（NPU，2实例） [日志](PyTorch_2.15_PP实测证据/logs_final/NPU-PP-082.log) |

### 5.1 既有方法增强与本轮补充验证

| 用例 | 执行内容 | 实际结果与证据 |
| --- | --- | --- |
| ScheduleTest.test_grad_with_manual_interleaved（既有方法增强） | 四卡、每rank两stage；Interleaved1F1B/LoopedBFS/InterleavedZeroBubble × None/4发送预算 × 自动/预切微批；两轮输出/loss/梯度及适用路径的send所有权 | 12/12 PASS；[日志](PyTorch_2.15_PP实测证据/execution/budget.log) |
| PP-11 本轮新增定向脚本 | 四卡DP2×PP2；两批数据分别finalize False/True，显式全局loss归一化，比较eager全参数梯度与一次SGD更新 | 4rank均PASS；[日志](PyTorch_2.15_PP实测证据/execution/extra_fsdp.log)、[脚本](PyTorch_2.15_PP实测证据/extra_fsdp.py) |
| PP-10+PP-11 本轮新增组合验证 | 同上，另开启defer_reduce_grad_wait=True和lookahead=(1,1)；验证数值与更新 | 4rank均PASS；[日志](PyTorch_2.15_PP实测证据/execution/extra_fsdp_defer.log) |
| PP-12 图能力探测 | NPU捕获/回放中执行带mark_kernels作用域的算子，替换输入后核对回放；检查graph标注参数 | 普通NPU图回放PASS；enable_annotations参数不支持；[结果](PyTorch_2.15_PP实测证据/extra_annotations.json)、[脚本](PyTorch_2.15_PP实测证据/extra_annotations.py) |

补充脚本是本轮实际编写并执行的定向验证，不是原PTA仓库已有用例，也未改动产品实现。普通NPU图回放不证明CUDA graph annotation机制已经迁移，更不证明完整PP+FSDP图捕获通过。

### 5.2 实际命令与复现位置

所有输入、适配和日志保留在容器 `/tmp/codex_pp215_titan_01a1344b`；以下是本轮实际使用的主要命令形态。先确认对应设备空闲再重跑，原始结果与内容哈希以本地证据副本为准。

```bash
# 新增/替换方法：逻辑/单卡批次 + 每条多卡方法独立进程
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120   conda run --no-capture-output -n titan_2.15 python /tmp/codex_pp215_titan_01a1344b/launcher.py

# 外层累积补充；延后归约组合另设置PP_DEFER_REDUCE_WAIT=1
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120   conda run --no-capture-output -n titan_2.15 python -m torch.distributed.run   --standalone --nproc_per_node=4 /tmp/codex_pp215_titan_01a1344b/extra_fsdp.py
```

取回文件包括最终JSON、每条方法的日志、执行脚本、测试适配diff和160个证据文件的SHA256清单。[最终JSON](PyTorch_2.15_PP实测证据/results_final.json)、[校验清单](PyTorch_2.15_PP实测证据/manifest.json)。原unittest报错会在测试日志中显示FAILED(errors=1)，调度器进程本身可正常写完结果而退出0，故本文以逐例JSON与日志判定，不拿外层进程退出0当作全部通过。

## 6. 源码依据

- [per-edge后端split检查](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/distributed/pipelining/_p2p.py#L265)。
- [PipelineStageInfo](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/distributed/pipelining/stage.py#L74)。
- [forward context注册](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/distributed/pipelining/stage.py#L267)。
- [激活存活分析结果类型](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/distributed/pipelining/schedules.py#L4878)。
- [激活存活分析函数](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/distributed/pipelining/schedules.py#L5027)。
- PTA固定提交：`67d3637846cebf2d19e5701d3bb1b641f7b7de78`；[HCCL头文件](/D:/Dataall/dev/open-source/pta/v2.12.0/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)、[FSDP增强补丁](/D:/Dataall/dev/open-source/pta/v2.12.0/torch_npu/distributed/fsdp/_add_fsdp_patch.py:202)。这些本地链接以当前工作树为视图，固定对象内容以本报告记录的提交为准。
