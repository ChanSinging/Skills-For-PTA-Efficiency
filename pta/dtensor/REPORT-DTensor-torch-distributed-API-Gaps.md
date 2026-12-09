# torch.distributed DTensor API 缺口审计报告

> 审计日期：2026-12-01。范围：torch_npu（PTA）仓库 `d:/Dataall/dev/open-source/fork/pytorch_cxy`，PyTorch 2.13–2.16 支持线。
> 上游基线：PyTorch `release/2.16` 源码 + 文档，并用 2.13/2.14/2.15 `__init__` 快照与本地安装的 torch 2.12.0+cpu 交叉校验版本引入。
> NPU 文档基线：`docs/zh/api/native_api/pytorch_2-14-0/`（最新官方支持清单；2.13 文档同源）。
> 方法：7 个模块并行盘点（14 个 agent，182 条断言），每条断言由独立对抗校验 agent 复核；158 confirmed / 17 refuted / 5 uncertain / 2 无校验。

## 一、结论摘要

- 可执行缺口 **118 条**（P1 36 / P2 82）：torch_npu 需适配 **7**、部分支持需补齐 **39**、需验证/补测试 **63**、仅补文档 **4**、上游缺失 **5**。
- **未发现经对抗校验确认的 P0 阻断项**：被怀疑的两个 P0（FSDP2 通信底座切换、fully_shard(list[Module])）均被证伪。
- 最高优先级集中在：FSDP2 的 `dp_mesh_dims`/MixedPrecisionPolicy(grad_dtype)/`set_requires_gradient_sync`；DCP 的 DTensor 分片 state_dict 保存/加载（NPU 文档 0 处 DTensor、无 DTensor state_dict 用例）；TP 的 fused-attention 分片限制与 loss_parallel 多维 mesh；DTensor `rand/randn` 确定性 RNG；torch_npu pipelining FX 在多维 mesh 上的 `get_group()` 崩溃。
- **上游本身缺失** 5 项（torch_npu 无法单独补齐）：traced pipeline 前端显式拒绝 DTensor；`ZeroRedundancyOptimizer`/`PostLocalSGDOptimizer`/`_apply_optimizer_in_backward` 不支持 DTensor 参数；`load_sharded_optimizer_state_dict` 不对 DTensor optimizer state 做 TP 切片。

判据说明：`npu_adapt`=上游已有 DTensor 支持/实现、torch_npu 需新增适配；`npu_partial`=已有支持但有文档化限制；`npu_verify`=上游纯 Python 实现大概率可用但 NPU 未验证/未收录；`doc_gap`=功能已验证、仅文档缺失；`upstream_gap`=上游未支持 DTensor。

## 二、P1 优先补齐清单（36 项）

| 模块 | 接口 | NPU 现状 | 缺口类型 | 上游 DTensor 支持（版本） | 校验 | 要点 |
|---|---|---|---|---|---|---|
| device-mesh | `DeviceMesh.get_group() 的 torch_npu pipelining 调用分支` | partial | torch_npu 需适配 | supported（<=2.13） | confirmed | DTensor 参数位于多维 mesh 时 get_group() 抛 RuntimeError，torch_npu pipelining FX 路径不会进入 get_group(0) 回退，pipelining+TP(多维 mesh) 直接异常退出 |
| tensor-parallel | `ColwiseParallel` | partial | 部分支持需补齐 | alpha（<=2.13） | confirmed | NPU 文档标注 input 仅支持 bf16/fp16/fp32；上游仅支持 nn.Linear / nn.Embedding（其他模块直接抛 NotImplementedError）；输出布局重分布依赖 DTensor.redistribute。 |
| fsdp2 | `FSDPModule.set_requires_gradient_sync` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | 梯度累积/不通信分支是主训练链路能力，仅 950 文档验证且无 NPU 测试；unsynchronized grad 累积 dtype、与 CPU offload 的组合未验证。 |
| fsdp2 | `MixedPrecisionPolicy（param_dtype/reduce_dtype/output_dtype/cast_forward_inputs/param_dtype_override_fn）` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | 文档产品矩阵仅 950；910b/A3 仅有 param_dtype=bf16 的间接测试。reduce_dtype 的 grad_dtype 语义（2.15 变更）、fp16 溢出保护的 pre/post scaling、output_dtype/cast_forward_inputs 与 param_dtype_… |
| fsdp2 | `OffloadPolicy / CPUOffloadPolicy(pin_memory=...)` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | 默认 OffloadPolicy（不 offload）随 fully_shard 隐式支持；CPUOffloadPolicy 的 parameter/grad/optim state 全 offload 与 pin_memory 分支文档仅 950，910b/A3 未纳入产品矩阵；pinned host 内存与异步 … |
| tensor-parallel | `PrepareModuleInput` | partial | 部分支持需补齐 | alpha（<=2.13） | confirmed | NPU 2.14 文档仅 Ascend 950DT 标注支持，Atlas A2/A3 未标注；上游支持位置参数逐项 None 占位及 input_kwarg_layouts/desired_input_kwarg_layouts 关键字输入。 |
| fsdp2 | `fully_shard(module) 核心入口（DTensor Shard(0) 参数化）` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | NPU 文档把 fully_shard 输入 dtype 限制为 bf16/fp16/fp32，而底层 DTensor 支持更宽 dtype 集合；非浮点/fp64 参数走 Shard(0) 训练链路未验证。 |
| c10d-backbone | `torch.distributed.all_reduce` | partial | 部分支持需补齐 | missing（<=2.13） | confirmed | 文档 dtype 限 bf16/fp16/fp32/int32/int64/bool（无 fp64/complex）；ReduceOp 组合需按 dtype 确认 |
| checkpoint | `torch.distributed.checkpoint.async_save / state_dict_saver.AsyncCheckpointerType / AsyncSaveResponse` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | hccl-only PG（pg._device_types=[npu]）下 async_save 直接抛错，必须用 cpu:gloo,npu:hccl 混合 PG；PROCESS 模式在 910b/A3 未收录 |
| c10d-backbone | `torch.distributed.init_process_group (backend='hccl')` | partial | 部分支持需补齐 | missing（<=2.13） | confirmed | 文档限制：pg_options 传 ProcessGroupHCCL.Options 时只能经 hccl_config 配置缓冲区/group_name；另 torch_npu 重写 _new_process_group_helper |
| c10d-backbone | `torch.distributed.new_group` | partial | 部分支持需补齐 | missing（<=2.13） | confirmed | pg_options 仅支持 ProcessGroupHCCL.Options/hccl_config；DeviceMesh 在 HCCL 不支持 splitting 时走 new_group 回退 |
| dtensor-core | `torch.distributed.tensor.DTensor` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | NPU 文档 dtype 白名单：input 仅 bf16/fp16/fp32/fp64/uint8/int8/int16/int32/int64/bool/complex64/complex128 |
| dtensor-core | `torch.distributed.tensor.DTensor.from_local` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | local_tensor dtype 白名单（文档 :68） |
| dtensor-core | `torch.distributed.tensor.DTensor.redistribute` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | input dtype 仅 bf16/fp16/fp32/fp64/uint8/int8/int32/int64/bool（文档 :114） |
| dtensor-core | `torch.distributed.tensor.distribute_module` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | input 仅 bf16/fp16/fp32（文档 :352） |
| dtensor-core | `torch.distributed.tensor.distribute_tensor` | partial | 部分支持需补齐 | supported（<=2.13） | confirmed | tensor dtype 仅 bf16/fp16/fp32/fp64/uint8/int8/int32/int64/bool（文档 :330） |
| pipelining-optim | `torch_npu.distributed.pipelining.pipeline(mode='fx', atomic_units=...)（NPU 自研 FX 切分前端）` | partial | 部分支持需补齐 | missing（unknown） | confirmed | FX warmup 元数据丢失 DTensor placements/局部 shape；TP 组按 mesh 第 0 维推断，多维 mesh（dp/tp 顺序不同）可能取错组；PP+TP 时某些 PP 组可能不执行 warmup。 |
| tensor-parallel | `torch_npu.npu_fusion_attention / npu_fusion_attention_grad / npu_fusion_attention_v3 / npu_fusion_attention_grad_v3（DTensor 分片策略）` | partial | 部分支持需补齐 | missing（unknown） | confirmed | 仅 SDPA 形态可做 TP/DP 分片：pse/padding_mask/prefix/actual_seq_qlen/actual_seq_kvlen/sink 必须为 None 且 keep_prob==1.0；否则只返回 Replicate 策略，TP 头维分片不可用。测试仅 Ascend910B。 |
| tensor-parallel | `ColwiseParallel / RowwiseParallel × torch.distributed.fsdp（DP+TP 2D 组合）` | partial | 需验证/补测试 | alpha（<=2.13） | confirmed | FSDP2 仅有 state_dict/HSDP+TP 用例；FSDP1+TP 仅有前向 compile 对齐用例，均无反向/优化器 parity；TP+FSDP 训练态正确性未验证。 |
| pipelining-optim | `PipelineScheduleMulti / PipelineScheduleRuntime 的 FSDP2 集成（UNSHARD/RESHARD、unshard_lookahead、defer_reduce_grad）` | unverified | 需验证/补测试 | supported（<=2.13（基础）/2.16（lookahead）） | confirmed | FSDP2 参数即 DTensor；PP+FSDP2 的 all-gather/reshard、unshard_lookahead 策略在 NPU 未验证（torch_npu 有 fully_shard patch，但无 PP 集成用例）。 |
| pipelining-optim | `ScheduleGPipe / Schedule1F1B / ScheduleInterleaved1F1B / ScheduleLoopedBFS / ScheduleInterleavedZeroBubble / PipelineScheduleSingle.step / PipelineScheduleMulti.step` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | schedule 通过 microbatch 工具间接支持 DTensor；NPU 多进程 schedule 用例未使用 DTensor 输入/输出，DTensor 分片、target 分片与 _merge_outputs 的 placement 校验未验证。 |
| tensor-parallel | `SequenceParallel` | partial | 需验证/补测试 | alpha（<=2.13） | confirmed | NPU 文档称三产品支持且无限制；仓库单测仅 @SupportedDevices(['Ascend910B'])，Dropout 用例被删除，Transformer e2e 强制 dropout_p=0，DTensor RNG 在 TP 风格下未验证。 |
| fsdp2 | `fully_shard(dp_mesh_dims=DataParallelMeshDims)` | unverified | 需验证/补测试 | supported（<=2.13） | confirmed | SPMD 全 mesh 下按命名维提取 DP 子 mesh（FSDPMeshInfo/DDPMeshInfo/HSDPMeshInfo）分支在 NPU 完全未验证；与 spmd_types/DTensor.from_local/redistribute 的联动（_fsdp_param.py:565、1407-1450… |
| tensor-parallel | `loss_parallel` | partial | 需验证/补测试 | alpha（<=2.13） | confirmed | NPU 文档：input 仅 bf16/fp16/fp32/int64，950 大 logits 与 A2/A3 存在精度差异；上游：仅交叉熵、label_smoothing 不支持、class-probability target 不支持、多维 mesh 下 reduction='mean' 不支持。 |
| pipelining-optim | `microbatch.TensorChunkSpec / split_args_kwargs_into_chunks / merge_chunks` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | 上游已显式实现 DTensor 切分/合并（避免 all-gather 到 Replicate）；NPU 无 DTensor 用例，不均匀 shard/多 placement 场景未验证。 |
| checkpoint | `torch.distributed.checkpoint.DefaultLoadPlanner` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | meta DTensor 初始化分支（planner_helpers.py:503-509）未见 NPU 验证 |
| checkpoint | `torch.distributed.checkpoint.DefaultSavePlanner` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | 子网格（HSDP/2D mesh）DTensor 的 submesh 判定在 NPU 上无验证 |
| checkpoint | `torch.distributed.checkpoint.load / load_state_dict（DTensor 分片加载）` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | 无 DTensor 重分片（reshard）加载验证 |
| checkpoint | `torch.distributed.checkpoint.save / save_state_dict（DTensor 分片 state_dict 保存）` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | NPU DCP 文档 0 处提及 DTensor（grep count 0），DTensor 分片保存路径未收录、无 NPU 用例 |
| checkpoint | `torch.distributed.checkpoint.state_dict.get_model_state_dict / get_optimizer_state_dict / get_state_dict` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | 950 产品未收录这三支 API（文档仅 910b/A3）；DTensor 返回值在 NPU 无测试 |
| checkpoint | `torch.distributed.checkpoint.state_dict.set_model_state_dict / set_optimizer_state_dict / set_state_dict` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | 950 未收录；DTensor 回写（to_local().copy_）在 NPU 无验证 |
| dtensor-core | `torch.distributed.tensor.empty / full / ones / zeros` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | 文档缺口（非功能限制） |
| dtensor-core | `torch.distributed.tensor.placement_types.Partial` | supported | 需验证/补测试 | supported（<=2.13） | confirmed | NPU 文档仅 950 标注 Partial 支持，910b/A3 未收录 |
| dtensor-core | `torch.distributed.tensor.rand / torch.distributed.tensor.randn` | unverified | 需验证/补测试 | supported（<=2.13） | confirmed | 确定性分布式 RNG 语义在 NPU 未验证 |
| tensor-parallel | `RowwiseParallel` | supported | 需验证/补测试 | alpha（<=2.13） | uncertain | NPU 文档未标注 dtype/产品限制，但实现与 Colwise 一样经 distribute_module（NPU 文档限 bf16/fp16/fp32）；输出 Replicate/Shard 的重分布会触发 all_reduce 或 reduce_scatter。 |
| pipelining-optim | `torch.distributed.pipelining.pipeline / Pipe (export 追踪前端，含 Pipe.build_stage)` | supported | 上游缺失 | missing（<=2.13） | confirmed | export 追踪前端（pipeline→Pipe→Pipe.build_stage→_PipelineStage）明确拒绝 DTensor 输入/metadata；TP+PP 且阶段边界为 DTensor（如 SP 分片激活）时只能改用手写 PipelineStage。 |

## 三、分模块清单

### 1. DTensor 核心 (torch.distributed.tensor)

**校验总结**：对 33 条 findings 逐条对照上游 2.16 源码/文档、本地 torch 2.12.0+cpu 安装包与 2.13-2.15 快照、NPU 2.13/2.14 文档、torch_npu 源码与 test/distributed 测试：32 条 confirmed（其中多条需修正 status/notes），1 条 refuted（debug.op_coverage 非公开 API）。重点分支核对：①placement 分支类型体系成立，但 Partial 的 partial 判定与 NPU 测试矛盾——test_pointwise_ops.py:148（Partial+Partial）、test_math_ops.py:97（@SupportedDevices Ascend910B，foreach_max 产出 Partial(\"max\")）、test_tp_examples.py:506（loss_parallel）均未限产品，说明 910B 上功能可用，正确结论是 supported + 文档缺口（npu_verify），而非 npu_partial；Shard/_StridedShard 的 public 成员（dim、local_shard_size_and_offset、split_factor）与 Partial.reduce_op 被 finder 漏列。②redistribute placement 对：NPU 已覆盖 shard↔replicate、partial→replicate/shard、replicate→partial（内部）等分支，仅 Shard→Partial(sum) 与 dtype 参数无专项用例；forward_dtype/backward_dtype 并非 2.16 新增（2.12 _api.py:619-620 已有），2.12 只是拒绝一切“到 Partial”的转换。③from_local 分支：grad_placements（test_dtensor.py:212）、shape+stride 不等分片（…

| 接口 | 角色 | 上游支持（版本） | NPU 现状 | 缺口类型 | 优先级 | 校验 | 说明/限制 |
|---|---|---|---|---|---|---|---|
| `torch.distributed.tensor.DTensor` | DTensor核心接口 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | NPU 文档 dtype 白名单：input 仅 bf16/fp16/fp32/fp64/uint8/int8/int16/int32/int64/bool/complex64/complex128 |
| `torch.distributed.tensor.DTensor.from_local` | DTensor核心接口 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | local_tensor dtype 白名单（文档 :68） |
| `torch.distributed.tensor.DTensor.redistribute` | DTensor核心接口 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | input dtype 仅 bf16/fp16/fp32/fp64/uint8/int8/int32/int64/bool（文档 :114） |
| `torch.distributed.tensor.distribute_module` | DTensor核心接口 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | input 仅 bf16/fp16/fp32（文档 :352） |
| `torch.distributed.tensor.distribute_tensor` | DTensor核心接口 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | tensor dtype 仅 bf16/fp16/fp32/fp64/uint8/int8/int32/int64/bool（文档 :330） |
| `torch.distributed.tensor.empty / full / ones / zeros` | DTensor核心接口 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | 文档缺口（非功能限制） |
| `torch.distributed.tensor.placement_types.Partial` | DTensor核心接口 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | NPU 文档仅 950 标注 Partial 支持，910b/A3 未收录 |
| `torch.distributed.tensor.rand / torch.distributed.tensor.randn` | DTensor核心接口 | supported（<=2.13） | unverified | 需验证/补测试 | P1 | confirmed | 确定性分布式 RNG 语义在 NPU 未验证 |
| `context_parallel_unshard / set_rotate_method / _cp_options / _LoadBalancer(_HeadTail/_PerDocument) / _ContextParallel / torch_npu.distributed.tensor.experimental.context_parallel` | NPU自研接口 | alpha（<=2.13） | supported | torch_npu 需适配 | P2 | confirmed | NPU 包装模块未 re-export 上游 2.16 的 flex_cp_allgather 与 _PTRRLoadBalancer（上游 __init__.py:17,22,40,45），且这些符号不在上游公开文档中；建议 NPU 包装与上游 _context_parallel.__all__ 对齐（npu_adapt）。 |
| `torch.distributed.tensor.experimental.context_parallel` | DTensor核心接口 | alpha（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | BNSD-only；不支持 pse/padding_mask/prefix/actual_seq_qlen/actual_seq_kvlen/sink 及任意非 causal mask；load balance 要求 causal；不支持 torch.compile 出图 |
| `torch.distributed.tensor.placement_types.Shard` | DTensor核心接口 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | input dtype 仅 bf16/fp16/fp32/fp64/uint8/int8/int32/int64/bool/complex64/complex128（文档 :183） |
| `torch.distributed.tensor.placement_types._StridedShard` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | input dtype 仅 bf16/fp16/fp32/fp64/uint8/int8/int32/int64/bool（文档 :205） |
| `CommDebugMode.get_comm_counts / get_total_counts / get_parameter_info / get_sharding_info / generate_comm_debug_tracing_table / log_comm_debug_tracing_table_to_file` | DTensor核心接口 | supported（<=2.13） | supported | 需验证/补测试 | P2 | confirmed | 文档缺口 + tracing table 方法（依赖模块追踪）在 NPU 未见验证。 |
| `DTensor + torch.compile (dynamo/fakify/fullgraph)` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P2 | confirmed | NPU 仅覆盖 eager/aot_eager 后端，未验证 inductor；context_parallel 文档明确不支持 torch.compile；NPU 文档未收录 DTensor 的 compile 支持情况。 |
| `DTensor DCP 挂钩 __create_write_items__ / __create_chunk_list__ / __get_tensor_shard__` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P2 | confirmed | NPU 文档未单列三个 DCP 挂钩，功能由 DCP 测试间接覆盖（也属 DCP 模块审计范围）。 |
| `torch.distributed.tensor.DTensor.device_mesh` | DTensor核心接口 | supported（<=2.13） | supported | 需验证/补测试 | P2 | confirmed | 文档缺口 |
| `torch.distributed.tensor.DTensor.placements` | DTensor核心接口 | supported（<=2.13） | supported | 需验证/补测试 | P2 | confirmed | 950 未在文档标注，建议补；实现为上游只读 property。 |
| `torch.distributed.tensor.debug.visualize_sharding` | DTensor核心接口 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | 纯 Python 打印实现（可选 rich），风险低，缺文档与验证。 |
| `torch.distributed.tensor.experimental.implicit_replication` | DTensor核心接口 | alpha（<=2.13） | supported | 需验证/补测试 | P2 | confirmed | 实现为切换 DTensor._op_dispatcher._allow_implicit_replication 的 contextmanager，纯 Python；缺文档。 |
| `torch.distributed.tensor.experimental.local_map` | DTensor核心接口 | alpha（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | 纯 Python wrapper（含 spmd_types 分支 _func_map.py:19-24），NPU 上大概率可用但零验证；torchtitan/TP 自定义函数场景会用到。 |
| `torch.distributed.tensor.linspace / torch.distributed.tensor.logspace` | DTensor核心接口 | supported（2.14） | supported | 需验证/补测试 | P2 | confirmed | 2.13 分支不存在该 API |
| `torch.distributed.tensor.placement_types.Placement (is_shard / is_replicate / is_partial)` | DTensor核心接口 | supported（<=2.13） | supported | 需验证/补测试 | P2 | confirmed | is_partial 为上游 C++ pybind 成员，NPU 上可用性风险低；文档缺 is_partial 条目，建议补齐。Placement 是分支类型体系的基类。 |
| `torch.distributed.tensor.placement_types._MaskPartial` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P2 | confirmed | 私有 placement，供 loss_parallel/embedding 内部使用；建议在 TP/loss_parallel 文档中标注其依赖。2.12 安装源码已存在（.../site-packages/torch/distributed/tensor/placement_types.py:1387），故 first version 记为 <=2.13。 |

**校验阶段补漏（finder 未列，需纳入跟踪）**：
- torch.distributed.tensor.placement_types.Shard.dim（Placement 参数成员；上游 autoclass :members: 文档化，NPU 文档未列）
- torch.distributed.tensor.placement_types.Partial.reduce_op（sum/max/min/avg 归约分支选择，是 Partial 分支语义的核心参数；上游文档化，NPU 文档未列）
- torch.distributed.tensor.placement_types.Shard.local_shard_size_and_offset（公共静态方法，不等分片偏移的公共入口；finder 仅在 Shard notes 提及）
- torch.distributed.tensor.placement_types._StridedShard.local_shard_size_and_offset（组合分片偏移公共方法）
- torch.distributed.tensor.placement_types._StridedShard.split_factor（组合分片参数 property；仅被写在 notes）
- torch.distributed.tensor.experimental._context_parallel._RotateMethod（ALL_TO_ALL/ALL_GATHER 旋转分支选择器，NPU 测试 test_context_parallel_attention.py:236 直接使用）
- torch.distributed.tensor.experimental._context_parallel._CausalBehavior / _is_causal_behavior（causal 分支行为判定，CP 分支核心）
- torch.distributed.tensor.experimental._context_parallel.flex_cp_allgather（2.16 CP 自定义集合通信，上游 __all__ 成员，NPU 包装未导出）
- torch.distributed.tensor.experimental._context_parallel._PTRRLoadBalancer（负载均衡分支，上游 __all__ 成员，NPU 包装未导出）
- torch.distributed.tensor.experimental._context_parallel._context_parallel_shard / _enable_context_parallel_dispatcher / _disable_context_parallel_dispatcher（NPU 测试直接调用 _context_parallel_shard 与 _enable/_disable dispatcher）
- torch.distributed.tensor.experimental._context_parallel._templated_ring_attention（experimental/_attention.py __all__ 导出的 ring attention 实现入口）
- torch.distributed.tensor._random.manual_seed / is_rng_supported_mesh（DTensor RNG 能力分支与种子设置；NPU test_random_ops.py:13,39 直接使用，finder 仅在 rand/randn notes 提及）
- torch.distributed.tensor.experimental._tp_transform.tensor_parallel_transformation（experimental 子模块 __all__，未文档化的 TP 图变换实验接口）
- torch_npu._compat.distributed.register_op_strategy（NPU 兼容层，版本分支封装 torch.distributed.tensor._ops.utils.register_op_strategy，_math_ops/_pointwise_ops 使用；属分支式兼容接口）

### 2. DeviceMesh (torch.distributed.device_mesh)

**校验总结**：对 DeviceMesh 的 24 条 findings 逐条核对上游 release/2.16 源码、2.13/2.14 NPU 文档、torch_npu 源码与 test/distributed，并用本机安装的 torch 2.12.0+cpu 源码做版本下界校验。结论：20 confirmed、2 refuted、2 uncertain。关键误报两条：(1) init_device_mesh 在 NPU 2.14 文档仅标 950DT，但同页 DeviceMesh 构造器三产品支持，NPU 测试(NPUDTensorTestBase.device_type 恒为 npu)与 torch_npu 优化器示例都以 npu 调用，属文档标注缺陷(npu_doc_gap/P3)，不是 npu_partial/P1；(2) torch.distributed.tensor.device_mesh 是纯 re-export，且已被 NPU test_dtensor_native_kwargs_strategy.py 直接 import 并构造 DeviceMesh，unverified 不成立。部分误报两条：(8) _get_pg_from_name/_pg_registry 在 2.12 已存在，普通 torch.compile 的 funcol._resolve_group 会走该 registry 分支且被 NPU test_dtensor_compile 的 redistribute fullgraph 用例覆盖，仅 _maybe_traced_group(CooR/make_fx)未验证；(12) __getstate__/__setstate__ 被 test_dtensor_save_load 间接覆盖、opaque 注册在 import 时执行，仅 _stable_hash 与 _device_mesh_reconstruct_fn 未验证。重要 upstream_since 修正：安装的 torch 2.12 源码已含 split_group 分支、bac…

| 接口 | 角色 | 上游支持（版本） | NPU 现状 | 缺口类型 | 优先级 | 校验 | 说明/限制 |
|---|---|---|---|---|---|---|---|
| `DeviceMesh.get_group() 的 torch_npu pipelining 调用分支` | DTensor工作流依赖 | supported（<=2.13） | partial | torch_npu 需适配 | P1 | confirmed | DTensor 参数位于多维 mesh 时 get_group() 抛 RuntimeError，torch_npu pipelining FX 路径不会进入 get_group(0) 回退，pipelining+TP(多维 mesh) 直接异常退出 |
| `DeviceMesh._init_process_groups / _init_one_process_group 的 split_group 分支` | 通信底座 | alpha（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | ProcessGroupHCCL 未实现 supportsSplitting(默认 false)，DeviceMesh 在 NPU 永远走 new_group 循环：每个 mesh dim 对每个子组各建一次链，无法使用 split_group 的一次分裂建链与 eager 绑卡；功能正确但建链开销/扩展性受限 |
| `DeviceMesh(..., preserve_rank_order=...)` | DTensor核心接口 | supported（unknown） | unverified | 需验证/补测试 | P2 | confirmed | HCCL new_group(sort_ranks=False) 的非升序 rank 组、以及 permuted full-world 不再复用 default_group 的分支在 NPU 未验证 |
| `DeviceMesh._is_current_rank_part_of_mesh()（非成员 rank 的 DTensor 调度分支）` | DTensor核心接口 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | 子 mesh 只含部分 world rank（非成员 rank 返回空 local tensor、跳过集合通信、get_coordinate 返回 None）的语义未在 NPU 验证 |
| `DeviceMesh._sym_get_coordinate() / torch.distributed._ops.device_mesh::{_runtime_compute_coordinate_on_dim, _get_flattened_submesh, _get_submesh}` | DTensor核心接口 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | CompositeExplicitAutograd/fake 实现本身设备无关，但 make_fx 下 DeviceMesh 重建、runtime 坐标 SymInt 生成/分解路径未在 NPU 验证 |
| `DeviceMesh._unflatten（含 _create_unflatten_mesh）/ DeviceMesh._flatten(backend_override=...)` | DTensor工作流依赖 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | _unflatten 会按 partial_layout 重新创建 HCCL 子组；backend_override 逐 dim 传 Options 的路径未验证 |
| `DeviceMesh.abort()` | DTensor核心接口 | alpha（unknown） | unverified | 需验证/补测试 | P2 | confirmed | NPU 上 _start_coalescing(npu) + ProcessGroupHCCL.abort() 组合未验证；device 选择依赖 torch.accelerator.current_accelerator() 返回 npu |
| `init_device_mesh(backend_override=...) / DeviceMesh(backend_override=...) / _normalize_backend_override` | DTensor工作流依赖 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | DeviceMesh 逐 dim 指定 HCCL backend 或 ProcessGroupHCCL.Options(hccl_config) 的唯一入口未在 NPU 验证；_init_one_process_group 读取 pg_options._timeout、比较 accelerator backend name，NPU 分支无测试；transfer_to_npu 不会把 backend_override 中的 nccl 转… |
| `DeviceMesh 序列化与 opaque 注册（_device_mesh_reconstruct_fn/_register_distributed_opaque_types/__getstate__/__setstate__/_stable_hash）` | DTensor核心接口 | supported（2.16） | partial | 需验证/补测试 | P2 | uncertain | torch.save/load DeviceMesh（_pg_registry 反序列化）、AOT autograd cache 的 stable hash、make_fx 反向子 mesh 重建未在 NPU 验证 |
| `DeviceMesh.get_group() 的 torch.compile 分支（_maybe_traced_group/_get_pg_from_name/_pg_registry）` | DTensor核心接口 | supported（2.16） | partial | 需验证/补测试 | P2 | uncertain | compile_on_one_rank/make_fx 下从 graph-input mesh 经 _pg_registry 提取 ProcessGroup 的路径未在 NPU 验证 |

**校验阶段补漏（finder 未列，需纳入跟踪）**：
- DeviceMesh._setup_world_group_and_device
- DeviceMesh._compute_coordinates_from_mesh
- DeviceMesh._compute_coordinate_on_dim
- DeviceMesh._get_mesh_tensor_from_full_mesh
- DeviceMesh._create_sub_mesh
- DeviceMesh._get_slice_mesh_layout
- DeviceMesh._create_flatten_mesh
- DeviceMesh.__hash__ / DeviceMesh.__eq__ / DeviceMesh._hash_key

### 3. 张量并行 (torch.distributed.tensor.parallel)

**校验总结**：对 14 条 findings 逐条核对上游 2.16/2.14 源码与文档、NPU 2.14 文档、torch_npu 源码及 test/distributed 用例：12 条 confirmed（多条需修正证据或状态）、1 条 uncertain（RowwiseParallel 的 npu_partial 推断无直接证据）、1 条 refuted（ParallelStyle 不构成 NPU 文档缺口）。 分支式接口的核心结论：(1) PrepareModuleInput 在 NPU 文档中被整体包在 npu="950" 条件块（仅 950DT），但 test_tp_style.py:202/218/271、test_parallelize_api.py:178 和 compile 用例均无产品限制，文档/实测矛盾真实存在；(2) SequenceParallel 文档称三产品支持，唯一用例却仅 @SupportedDevices(['Ascend910B'])，上游 Dropout 段（2.16 test_tp_style.py:433-452）被删，test_tp_random_state.py 缺失，属 A3/950 与 DTensor RNG 未验证（npu_verify），不是已确认限制；(3) PrepareModuleInputOutput 与 input_reshard 在 2.14 社区文档有独立 anchor，但 NPU 2.14 文档与测试均无（input_reshard 仅 import 且 recompute 分支被注释），unverified 成立；(4) ColwiseParallel 的 dtype 限制在 NPU 文档有明文，但同一文档的 int64 embedding 用例可跑通，说明该限制并非覆盖全部输入；(5) RowwiseParallel 被标 partial 仅因 distribute_module 文档 :352 推断，而同页 DTensor.from_local/redistribute（:46/:114）支持 fp…

| 接口 | 角色 | 上游支持（版本） | NPU 现状 | 缺口类型 | 优先级 | 校验 | 说明/限制 |
|---|---|---|---|---|---|---|---|
| `ColwiseParallel` | DTensor工作流依赖 | alpha（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | NPU 文档标注 input 仅支持 bf16/fp16/fp32；上游仅支持 nn.Linear / nn.Embedding（其他模块直接抛 NotImplementedError）；输出布局重分布依赖 DTensor.redistribute。 |
| `PrepareModuleInput` | DTensor工作流依赖 | alpha（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | NPU 2.14 文档仅 Ascend 950DT 标注支持，Atlas A2/A3 未标注；上游支持位置参数逐项 None 占位及 input_kwarg_layouts/desired_input_kwarg_layouts 关键字输入。 |
| `torch_npu.npu_fusion_attention / npu_fusion_attention_grad / npu_fusion_attention_v3 / npu_fusion_attention_grad_v3（DTensor 分片策略）` | NPU自研接口 | missing（unknown） | partial | 部分支持需补齐 | P1 | confirmed | 仅 SDPA 形态可做 TP/DP 分片：pse/padding_mask/prefix/actual_seq_qlen/actual_seq_kvlen/sink 必须为 None 且 keep_prob==1.0；否则只返回 Replicate 策略，TP 头维分片不可用。测试仅 Ascend910B。 |
| `ColwiseParallel / RowwiseParallel × torch.distributed.fsdp（DP+TP 2D 组合）` | DTensor工作流依赖 | alpha（<=2.13） | partial | 需验证/补测试 | P1 | confirmed | FSDP2 仅有 state_dict/HSDP+TP 用例；FSDP1+TP 仅有前向 compile 对齐用例，均无反向/优化器 parity；TP+FSDP 训练态正确性未验证。 |
| `SequenceParallel` | DTensor工作流依赖 | alpha（<=2.13） | partial | 需验证/补测试 | P1 | confirmed | NPU 文档称三产品支持且无限制；仓库单测仅 @SupportedDevices(['Ascend910B'])，Dropout 用例被删除，Transformer e2e 强制 dropout_p=0，DTensor RNG 在 TP 风格下未验证。 |
| `loss_parallel` | DTensor工作流依赖 | alpha（<=2.13） | partial | 需验证/补测试 | P1 | confirmed | NPU 文档：input 仅 bf16/fp16/fp32/int64，950 大 logits 与 A2/A3 存在精度差异；上游：仅交叉熵、label_smoothing 不支持、class-probability target 不支持、多维 mesh 下 reduction='mean' 不支持。 |
| `RowwiseParallel` | DTensor工作流依赖 | alpha（<=2.13） | supported | 需验证/补测试 | P1 | uncertain | NPU 文档未标注 dtype/产品限制，但实现与 Colwise 一样经 distribute_module（NPU 文档限 bf16/fp16/fp32）；输出 Replicate/Shard 的重分布会触发 all_reduce 或 reduce_scatter。 |
| `PrepareModuleInputOutput` | DTensor工作流依赖 | alpha（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | NPU 2.14 清单未收录；仓库单测被删除；继承 PrepareModuleInput 的 950-only 产品限制与 PrepareModuleOutput 的输出重分布约束。 |
| `input_reshard` | DTensor工作流依赖 | alpha（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | NPU 文档未收录；仓库测试仅在 recompute_activation=True 时调用，但该参数被注释禁用；上游同样禁用（TODO: why it failed multi-gpu tests）。 |
| `torch.distributed.tensor.parallel.ddp（_localize_dtensor/_reconstruct_dtensor/_pre_dp_module_transform）/ _data_parallel_utils（sync_grad_hook/_flatten_tensor/_unflatten_tensor）` | DTensor工作流依赖 | supported（unknown） | unverified | 需验证/补测试 | P2 | confirmed | 私有集成点无 NPU 测试；composable replicate（DDP+TP）路径未覆盖；2.16 源码未发现任务提到的 dp_shard/not_replace_random 符号。 |
| `use_local_output=False / 非均匀分片输入路径（ColwiseParallel、RowwiseParallel、PrepareModuleInput/Output）` | DTensor工作流依赖 | alpha（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | 上游默认假设激活在分片维均匀切分；非均匀分片需直接传 DTensor 并 use_local_output=False 才能保留分片信息。NPU 仅有少量 use_local_output=False 用例，无非均匀分片用例。 |

**校验阶段补漏（finder 未列，需纳入跟踪）**：
- torch.distributed.tensor.parallel.fsdp.DTensorExtensions（fsdp.py __all__ 唯一导出；成员 pre_flatten_transform / post_unflatten_transform / chunk_tensor / chunk_dtensor / pre_load_state_dict_transform / all_gather_dtensor；FSDP1+TP 的实际 DTensor 桥，NPU 仅被 test_2d_fsdp_tp_compile 前向间接触发，state_dict/all-gather/chunk 路径未覆盖）
- torch.distributed.tensor.experimental._context_parallel._attention._ContextParallel（ParallelStyle 子类，属 parallelize_module 的分支式接口；torch_npu 在 torch_npu/distributed/tensor/experimental/_context_parallel/_npu_attention.py 注入 NPU ring-attention 实现，test/distributed/tensor/test_context_parallel_attention.py:327 test_tp_cp_2…
- torch.distributed.tensor.experimental.context_parallel / context_parallel_unshard / set_rotate_method（与 TP 组合的上下文接口；NPU 文档 d:/Dataall/dev/open-source/fork/pytorch_cxy/docs/zh/api/native_api/pytorch_2-14-0/torch-distributed-tensor.md:401-421 已收录，限制为仅 fused SDPA/BNSD、不支持 pse/padding_mask/prefix/actual_seq_qlen/actual_se…
- torch.distributed.tensor.experimental.register_sharding（自定义 DTensor 分片策略注册入口，torch_npu 的 npu_fusion_attention/_grad/_v3 策略依赖它；NPU 文档 torch-distributed-tensor.md:423-440 已收录，三产品支持；finder 未把它作为 TP 相关接口列出）
- torch.distributed.tensor.parallel.style.ParallelStyle.src_data_rank（类成员；parallelize_module 会写入该属性，NPU test_parallelize_module_src_data_rank 覆盖 1/None，但自定义 ParallelStyle 继承路径与 src_data_rank 组合未测）
- torch.distributed.tensor.parallel.fsdp 的内部 DTensor 桥成员 _chunk_tensor / _chunk_dtensor / _all_gather_dtensor / _pre_load_state_dict / _rewrite_spec_if_needed（DTensorExtensions 的实现细节，NPU 无直接用例；finder 只在 FSDP 组合 finding 里引用了 fsdp.py:327-400，未把类及成员列为 API）

### 4. FSDP2 (torch.distributed.fsdp / fully_shard)

**校验总结**：逐条核对后：36 条 finding 的 API 均真实存在于上游 2.16（含 FSDP1 的 device_mesh/_use_dtensor），无凭空捏造接口。两处误报需推翻：(1) “FSDP2 默认 all-gather/reduce-scatter 底座” 并非 2.16 切换——v2.13.0 的 distributed_c10d 已公开 all_gather_single/reduce_scatter_single 且 FSDP2 已使用；v2.14+ Backend 对 all_gather_single 与 _allgather_base 双向转发且带防递归 guard，HCCL 只覆写 _allgather_base 也能命中，chunk_cat_mixed_dtype 自 2.15 引入且为 CompositeExplicitAutograd + op-plugin _chunk_cat NPU 实现，NPU 通信测试与 test_pypg_npu trampoline 测试均可佐证“潜在 P0”不成立；(2) fully_shard(list[nn.Module]) 在 NPU 910B 测试中已被大量使用，只是 chunked-loss 语义未覆盖，不应记 unverified。其余 finding 的 npu_status 大多成立，但有若干需修正：reshard/prefetch/share_comm_ctx/unshard 实际有 910B 测试，真实差距是文档（doc_gap）而非功能未验证；upstream_since 需修正——reset_iter_state 为 2.13、set_reduce_scatter_unused_params/max_input_buffers/separate_reduce_scatter_group 为 2.13、set_keep_unsharded_storage 为 2.15、experimental 包与 set_unshard_in_current_stream/get_all_gath…

| 接口 | 角色 | 上游支持（版本） | NPU 现状 | 缺口类型 | 优先级 | 校验 | 说明/限制 |
|---|---|---|---|---|---|---|---|
| `FSDPModule.set_requires_gradient_sync` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | 梯度累积/不通信分支是主训练链路能力，仅 950 文档验证且无 NPU 测试；unsynchronized grad 累积 dtype、与 CPU offload 的组合未验证。 |
| `MixedPrecisionPolicy（param_dtype/reduce_dtype/output_dtype/cast_forward_inputs/param_dtype_override_fn）` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | 文档产品矩阵仅 950；910b/A3 仅有 param_dtype=bf16 的间接测试。reduce_dtype 的 grad_dtype 语义（2.15 变更）、fp16 溢出保护的 pre/post scaling、output_dtype/cast_forward_inputs 与 param_dtype_override_fn 均未验证。 |
| `OffloadPolicy / CPUOffloadPolicy(pin_memory=...)` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | 默认 OffloadPolicy（不 offload）随 fully_shard 隐式支持；CPUOffloadPolicy 的 parameter/grad/optim state 全 offload 与 pin_memory 分支文档仅 950，910b/A3 未纳入产品矩阵；pinned host 内存与异步 D2H/H2D event 顺序无 NPU 说明。 |
| `fully_shard(module) 核心入口（DTensor Shard(0) 参数化）` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | NPU 文档把 fully_shard 输入 dtype 限制为 bf16/fp16/fp32，而底层 DTensor 支持更宽 dtype 集合；非浮点/fp64 参数走 Shard(0) 训练链路未验证。 |
| `fully_shard(dp_mesh_dims=DataParallelMeshDims)` | DTensor工作流依赖 | supported（<=2.13） | unverified | 需验证/补测试 | P1 | confirmed | SPMD 全 mesh 下按命名维提取 DP 子 mesh（FSDPMeshInfo/DDPMeshInfo/HSDPMeshInfo）分支在 NPU 完全未验证；与 spmd_types/DTensor.from_local/redistribute 的联动（_fsdp_param.py:565、1407-1450）也无 NPU 证据。 |
| `FSDPModule.set_symm_mem_for_comm` | 通信底座 | supported（<=2.13） | unverified | torch_npu 需适配 | P2 | confirmed | FSDP2 接口把 symm-mem backend 固定为 NCCL 名称，NPU 的 NPUSHMEM 后端无法通过该参数选择；950 symm-mem 与 FSDP2 组合未验证。 |
| `torch_npu.distributed.fsdp.fully_shard（NPU 增强 patch）` | NPU自研接口 | unknown（unknown） | broken_on_torch>=2.15（2.14 可用） | torch_npu 需适配 | P2 | confirmed | 该自研入口是 opt-in monkeypatch（显式 import torch_npu.distributed.fsdp 才生效），依赖私有内部符号，跨 2.13-2.16 易碎；_use_mem_cache 私有开关无公开设置 API；无文档/测试。 |
| `FSDPModule.set_all_reduce_hook` | 通信底座 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | HSDP hook 分支仅 950 文档验证；stream 参数为 CUDA 类型标注，NPU 需传 torch.npu.Stream 并验证 native HSDP 内部 AR stream 语义。 |
| `FSDPModule.set_gradient_divide_factor / set_reduce_scatter_divide_factor(deprecated)` | 通信底座 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | 新 API 名未收录；HCCL 无原生 AVG/PREMUL，div-factor 语义依赖 SUM+额外 div/预乘 kernel，性能与 fp16 溢出保护分支未在 NPU FSDP2 验证。 |
| `FSDPModule.set_is_last_backward / set_post_optim_event` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | microbatch 调度/post-optim event 分支仅 950 文档验证；torch.Event 在 NPU 为 torch.npu.Event，等待语义需验证。 |
| `FSDPModule.set_requires_all_reduce` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | HSDP 下只 RS 不 AR 的部分归约分支仅 950 文档验证；HCCL 的 AVG/PREMUL 由 SUM+div/预乘模拟（torch_npu/csrc/distributed/ProcessGroupHCCL.cpp:229-244），该开关实际通信路径未测。 |
| `FSDPModule.set_reshard_after_forward / set_reshard_after_backward` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | 运行时切换 reshard（eval 省内存、梯度累积）未验证；set_reshard_after_forward 不支持 DDPMeshInfo（dp_mesh_dims replicate-only）。 |
| `fully_shard(shard_placement_fn=...)（Shard(dim)/ShardPlacementResult）` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | Shard(dim) 有 NPU 测试；ShardPlacementResult 自定义 mesh（MoE/expert 不同 PG）未验证，且该分支产生多个 param group，set_custom_*/set_all_reduce_hook 会拒绝多组。 |
| `FSDPModule.set_unshard_in_backward` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | no_verdict | 仅 950 文档验证；跳过 backward all-gather 的专家分支未在 NPU 测试。 |
| `FSDPModule.reset_iter_state` | DTensor工作流依赖 | supported（2.13） | unverified | 需验证/补测试 | P2 | confirmed | forward/backward 抛异常后的恢复分支未在 NPU 验证；需等待 in-flight 集合通信 event 并 reshard 所有 param group。 |
| `FSDPModule.set_allocate_memory_from_process_group_for_comm` | 通信底座 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | NCCL SHARP/零拷贝的 staging buffer 分配分支在 HCCL 上默认回退普通分配（性能分支），是否支持 allocate_tensor 未确认。 |
| `FSDPModule.set_custom_all_gather / set_custom_reduce_scatter / set_custom_all_reduce（Comm/AllGather/ReduceScatter/AllReduce 接口）` | 通信底座 | alpha（<=2.13（AG/RS）/2.16（AR）） | unverified | 需验证/补测试 | P2 | confirmed | NPU 无参考的 HCCL custom Comm 实现/测试；AllReduce 需遵守 FSDP 内部 AR stream 契约（_fsdp_api.py:171-192）。 |
| `FSDPModule.set_force_sum_reduction_for_comms` | 通信底座 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | NPU 上 HCCL 对 AVG/PREMUL 需要额外 SUM+div/预乘（torch_npu/csrc/distributed/ProcessGroupHCCL.cpp:229-244），该开关可规避额外 kernel，但与 HCCL 通信/CCU 路径的组合未验证。 |
| `FSDPModule.set_keep_unsharded_storage` | DTensor工作流依赖 | supported（2.15） | unverified | 需验证/补测试 | P2 | confirmed | 保留 unsharded 存储以配合图捕获的分支在 NPU 未验证；CUDA graph 语义需替换为 torch.npu.graph 语境。 |
| `FSDPModule.set_reduce_scatter_input_fn / experimental.reduce_scatter_input_fn_with_native_copy` | 通信底座 | alpha（2.16） | unverified | 需验证/补测试 | P2 | confirmed | 自定义 copy-in 回调在 NPU 未验证；native copy 依赖 CUDA 侧 copy/chunk_cat kernel，NPU 无对应实现证据；非零维且不均匀 shard 的梯度直接 NotImplementedError（experimental/__init__.py:107-115）。 |
| `FSDPModule.set_reduce_scatter_max_input_buffers / set_separate_reduce_scatter_group` | 通信底座 | alpha（2.13） | unverified | 需验证/补测试 | P2 | confirmed | RS 独立通信域/多 in-flight buffer 的通信重叠实验分支未在 NPU 验证；HCCL new_group + use_local_synchronization 与多通信域并行行为需验证。 |
| `FSDPModule.set_reduce_scatter_unused_params` | 通信底座 | supported（2.13） | unverified | 需验证/补测试 | P2 | confirmed | MoE/条件分支导致的 reduce-scatter 集合不一致问题在 NPU 未验证。 |
| `FSDPModule.set_unshard_in_current_stream / get_all_gather_copy_in_stream` | 通信底座 | supported（2.16） | unverified | 需验证/补测试 | P2 | confirmed | AG 放在当前流以规避跨流内存碎片的优化未在 NPU 验证；返回的 torch.Stream 与 NPU 流/内存分配器行为需确认；get_all_gather_copy_in_stream 在 lazy init 前调用会 RuntimeError。 |
| `FullyShardedDataParallel(device_mesh=...) / ShardedStateDictConfig._use_dtensor / ShardedOptimStateDictConfig._use_dtensor` | DTensor工作流依赖 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | FSDP1 在 device_mesh 下产出 DTensor sharded state dict（checkpoint/DCP 相关）的分支未在 NPU 验证；NPU 现有 FSDP1 测试走 ShardedTensor。 |
| `GradientReductionHandle / FSDPModule.finalize_backward(async_op) / set_manual_backward_finalization` | DTensor工作流依赖 | supported（2.15） | unverified | 需验证/补测试 | P2 | confirmed | 2.15+ 的异步反传收尾分支（独立于 backward 调用的 reduce-scatter/reshard 收尾、图捕获调度）在 NPU 未验证；NPU 文档基线 2.14 未覆盖。 |
| `experimental.AllGatherInput` | 通信底座 | alpha（2.16） | unverified | 需验证/补测试 | P2 | confirmed | 非零维（Shard(1)）扩展 output 的逐 payload concat/padding 分支未在 NPU 验证；与 uneven shard 交互复杂。 |
| `experimental.all_gather_output_fn_with_native_copy` | 通信底座 | alpha（unknown） | unverified | 需验证/补测试 | P2 | confirmed | CUDA 原生 copy-out kernel 在 NPU 无实现证据；仅对 outer_size 小、非零维 shard 的宽张量有收益，Shard(0) 无收益。 |
| `fully_shard(ignored_params=...)` | DTensor工作流依赖 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | 被忽略参数保持普通 Tensor、与 DTensor 参数混存的冻结/忽略分支未在 NPU 验证（涉及 _move_states_to_device 与 state_dict FQN）。 |
| `FSDPModule.reshard` | DTensor工作流依赖 | supported（<=2.13） | supported | 仅补文档 | P2 | confirmed | 功能有 910B 测试但 NPU 文档仅标注 950，910b/A3 未纳入产品矩阵。 |
| `FSDPModule.set_modules_to_forward_prefetch / set_modules_to_backward_prefetch` | DTensor工作流依赖 | supported（<=2.13） | supported | 仅补文档 | P2 | confirmed | 功能有 910B 测试，但 NPU 文档仅标注 950，产品矩阵未覆盖 910b/A3。 |
| `FSDPModule.unshard(async_op) / UnshardHandle.wait` | DTensor工作流依赖 | supported（<=2.13） | supported | 仅补文档 | P2 | confirmed | unshard 主 API 已支持；UnshardHandle 公开类未收录 NPU 文档，async_op=True 的 handle 语义只有间接测试。 |
| `share_comm_ctx` | 通信底座 | supported（<=2.13） | supported | 仅补文档 | P2 | confirmed | 实现为设备无关的 stream 共享（docstring 写 cuda streams），NPU 有测试但未收录文档；PP + HSDP/TP 组合未单独验证。 |

**校验阶段补漏（finder 未列，需纳入跟踪）**：
- torch.Tensor.grad_dtype（FSDP2 2.15+ 的 per-parameter 梯度 dtype 分支：MixedPrecisionPolicy.reduce_dtype=None 时按参数 grad_dtype 归约；NPU 文档与测试均未覆盖，torchtitan 的 reduce_dtype 配置依赖该语义）
- fsdp_pre_all_gather / fsdp_post_all_gather（FSDP2 all-gather 扩展协议：1 参旧签名与 5 参 outer_size/outer_stride 签名、AllGatherInput 记录返回、非零维 uneven shard 的 padding 约定；NPU 测试只覆盖 plain Tensor 返回）
- torch.distributed.fsdp.FullyShardedDataParallel(device_mesh=..., sharding_strategy=ShardingStrategy.HYBRID_SHARD/_HYBRID_SHARD_ZERO2)（FSDP1 2D mesh HSDP 通信分支；finder 仅审计了 device_mesh 下的 DTensor state-dict 分支）

### 5. 分布式检查点 (torch.distributed.checkpoint)

**校验总结**：16 条 findings 中 14 条成立：DTensor 分派分支（planner_helpers._create_write_items/_create_chunk_list、utils.find_tensor_shard、default_planner submesh 判定、_state_dict_utils._iterate_state_dict、optimizer 的 DTensor 拒绝）均按源码核实；NPU 2.14 DCP 文档确为 0 处 DTensor，2.10-2.14 均无 CheckpointableTensor/fsspec 条目；test/distributed/checkpoint 无任何 DTensor 用例，FSDP2 DTensor state_dict 测试不经 DCP；test_fsdp_optim_state 的 test_distributed_tensor_planner 实为 FSDP1 ShardedTensor（_use_dtensor 默认 False）。1 条误报（refuted）：StateDictOptions 被降为 npu_partial/npu_partial 缺乏证据——文档三产品支持且无限定，其依赖的 redistribute/from_local/copy_/broadcast 均在 NPU DTensor/通信支持清单，redistribute 的 dtype 限制只排除非常用 dtype，且 broadcast_from_rank0 逐 key 调 dist.broadcast，不会走 dist._broadcast_coalesced，应为 supported+npu_verify。1 条存疑（uncertain）：format_utils 被判 none，但 DynamicMetaLoadPlanner 在 format_utils.py:203 调 _create_chunk_list 命中 DTensor 分支，BroadcastingTorchSaveReader 用 empty…

| 接口 | 角色 | 上游支持（版本） | NPU 现状 | 缺口类型 | 优先级 | 校验 | 说明/限制 |
|---|---|---|---|---|---|---|---|
| `torch.distributed.checkpoint.async_save / state_dict_saver.AsyncCheckpointerType / AsyncSaveResponse` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | hccl-only PG（pg._device_types=[npu]）下 async_save 直接抛错，必须用 cpu:gloo,npu:hccl 混合 PG；PROCESS 模式在 910b/A3 未收录 |
| `torch.distributed.checkpoint.DefaultLoadPlanner` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | meta DTensor 初始化分支（planner_helpers.py:503-509）未见 NPU 验证 |
| `torch.distributed.checkpoint.DefaultSavePlanner` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | 子网格（HSDP/2D mesh）DTensor 的 submesh 判定在 NPU 上无验证 |
| `torch.distributed.checkpoint.load / load_state_dict（DTensor 分片加载）` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | 无 DTensor 重分片（reshard）加载验证 |
| `torch.distributed.checkpoint.save / save_state_dict（DTensor 分片 state_dict 保存）` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | NPU DCP 文档 0 处提及 DTensor（grep count 0），DTensor 分片保存路径未收录、无 NPU 用例 |
| `torch.distributed.checkpoint.state_dict.get_model_state_dict / get_optimizer_state_dict / get_state_dict` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | 950 产品未收录这三支 API（文档仅 910b/A3）；DTensor 返回值在 NPU 无测试 |
| `torch.distributed.checkpoint.state_dict.set_model_state_dict / set_optimizer_state_dict / set_state_dict` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | 950 未收录；DTensor 回写（to_local().copy_）在 NPU 无验证 |
| `torch.distributed.checkpoint.staging.DefaultStager / StagingOptions / AsyncStager / BlockingAsyncStager` | DTensor工作流依赖 | supported（<=2.13） | partial | torch_npu 需适配 | P2 | confirmed | StagingOptions(use_pinned_memory=True) 在 NPU 被降级为不 pin，失去 pinned 内存加速；BlockingAsyncStager(cache_staged_state_dict=True) 走 Tensor.pin_memory() |
| `torch.distributed.checkpoint.default_planner.create_default_local_save_plan / create_default_local_load_plan / create_default_global_save_plan / create_default_global_load_plan` | DTensor工作流依赖 | supported（<=2.13） | partial | 需验证/补测试 | P2 | confirmed | 仅普通 Tensor 覆盖，DTensor 分支未验证 |
| `torch.distributed.checkpoint.fsspec_filesystem.FsspecReader / FsspecWriter` | DTensor工作流依赖 | supported（2.15） | unverified | 需验证/补测试 | P2 | confirmed | 2.15 新增 API，超出 NPU 2.14 文档范围，未验证 |
| `torch.distributed.checkpoint.planner_helpers.create_read_items_for_chunk_list` | DTensor工作流依赖 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | DTensor 分片 chunk 计算未在 NPU 验证 |
| `torch.distributed.checkpoint.protocol.CheckpointableTensor` | DTensor工作流依赖 | supported（2.14） | unverified | 需验证/补测试 | P2 | confirmed | NPU 未收录、未验证 |
| `torch.distributed.checkpoint.format_utils.dcp_to_torch_save / torch_save_to_dcp / BroadcastingTorchSaveReader / DynamicMetaLoadPlanner` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P2 | uncertain | 输出重建为完整普通 Tensor（不保留 DTensor 语义，属上游设计），故 DTensor 角度无缺口；dist.broadcast 走 PG 默认设备（NPU 上为 npu） |
| `torch.distributed.checkpoint.optimizer.load_sharded_optimizer_state_dict` | DTensor工作流依赖 | missing（<=2.13） | supported | 上游缺失 | P2 | confirmed | TP 2D 切片只对 ShardedTensor 生效，DTensor optimizer state 不会按 TP 切片 |

**校验阶段补漏（finder 未列，需纳入跟踪）**：
- torch.distributed.checkpoint.planner.WriteItem（DTensor 保存分支产出的 WriteItemType.SHARD 写项，携带 MetadataIndex 全局偏移与 chunk）
- torch.distributed.checkpoint.planner.TensorWriteData（DTensor 的 chunk/properties/size 写契约，由 _create_write_items_for_dtensor 构造）
- torch.distributed.checkpoint.planner.WriteItemType（TENSOR/SHARD/BYTE_IO 分支枚举，DTensor 走 SHARD）
- torch.distributed.checkpoint.planner.ReadItem（DTensor 本地分片/重分片读取项，由 create_read_items_for_chunk_list 产出）
- torch.distributed.checkpoint.planner.LoadItemType（TENSOR/BYTE_IO 分支枚举）
- torch.distributed.checkpoint.LoadPlanner.resolve_tensor / commit_tensor（自定义 planner 的 DTensor 分片解析入口）
- torch.distributed.checkpoint.SavePlanner.resolve_data（自定义 planner 的 DTensor 分片解析入口）
- torch.distributed.checkpoint.DefaultSavePlanner.lookup_object / DefaultLoadPlanner.lookup_tensor（实际触发 utils.find_state_dict_object→find_tensor_shard→DTensor.__get_tensor_shard__ 的公开扩展点；NPU 文档单独收录，finder 未单列）
- torch.distributed.tensor.DTensor.__create_write_items__ / __create_chunk_list__ / __get_tensor_shard__（DCP 的 DTensor 分支协议；上游 tensor.md 仅以 special-members 收录 __create_chunk_list__，NPU 文档未收录）
- torch.distributed.checkpoint.utils.find_tensor_shard / find_state_dict_object（内部 DTensor/CheckpointableTensor 分派函数，未文档化，是加载侧分支入口）

### 6. 流水并行与优化器 (pipelining / optim)

**校验总结**：共 17 条 findings：16 条事实基本成立（多条需修正 npu_status/gap/upstream_since），1 条误报（PipelineStage/build_stage 条目）。核心结论：本模块最大 DTensor 缺口在上游——traced/export 前端（pipeline、Pipe.build_stage、模块级 build_stage）在 stage.py:1631-1638 显式拒绝 DTensor，属 upstream_gap，torch_npu 适配层无法补齐；手写 PipelineStage 分支上游已完整支持 DTensor（静态/动态 metadata、DTensor.from_local 重建），NPU 有普通 Tensor 用例但无 DTensor 用例（npu_verify）。按分支式接口校验的要点：(1) build_stage 不是手写前端，被 finder 误归入手写分支，且手动动态 metadata 的 send/recv_object_list(use_batch=True) 已被 NPU test_manual/test_grad_with_manual 在 HCCL 上覆盖，'HCCL 未验证'不成立；(2) torch_npu FX 前端在多维 mesh 上不会回退 get_group(0) 取错组，而是因 DeviceMesh.get_group() 抛 RuntimeError 且代码只捕 TypeError 直接失败；(3) FSDP2/PP 的 DTensor lowering 真实入口是私有 _PipelineScheduleRuntime 与 ScheduleLoopedBFS/Interleaved1F1B/InterleavedZeroBubble/ZBV/DualPipeV 的 max_active_stages/unshard_lookahead/defer_reduce_grad_wait/max_outstanding_sends，PipelineScheduleMulti 基类…

| 接口 | 角色 | 上游支持（版本） | NPU 现状 | 缺口类型 | 优先级 | 校验 | 说明/限制 |
|---|---|---|---|---|---|---|---|
| `torch_npu.distributed.pipelining.pipeline(mode='fx', atomic_units=...)（NPU 自研 FX 切分前端）` | NPU自研接口 | missing（unknown） | partial | 部分支持需补齐 | P1 | confirmed | FX warmup 元数据丢失 DTensor placements/局部 shape；TP 组按 mesh 第 0 维推断，多维 mesh（dp/tp 顺序不同）可能取错组；PP+TP 时某些 PP 组可能不执行 warmup。 |
| `PipelineScheduleMulti / PipelineScheduleRuntime 的 FSDP2 集成（UNSHARD/RESHARD、unshard_lookahead、defer_reduce_grad）` | DTensor工作流依赖 | supported（<=2.13（基础）/2.16（lookahead）） | unverified | 需验证/补测试 | P1 | confirmed | FSDP2 参数即 DTensor；PP+FSDP2 的 all-gather/reshard、unshard_lookahead 策略在 NPU 未验证（torch_npu 有 fully_shard patch，但无 PP 集成用例）。 |
| `ScheduleGPipe / Schedule1F1B / ScheduleInterleaved1F1B / ScheduleLoopedBFS / ScheduleInterleavedZeroBubble / PipelineScheduleSingle.step / PipelineScheduleMulti.step` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | schedule 通过 microbatch 工具间接支持 DTensor；NPU 多进程 schedule 用例未使用 DTensor 输入/输出，DTensor 分片、target 分片与 _merge_outputs 的 placement 校验未验证。 |
| `microbatch.TensorChunkSpec / split_args_kwargs_into_chunks / merge_chunks` | DTensor工作流依赖 | supported（<=2.13） | supported | 需验证/补测试 | P1 | confirmed | 上游已显式实现 DTensor 切分/合并（避免 all-gather 到 Replicate）；NPU 无 DTensor 用例，不均匀 shard/多 placement 场景未验证。 |
| `torch.distributed.pipelining.pipeline / Pipe (export 追踪前端，含 Pipe.build_stage)` | DTensor工作流依赖 | missing（<=2.13） | supported | 上游缺失 | P1 | confirmed | export 追踪前端（pipeline→Pipe→Pipe.build_stage→_PipelineStage）明确拒绝 DTensor 输入/metadata；TP+PP 且阶段边界为 DTensor（如 SP 分片激活）时只能改用手写 PipelineStage。 |
| `ScheduleZBVZeroBubble` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | 文档仅声明 950DT 支持；910b/A3 未声明，DTensor 组合无验证。 |
| `ScheduleDualPipeV` | DTensor工作流依赖 | supported（<=2.13） | unverified | 需验证/补测试 | P2 | confirmed | NPU 无文档、无测试；DualPipeV 的 DTensor 输入未验证。 |
| `PostLocalSGDOptimizer` | DTensor工作流依赖 | missing（<=2.13） | supported | 上游缺失 | P2 | confirmed | 模型平均把参数拍平成普通 Tensor 再 all_reduce，DTensor 参数会失败或被替换为普通 Tensor；上游未集成。 |
| `ZeroRedundancyOptimizer` | DTensor工作流依赖 | missing（<=2.13） | partial | 上游缺失 | P2 | confirmed | DTensor 参数不受支持（c10d broadcast 不接收 DTensor，bucket 假设普通 Tensor 存储）；NPU 文档的限制项与 DTensor 无关。 |
| `_apply_optimizer_in_backward / _get_in_backward_optimizers` | DTensor工作流依赖 | missing（<=2.13） | unverified | 上游缺失 | P2 | confirmed | FSDP2 的 DTensor 分片参数不适用该 hook；NPU 无实现/测试。 |

**校验阶段补漏（finder 未列，需纳入跟踪）**：
- torch.distributed.pipelining.Pipe.from_tracing（C:/Users/chenxingying/AppData/Local/Temp/ptsrc-2.16/pytorch-release-2.16/torch/distributed/pipelining/_IR.py:1070-1129；traced/export 分支的类方法，未在 __init__/文档 API 表中；其 DTensor 边界被 _PipelineStage 拒绝，与 pipeline/Pipe 条目同源缺口）
- torch.distributed.pipelining._IR.annotate_split_points（_IR.py:1223-1244；SplitPoint.BEGINNING/END 的实现，pipeline(split_spec=...) 的 traced 分支共用 DTensor 限制；finder 只列了 pipe_split/SplitPoint）
- torch.distributed.pipelining.stage.PipelineStage.forward_one_chunk / backward_one_chunk（stage.py:1138/1233；DTensor 激活经 _retrieve_recv_activations（stage.py:935-1021）与梯度经 _retrieve_recv_grads（stage.py:994-1030）用 DTensor.from_local 重建，是手写分支 DTensor 运行时的真正入口，NPU 无 DTensor 用例）
- torch.distributed.pipelining.stage.PipelineStage.perform_reduce_grad / start_gradient_reduction / wait_for_gradient_reduction（stage.py:1412-1441；FSDP2 finalize_backward(async_op=True) 处理 DTensor 参数梯度，是 PP+FSDP2 梯度归约分支，NPU 无 FSDP2+PP 用例）
- PipelineScheduleSingle.step / PipelineScheduleMulti.step 的 finalize_gradients 参数（schedules.py:1160-1172/2908-2920；控制是否在当前 step 完成 FSDP2 梯度 finalize，属 DTensor/FSDP2 分支参数，finder 的 FSDP2 条目未列，NPU 未覆盖）
- torch.distributed.pipelining.schedules._PipelineScheduleRuntime 及运行时子类 ScheduleLoopedBFS/ScheduleInterleaved1F1B/ScheduleInterleavedZeroBubble/ScheduleZBVZeroBubble/ScheduleDualPipeV 的 max_active_stages/unshard_lookahead/defer_reduce_grad_wait/max_outstanding_sends 构造参数（schedules.py:3275,3935-3939,4200-4204,4333-4337,…
- torch.distributed.pipelining.microbatch.TensorChunkSpec.from_tuple / from_dict（microbatch.py:79/98；DTensor 切分 spec 的构造类方法，NPU test_microbatch 仅普通 Tensor）

### 7. c10d 通信底座 + functional collectives

**校验总结**：共校验 39 条：confirmed 29、refuted 9、uncertain 1。关键修正：(1) 版本叙事错误——dist.all_gather_single/reduce_scatter_single 并非 2.16 新增，v2.13.0 已存在（gather_single/gather_into_tensor 自 2.14 存在）；_functional_collectives.all_gather_single/reduce_scatter_single 及 all_gather_single_coalesced/reduce_scatter_single_coalesced 也在 2.13/2.14 已存在，2.16 新增的只是公共 functional_collectives 再导出模块与部分 coalesced/wait_tensors/reduce/gather/scatter 算子。因此 #1/#2/#15 的 upstream_since=2.16 错误，若干 notes 的“2.16 改名/弃用”也不成立（别名自 2.13 起就弃用并转向 *_single）。(2) HCCL 通过 Backend 默认转发即可支持新后端名：all_gather_single→_allgather_base、reduce_scatter_single→_reduce_scatter_base、all_gather_single_coalesced→allgather_into_tensor_coalesced、reduce_scatter_single_coalesced→reduce_scatter_tensor_coalesced，而 ProcessGroupHCCL 已 override 这些旧方法；c10d Ops 的 PrivateUse1 实现按 backend->方法 调用。故 #1/#2/#3/#4/#14/#29 的 unverified/P1 阻塞均为误报，NPU 旧名测试实际已覆盖新实现。(3) 真正不支持的是 all_gather_c…

| 接口 | 角色 | 上游支持（版本） | NPU 现状 | 缺口类型 | 优先级 | 校验 | 说明/限制 |
|---|---|---|---|---|---|---|---|
| `torch.distributed.all_reduce` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | 文档 dtype 限 bf16/fp16/fp32/int32/int64/bool（无 fp64/complex）；ReduceOp 组合需按 dtype 确认 |
| `torch.distributed.init_process_group (backend='hccl')` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | 文档限制：pg_options 传 ProcessGroupHCCL.Options 时只能经 hccl_config 配置缓冲区/group_name；另 torch_npu 重写 _new_process_group_helper |
| `torch.distributed.new_group` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P1 | confirmed | pg_options 仅支持 ProcessGroupHCCL.Options/hccl_config；DeviceMesh 在 HCCL 不支持 splitting 时走 new_group 回退 |
| `torch.distributed.all_gather_coalesced` | 通信底座 | missing（<=2.13） | unsupported | torch_npu 需适配 | P2 | confirmed | HCCL 未声明 allgather_coalesced，仅实现 allgather_into_tensor_coalesced |
| `torch.distributed.gather_single / torch.distributed.gather_into_tensor` | 通信底座 | missing（2.14） | unsupported | torch_npu 需适配 | P2 | confirmed | NPU 仅适配 gather（_gather + ProcessGroupHCCL::gather），无 gather_single |
| `torch.distributed.all_gather` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | tensor dtype 限 bf16/fp16/fp32/int8/int32/bool |
| `torch.distributed.all_reduce_coalesced` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | private_apis 文档 dtype 限 fp16/fp32/uint8/int8/int32/int64/bool/complex64，未列 bf16 |
| `torch.distributed.all_to_all_single / torch.distributed.all_to_all` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | all_to_all_single 仅 fp32；all_to_all 仅 fp32 且需 use_compatible_impl(True) 才与原生一致 |
| `torch.distributed.broadcast` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | tensor dtype 限 bf16/fp16/fp32/fp64/uint8/int8/int16/int32/int64/bool |
| `torch.distributed.functional_collectives.all_to_all_single` | DTensor工作流依赖 | supported（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | NPU 仅验证 fp32（c10d all_to_all_single 文档同样限 fp32） |
| `torch.distributed.gather / torch.distributed.scatter` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | HCCL 无原生 gather，默认用 all_gather 模拟并告警；可用 use_compatible_impl(True) 切换；dtype 受限 |
| `torch.distributed.reduce_scatter` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | input_list dtype 限 bf16/fp16/fp32/int8/int32 |
| `torch.distributed.send / recv / isend / irecv / batch_isend_irecv / P2POp` | 通信底座 | missing（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | tensor/p2p_op_list dtype 限 bf16/fp16/fp32/fp64/uint8/int8/int16/int32/int64/bool |
| `torch.distributed.split_group` | 通信底座 | alpha（<=2.13） | partial | 部分支持需补齐 | P2 | confirmed | NPU 文档仅 Ascend 950DT 标注支持；要求父 PG backend supports_splitting，HCCL 未声明该能力，DeviceMesh 会回退 new_group |
| `torch_npu.distributed.functional_all_reduce (npu_custom_dist)` | NPU自研接口 | missing（unknown） | partial | 部分支持需补齐 | P2 | confirmed | 需 Ascend950(A5)+ 与 HCCL_OP_EXPANSION_MODE=CCU_MS；仅 SUM 支持 backward；不支持 ReduceOp 对象/Tensor premul_factor；ProcessGroupWrapper 不支持 |
| `torch.distributed.functional_collectives.permute_tensor` | DTensor工作流依赖 | supported（unknown） | unverified | 需验证/补测试 | P2 | confirmed | 纯 Python 组合 all_to_all_single，无 NPU 文档/测试 |
| `torch.distributed.functional_collectives.wait_tensors` | DTensor工作流依赖 | supported（2.15（public 2.16）） | unverified | 需验证/补测试 | P2 | confirmed | 2.16 新多输出等待分支；NPU 无文档/测试 |
| `torch.ops._c10d_functional 分支 (all_reduce/_/all_reduce_coalesced/_/all_gather_into_tensor(_out/_coalesced)/reduce_scatter_tensor(_out/_coalesced)/all_to_all_single/broadcast(_)/wait_tensor(s)/isend/irecv/batch_p2p_ops)` | DTensor工作流依赖 | supported（<=2.13） | partial | 需验证/补测试 | P2 | uncertain | DTensor/FSDP2 compile 图中的通信算子单元；NPU 通过 HCCL 后端实现，是 redistribite/foreach_reduce 的真实落点 |

**校验阶段补漏（finder 未列，需纳入跟踪）**：
- torch.distributed.reduce（root 归约单张量分支；上游 distributed.md:808，NPU 2.14 文档 902 行三产品支持且带 dtype 限制；finder 只列了 all_reduce/reduce_scatter）
- torch.distributed.monitored_barrier（barrier 调试分支，ProcessGroupWrapper 使用；上游 distributed.md:868，NPU 文档 1164 行三产品支持）
- torch.distributed.send_object_list（object P2P 分支；上游 distributed.md:593，NPU 文档 772 行三产品支持，无限制说明）
- torch.distributed.recv_object_list（send_object_list 的对端分支；上游 distributed.md:597，NPU 2.14 文档未收录，需补验证）
- torch.distributed.shrink_group（组管理收缩分支；2.13+ 已存在，上游 distributed.md:529；finder 只列 new_group/new_subgroups/split_group）
- torch.distributed.functional_collectives.all_reduce_coalesced（公共 funcol 文档 functional_collectives.md:20 的 coalesced 分支；finder 只列 all_reduce）
- torch.distributed._functional_collectives.reduce（legacy→functional remap 的 root reduce 分支；2.16 新增，_functional_collectives.py:170）
- torch.distributed._functional_collectives.gather（legacy→functional remap 的 gather 分支；2.16 新增，_functional_collectives.py:198）
- torch.distributed._functional_collectives.scatter（legacy→functional remap 的 scatter 分支；2.16 新增，_functional_collectives.py:216）
- torch.distributed._functional_collectives.all_gather_tensor_inplace / reduce_scatter_tensor_inplace / all_reduce_inplace / all_to_all_inplace / reduce_scatter_inplace（legacy c10d 同步接口的 inplace remap 分支；finder 只列了 all_gather_inplace）
- torch.distributed._functional_collectives.isend_inplace / irecv_inplace / batch_p2p_ops_inplace（P2P 的 inplace remap 分支；2.16 _functional_collectives.py:2289-2362）
- torch.ops._c10d_functional.reduce / gather / scatter / wait_tensors / batch_p2p_ops（2.15/2.16 新增算子分支；finder #36 的算子枚举漏掉 reduce/gather/scatter/wait_tensors，batch_p2p_ops 虽在枚举中但无 NPU 测试）
- torch.distributed.ProcessGroup.all_gather_single / reduce_scatter_single / all_gather_single_coalesced / reduce_scatter_single_coalesced / gather_single（ProcessGroup 类成员分支，c10d 层经 c10d::_allgather_base_ 等 op 落到 backend；FSDP2/_coalescing_manager 直接调用）
- torch.distributed._functional_collectives.allow_inflight_collective_as_graph_input_ctx（compile 图输入在途通信分支，_functional_collectives.py:1805；与 FSDP2/DTensor 编译图相关）

## 四、上游缺失（需 PyTorch 上游补齐，非 torch_npu 独立任务）

- **[P1] torch.distributed.pipelining.pipeline / Pipe (export 追踪前端，含 Pipe.build_stage)**（pipelining-optim）：export 追踪前端（pipeline→Pipe→Pipe.build_stage→_PipelineStage）明确拒绝 DTensor 输入/metadata；TP+PP 且阶段边界为 DTensor（如 SP 分片激活）时只能改用手写 PipelineStage。
- **[P2] PostLocalSGDOptimizer**（pipelining-optim）：模型平均把参数拍平成普通 Tensor 再 all_reduce，DTensor 参数会失败或被替换为普通 Tensor；上游未集成。
- **[P2] ZeroRedundancyOptimizer**（pipelining-optim）：DTensor 参数不受支持（c10d broadcast 不接收 DTensor，bucket 假设普通 Tensor 存储）；NPU 文档的限制项与 DTensor 无关。
- **[P2] _apply_optimizer_in_backward / _get_in_backward_optimizers**（pipelining-optim）：FSDP2 的 DTensor 分片参数不适用该 hook；NPU 无实现/测试。
- **[P2] torch.distributed.checkpoint.optimizer.load_sharded_optimizer_state_dict**（checkpoint）：TP 2D 切片只对 ShardedTensor 生效，DTensor optimizer state 不会按 TP 切片

## 五、非 DTensor 缺口 / DTensor-neutral 项（顺带发现）

- torch.distributed.tensor.placement_types.Replicate（dtensor-core，P2）：无缺口。
- torch.distributed.tensor.DTensor.full_tensor（dtensor-core，P2）：核心查询/收集接口，NPU 测试覆盖充分。
- torch.distributed.tensor.DTensor.to_local（dtensor-core，P2）：grad_placements 提示参数未在 NPU 文档列出。
- torch.distributed.tensor.experimental.register_sharding（dtensor-core，P2）：兼容性分支风险：_attention.py:6、_matrix_ops.py:5、_moe_ops.py:3 仍从已弃用的 torch.distributed._tensor.experimental 导入，依赖上游 _tensor shim（torch/distributed/_tensor/__init__.py:1-31），未来 PyTorch 移除 shim 会导致导入失败，建议迁移到 torch.distributed.tensor.experimental。
- torch.distributed.tensor.debug.CommDebugMode / generate_json_dump（dtensor-core，P2）：无缺口。
- DTensor 序列化 safe globals (torch.serialization.add_safe_globals)（dtensor-core，P2）：仅当 import torch.distributed.tensor 时注册；torch_npu.distributed 导入即触发（torch_npu/distributed/__init__.py:34）。
- foreach / optimizer 集成 (_foreach_supported_types += DTensor; clip_grad_norm_)（dtensor-core，P2）：NPU 自研 _DistributedMuon 也基于 DTensor 参数（torch_npu/optim/distributed_muon.py:352-384）。
- torch.distributed._functional_collectives (all_gather_tensor / reduce_scatter_tensor / all_to_all_single / wait_tensor) 及 torch_npu.distributed.functional_all_reduce（dtensor-core，P2）：DTensor 的集合通信由 funcol 在 local tensor 上完成，HCCL 由 ProcessGroupHCCL 提供；torch_npu 另有 NPU 自研 functional_all_reduce（A5/CCU_MS，见实现 docstring）。
- torch_npu.optim._DistributedMuon (NPU 自研分布式 Muon)（dtensor-core，P2）：NPU 自研 optimizer 对 DTensor 的扩展用例，依赖 DTensor.from_local/full_tensor/Shard 与 HCCL；不属于上游需补齐项。
- torch.distributed._local_tensor（LocalTensorMode/_LocalDeviceHandle/_LocalOffsetBasedRNGTracker/_LocalDeviceMesh 对 DeviceMesh 方法打补丁）（device-mesh，P2）：torch_npu 测试仅覆盖 CPU mesh/fake PG；npu 设备 + LocalTensorMode 未单独验证
- torch.distributed._mesh_layout._FlatLayout/_MeshLayout（device-mesh，P2）：torch.serialization.add_safe_globals 的 torch.load 路径无单独用例
- DeviceMesh.__init__（2D/3D mesh、ArrayLike/Tensor mesh、_init_backend=False、fake backend）（device-mesh，P2）：无
- DeviceMesh.from_group（1D ProcessGroup 分支 / nD list[ProcessGroup] 分支）（device-mesh，P2）：nD 分支要求 mesh.ndim==len(groups) 且 mesh_dim_names 必填（与上游一致）
- DeviceMesh.get_group(mesh_dim=None\|int\|str)（eager 分支）（device-mesh，P2）：ndim>1 且 mesh_dim=None 抛 RuntimeError（该分支被 torch_npu pipelining 误捕 TypeError，见 P1 条目）
- DeviceMesh.get_all_groups / get_local_rank / get_rank / get_coordinate（device-mesh，P2）：get_local_rank 对非成员 rank 的 submesh 无显式保护（上游同行为）
- DeviceMesh.size / ndim / shape / device_type / mesh / mesh_dim_names（device-mesh，P2）：无
- DeviceMesh.__getitem__（str/tuple/list 切片、非连续维度、flatten dim 重组）（device-mesh，P2）：维度索引不满足升序时抛 KeyError（上游同）
- DeviceMesh._flatten（基本路径）（device-mesh，P2）：backend_override 分支另列
- DeviceMesh._concatenate（device-mesh，P2）：无直接单测，靠 FSDP2 HSDP 路径间接覆盖
- torch.distributed.device_mesh._mesh_resources（_MeshEnv.get_current_mesh/get_root_mesh/num_devices_per_host/num_hosts/_get_all_submeshes）/ _get_device_handle / DeviceMesh.__enter__/__exit__（device-mesh，P2）：num_devices_per_host/num_hosts 无单测
- DeviceMesh._get_root_mesh / _get_root_mesh_dim / _get_mesh_dim_by_name / _get_all_submeshes（device-mesh，P2）：无
- parallelize_module（tensor-parallel，P2）：仅接受 1-D DeviceMesh（上游要求，2-D/N-D 需先切片）；plan 支持单个 ParallelStyle 或 FQN dict（含 '*'/'?' 通配、'' 根模块、未匹配告警）。
- PrepareModuleOutput（tensor-parallel，P2）：无文档限制；输出布局与期望不一致时经 DTensor.redistribute，NPU 文档列出的 redistribute dtype 不含 int16/complex64/complex128（常规 bf16/fp16/fp32/fp64 不受影响）。
- fully_shard(mesh=2D DeviceMesh) / HSDP (Replicate, Shard(0))（fsdp2，P2）：HSDP 分支有 910B 测试，但 NPU 文档未单独说明 2D mesh/HSDP 验证范围。
- fully_shard(reshard_after_forward: bool\|int\|None)（fsdp2，P2）：int 重分片到更小 world（如机内 size）已测，文档未说明 int 分支。
- register_fsdp_forward_method（fsdp2，P2）：无 DTensor 特有分支；仅给非 model.forward 方法挂 pre/post-forward hook。
- torch.distributed.checkpoint.HuggingFaceStorageReader / HuggingFaceStorageWriter / QuantizedHuggingFaceStorageReader（checkpoint，P2）：无 DTensor 专属分支，不构成 DTensor 缺口；HF 侧风险仅在 consolidation 的 object 集合通信，NPU 已 patch
- torch.distributed.checkpoint.FileSystemReader / FileSystemWriter（checkpoint，P2）：DTensor 在进入 writer 前已被还原为本地 shard，无 DTensor 分支；默认（非 transfer_to_npu）路径的设备探测无 NPU 专属补丁，但走 torch.accelerator/privateuse1 语义，风险低
- torch.distributed.checkpoint.metadata.TensorProperties / TensorStorageMetadata / ChunkStorageMetadata / Metadata / MetadataIndex / BytesStorageMetadata / StorageMeta（checkpoint，P2）：纯 Python、与设备无关；NPU 张量 is_pinned()=False（现有 NPU 保存用例已验证不报错），不影响正确性
- pipe_split / SplitPoint（pipelining-optim，P2）：切分标记本身 DTensor-neutral；DTensor 限制来自其下游 tracing 前端（见 pipeline 条目）。NPU 无 DTensor 参数模型的切分用例。
- PipelineStageInfo / PipelineStage.register_forward_context（pipelining-optim，P2）：纯 Python 阶段回调元数据，DTensor-neutral；2.15 新增，NPU 2.14 文档未收录、无验证。
- analyze_pipeline_activation_liveness / PipelineActivationLiveness（pipelining-optim，P2）：只分析 schedule 逻辑 slot，不接触张量（DTensor-neutral）；NPU 未验证、未收录。
- get_schedule_class（pipelining-optim，P2）：纯名称分发（分支式接口），DTensor-neutral；NPU 文档缺失。
- _DistributedMuon (torch_npu.optim)（pipelining-optim，P2）：仅 2D 参数；仅 Shard(0)/Shard(1) 走分布式路径（_get_shard_dim 取首个 Shard），Replicate/多维 mesh 与 process_group=None 的 DTensor 路径未验证。
- as_functional_optim / register_functional_optim（pipelining-optim，P2）：DTensor-agnostic：不做分片/通信，DTensor 参数由底层算子 dispatch；无显式 DTensor 支持声明。
- torch.distributed.all_gather_into_tensor / torch.distributed._all_gather_base（c10d-backbone，P2）：2.14 文档未收录这两个旧入口（仅有测试）
- torch.distributed.reduce_scatter_tensor / torch.distributed._reduce_scatter_base（c10d-backbone，P2）：reduce_scatter_tensor 在 2.14 文档未收录；_reduce_scatter_base 仅收录于 private_apis.md:528
- torch.distributed.all_gather_object / broadcast_object_list / gather_object / scatter_object_list（c10d-backbone，P2）：DCP 元数据交换与 DTensor from_local(run_check) 依赖；op 对象为 Python object，不接收 DTensor 本体
- torch.distributed.barrier（c10d-backbone，P2）：作为 FSDP2 通信上下文与 DCP 收尾同步的底层依赖
- torch.distributed.ProcessGroup / torch.distributed.Work（c10d-backbone，P2）：DTensor/FSDP2 全部集合通信的返回句柄与组句柄；ProcessGroup 未单独收录 NPU 文档（以 ProcessGroupNCCL 映射说明呈现）
- torch.distributed.get_process_group_ranks / get_group_rank / get_global_rank（c10d-backbone，P2）：FSDP2 从 mesh 进程组反查 global ranks 的依赖
- torch.distributed.functional_collectives.all_reduce（c10d-backbone，P2）：DTensor Partial→Replicate / _MaskPartial 归约分支；公共模块未在 NPU 2.14 文档收录（文档缺口），实现与测试已覆盖
- torch.distributed.functional_collectives.broadcast（c10d-backbone，P2）：无 DTensor 内部直接调用；公共模块文档缺失
- torch.distributed.functional_collectives.wait_tensor / AsyncCollectiveTensor（c10d-backbone，P2）：DTensor 异步 redistribute 与所有 funcol eager 结果的等待原语
- torch.distributed._functional_collectives.all_gather_tensor / all_gather_tensor_autograd / reduce_scatter_tensor / reduce_scatter_tensor_autograd / all_gather_into_tensor_coalesced / reduce_scatter_tensor_coalesced (deprecated aliases)（c10d-backbone，P2）：NPU 现有测试仍以旧名为入口；2.16 新名覆盖见对应条目，属测试/文档迁移缺口
- torch_npu.distributed.reduce_scatter_tensor_uneven / torch_npu.distributed.all_gather_into_tensor_uneven（c10d-backbone，P2）：NPU 自研的 uneven 分支，用于变长序列/不均匀分片；DTensor 当前不直接调用
- torch_npu.distributed.all_to_all_vc（c10d-backbone，P2）：HcclAlltoAllVC 封装；属于 all_to_all 分支的 NPU 扩展

## 六、对抗校验推翻的断言（17 条，避免重复踩坑）

- [dtensor-core] `torch.distributed.tensor.debug.op_coverage (print_op_coverage_summary)`：该符号不是公开 API：debug/__init__.py 的 __all__ 只有 CommDebugMode/visualize_sharding，print_op_coverage_summary 未被导入；上游 tensor.md 无 autodoc 条目，upstream_api_surface.md 的 tensor.md 23 项也不含它。它只是 debug/_op_coverage.py 内部调试工具，且 2.12 起就未导出。将其列为 NPU 支持缺口属误报，upstream_status=unknown 也不是合法状态。
- [device-mesh] `init_device_mesh`：npu_status=partial/P1 是误报。init_device_mesh 只是上游纯 Python 的一行包装（内部创建 DeviceMesh），而同一份 2.14 NPU 文档中 DeviceMesh 构造器对 A2/A3/950 三产品均标支持，NPU 测试和 torch_npu 优化器示例都以 device_type="npu" 实际调用。真正存在的问题只是文档把 init_device_mesh 单独标成仅 950DT（与同页 DeviceMesh 支持矩阵自相矛盾），属于文档标注缺陷（P3），不是 A2/A3 的实现或验证缺口；upstream_since 实为 <=2.12。
- [device-mesh] `torch.distributed.tensor.device_mesh 模块`：unverified 不成立：该模块是纯 re-export，且 NPU 测试已直接使用——test/distributed/tensor/test_dtensor_native_kwargs_strategy.py:12 明确 from torch.distributed.tensor.device_mesh import DeviceMesh，并在 :18-19 用它构造 DeviceMesh("cpu", ...)（fake PG，world_size 4）。模块本身在安装的 torch 2.12 已存在，upstream_since=2.16 也错误。若要说缺口，仅是 NPU 2.14 文档没有该导入路径条目，属 doc-only。
- [tensor-parallel] `ParallelStyle`：2.13/2.14/2.15 社区文档页均无 torch.distributed.tensor.parallel.ParallelStyle 的 autoclass anchor（只有各子类），2.16 源码文档才在 :35 单独 autoclass；因此 NPU 2.14 未收录不构成产品差异。ParallelStyle 只是抽象基类（src_data_rank + 抽象 _apply），其契约已被 7 个子类的全部用例间接执行，不存在独立的 NPU 行为可验证。finder 自己的 notes 也承认不构成产品差异。
- [fsdp2] `FSDP2 默认 all-gather/reduce-scatter 底座（dist.all_gather_single / dist.reduce_scatter_single / fsdp::chunk_cat_mixed_dtype）`：该 finding 的核心事实错误：(1) dist.all_gather_single/reduce_scatter_single 并非 2.16 引入，v2.13.0 的 distributed_c10d.__all__ 已公开且 FSDP2 v2.13 已调用它（v2.12.1 为 0 处）；(2) “潜在 P0” 不成立：v2.13 的 _allgather_base_ 分发直接调用 backend->_allgather_base，v2.14+ Backend 对 all_gather_single 与 _allgather_base 做双向转发并带 C10D_BACKEND_FORWARDING_GUARD，HCCL 只覆写 _allgather_base 也能被命中；(3) NPU 已有 test_pypg_npu.py 的 all_gather_single trampo…
- [fsdp2] `fully_shard(list[nn.Module]) 分组重载`：finding 的“test 下无 list 入参用例”错误：NPU 910B 测试多处调用 fully_shard([...])（tok_embeddings/pos_embeddings、norm/output、unused_lin/lin 等），list 分组重载已被执行；仅 chunked-loss 的多次 forward/每 chunk 独立 RS 语义未覆盖。因此 npu_status 应为 partial（list 已支持、chunked-loss 未验证），差距是文档+chunked-loss 验证。
- [checkpoint] `torch.distributed.checkpoint.state_dict.StateDictOptions`：把 StateDictOptions 降为 npu_partial 证据不足：它是纯 Python dataclass，NPU 2.14 文档三产品支持且无限制说明；其 DTensor 路径依赖的 redistribute/from_local/to/copy_/broadcast 都在 NPU DTensor/通信支持清单内，redistribute 的 dtype 限制是通用 DTensor 约束且覆盖 bf16/fp16/fp32 等训练常用 dtype；更关键的是 _broadcast_state_dict 逐 key 调用 _broadcast_tensors（len(keys)>=1 立即清空），实际走 dist.broadcast，根本不会进入 dist._broadcast_coalesced 分支，该未验证点与该选项无关。应改 supported + npu_verif…
- [pipelining-optim] `PipelineStage / build_stage（手写 stage 前端，input_args/output_args/input_grads/output_grads/get_mesh）`：两条相反分支被混为一条：(a) 模块级 build_stage（以及 Pipe.build_stage 的函数式版本）返回 _PipelineStage，正是拒绝 DTensor 的 traced 前端，不是手写前端；(b) 只有 PipelineStage 构造器实现 DTensor 静态/动态 metadata。另，'send/recv_object_list 在 HCCL 上未验证'不成立：动态 metadata 推断必经 _recv_meta/_send_meta(use_batch=True)，NPU 的 test_manual 与 test_grad_with_manual(shape_inference=True) 在 2 卡 HCCL 上执行该跨 rank 路径（普通 metadata）。正确的划分：PipelineStage 的 DTensor 能力属 npu_veri…
- [c10d-backbone] `torch.distributed.all_gather_single`：上游并非 2.16 新增：v2.13.0 已有 def all_gather_single（distributed_c10d.py:4292，__all__:132），v2.14.0:5061；all_gather_into_tensor 自 2.13 起就是其弃用别名。且 HCCL 无需声明新方法：ProcessGroup::all_gather_single 经 c10d::_allgather_base_ 的 PrivateUse1 实现调用 backend->all_gather_single（v2.14 Ops.cpp:310），Backend 默认实现再转发 _allgather_base（v2.14 Backend.hpp:360-366），ProcessGroupHCCL 已 override _allgather_base（ProcessGroupHCCL.cpp:72…
- [c10d-backbone] `torch.distributed.reduce_scatter_single`：同样并非 2.16 新增：v2.13.0 已有 def reduce_scatter_single（distributed_c10d.py:4847，__all__:134），v2.14.0:5821；reduce_scatter_tensor 自 2.13 起就是弃用别名。C++ 链路 ProcessGroup::reduce_scatter_single → c10d::_reduce_scatter_base_ → backend->reduce_scatter_single → Backend 默认转发 _reduce_scatter_base（v2.14 Backend.hpp:466-472），ProcessGroupHCCL 已 override _reduce_scatter_base（cpp:7640）。NPU test_reduce_scatter_tensor.py…
- [c10d-backbone] `torch.distributed.functional_collectives.all_gather_single`：底层函数 _functional_collectives.all_gather_single 在 2.13/2.14 已存在（release/2.13 已有 def；2.14:184），2.16 只是新增 public functional_collectives 模块再导出（同一函数对象）。NPU 测试经弃用别名 all_gather_tensor 直接调用 all_gather_single（2.16 _functional_collectives.py:417-432），已由 test_functional_differentials.py:92-118、test_c10d_functional_native.py:235-278 覆盖。把“新公共名”标 unverified 属“已有测试间接覆盖”的误报；仅公共模块文档/命名级用例缺失。
- [c10d-backbone] `torch.distributed.functional_collectives.reduce_scatter_single`：同上：_functional_collectives.reduce_scatter_single 自 2.13 已存在，2.16 才作为公共模块名再导出；NPU 测试经旧别名 reduce_scatter_tensor 调用同一实现（2.16 _functional_collectives.py:451-468），test_functional_differentials.py:121-150、test_c10d_functional_native.py:365-389 已覆盖。npu_status=unverified 不成立。
- [c10d-backbone] `torch.distributed._functional_collectives.all_gather_inplace`：该函数是纯 Python 包装（_functional_collectives.py:2220-2254），内部调用已被 NPU 测试间接覆盖的 funcol.all_gather_single；compute_global_tensor_shape 在 2.13/2.14/2.16 的 torch 核心代码中没有调用点（2.16 仅 test/distributed/tensor/test_utils.py 调用，2.14 _api.py 只 import compute_global_tensor_info），不是 DTensor 创建/查询形状的热路径。upstream_since 也应为 <=2.13（release/2.13 已定义，非 unknown）。int64 shape 用例虽无直接 NPU 测试，但 HCCLUtils.cpp:58 已把 at::kLong 映射为 …
- [c10d-backbone] `torch.distributed.distributed_c10d._coalescing_manager (all_gather_single_coalesced / reduce_scatter_single_coalesced 分支)`：新名 coalesced 方法在 Backend 中与旧名互转发（v2.14 Backend.hpp:397-412、488-503），HCCL 已 override 旧名 allgather_into_tensor_coalesced（hpp:820）与 reduce_scatter_tensor_coalesced（hpp:840）；Ops 的 PrivateUse1 实现调用 backend->all_gather_single_coalesced / reduce_scatter_single_coalesced（v2.14 Ops.cpp:352-373、439-465），默认实现再落到 HCCL 的旧名。_coalescing_manager 自 2.13 起就用这两个新名分支（v2.13 distributed_c10d.py:2886-2909），无需 NPU 适配即可工…
- [c10d-backbone] `torch.distributed.ReduceOp / torch.distributed.reduce_op`：ReduceOp/reduce_op 是枚举类，NPU 三产品均标注支持（无功能限制）；文档中“input 仅支持……”是从张量接口复制的模板文本，对枚举本身不适用。以该文本判 npu_partial 是误报；实际测试已使用 SUM/AVG 等取值。
- [c10d-backbone] `torch.distributed.new_subgroups / new_subgroups_by_enumeration`：两者是纯 Python 便捷封装（2.16 distributed_c10d.py:7222-7334），只调用 new_group/get_world_size/get_process_group_ranks，而这三个 API NPU 均已支持并有文档/测试；没有后端特定代码，torch_npu 无需封装。NPU 文档未收录不等于 unverified/不支持；建议仅补一个 group 管理回归用例。FSDP1 HSDP 使用它。
- [c10d-backbone] `torch.distributed.functional_collectives.all_gather_single_coalesced / reduce_scatter_single_coalesced`：并非 2.16 新名：release/2.13 已定义这两个函数，2.14 位于 _functional_collectives.py:411/440；旧名 all_gather_into_tensor_coalesced/reduce_scatter_tensor_coalesced 自 2.13 起就是其弃用别名（2.16 :613-643）。NPU test_c10d_functional_native.py:329-363、391-419 与 test_functional_differentials.py:210-267 经旧名调用的正是新实现，故 unverified 属误报；2.16 仅新增公共模块再导出。

## 七、建议补齐顺序（按主训练链路）

1. **FSDP2 主链路**：`fully_shard(dp_mesh_dims)`（torchtitan 使用）、`MixedPrecisionPolicy` 的 reduce_dtype/grad_dtype 语义（2.15+）、`set_requires_gradient_sync`、CPU offload 组合；同时修复 torch_npu FSDP 增强 patch 在 torch≥2.15 的 `_wait_all_gather_streams_on_event` 改名失效。
2. **DCP × DTensor**：用 FSDP2+DCP 端到端验证 save/load（含 2D mesh/HSDP 子网格、`StateDictOptions(full_state_dict=True)`、async_save 需 `cpu:gloo,npu:hccl` 混合 PG）。
3. **TP 训练正确性**：fused-attention 在 keep_prob<1 时无法头维分片（Transformer dropout 场景关键）、loss_parallel 多维 mesh、SequenceParallel dropout/RNG、PrepareModuleInput 产品矩阵（文档仅 950 vs 910B 实测通过）。
4. **DTensor 核心**：`rand/randn` 确定性 RNG（OffsetBasedRNGTracker 用例被 skip）与 dtype 白名单对齐；工厂函数与 debug/experimental 接口文档补齐。
5. **Pipelining**：修复 torch_npu FX 前端多维 mesh `get_group()` 的 RuntimeError 捕获；PP+FSDP2（UNSHARD/RESHARD）与 DTensor 激活的手写 PipelineStage 路径补验证。
6. **通信底座**：补 funcol `reduce/gather/scatter/wait_tensors` 等 2.15/2.16 新算子、`recv_object_list`、`shrink_group` 验证；补 all_reduce/all_gather 等 dtype 矩阵（fp64/complex/bf16）。

## 八、局限

- NPU 官方文档基线为 2.14；2.15/2.16 新增 API 天然处于“未验证”状态，需按实际构建版本区分。
- 部分结论来自文档/测试静态证据，未在真实 NPU 集群执行；标注 `uncertain` 的 5 条需实测确认。
- 本报告为 API 级审计，不覆盖算子级（aten/npu op）DTensor sharding strategy 的覆盖度；后者需单独盘点。