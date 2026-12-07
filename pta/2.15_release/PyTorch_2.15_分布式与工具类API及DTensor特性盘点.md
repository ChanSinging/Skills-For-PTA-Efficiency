# PyTorch 2.15 分布式与工具类 API 全量盘点及 DTensor 特性分析

> **版本基线**：PyTorch `v2.15.0`（tag `v2.15.0` / `release/2.15`，commit `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`，2026-10-27）  
> **统计范围**：分布式类 `torch.distributed.*`；工具类 `torch.utils.*`、`torch.autograd.*`  
> **提取方法**：基于 `v2.15.0` 完整源码 AST 导出解析（`__all__`、包级重导出、`torch/_C/*.pyi` 存根）与官方 Sphinx 文档（`docs/source/*.md`）双向核对去重；按符号级源码实现 + 反向引用核查 DTensor 特性涉及情况。  
> **随附全量结构化表格**：[`PyTorch_2.15_distributed_utils_autograd_apis.csv`](./PyTorch_2.15_distributed_utils_autograd_apis.csv)（UTF-8 BOM，可直接用 Excel 筛选与透视）

---

## 1. 全景统计摘要

| 命名空间 | 分类 | 总计 API | 公开 API | 半公开 `_` API | 官方文档收录 | L1-核心原生 | L2-深度集成 | L3-显式适配 | 直接涉及 DTensor 合计 (L1+L2+L3) | L4-机制协同 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `torch.distributed` | 分布式类 | 763 | 553 | 210 | 363 | 54 | 58 | 60 | **172** | 0 |
| `torch.utils` | 工具类 | 508 | 444 | 64 | 117 | 0 | 0 | 5 | **5** | 13 |
| `torch.autograd` | 工具类 | 70 | 70 | 0 | 64 | 0 | 0 | 0 | **0** | 5 |
| **合计** | — | **1341** | **1067** | **274** | **544** | **54** | **58** | **65** | **177** | **18** |

### 核心发现速览

1. **`torch.distributed.*` 是 DTensor 特性的绝对主体**：在 553 个公开 API 中，共有 **81 个**直接涉及 DTensor 特性（L1 核心原生 34 个 + L2 深度集成 47 个）；若包含半公开 `_` 子模块（`_local_tensor`、`_functional_collectives`、`_composable`、`_state_dict_utils`、`_tools`、`_tensor`），直接涉及 DTensor 的 API 共 **172 个**。
   - **PyTorch 2.15 重点增量**：除 `torch.distributed.tensor`（含 TP/CP/local_map/CommDebugMode）、`torch.distributed.fsdp`（FSDP2 全栈基于 DTensor）、`torch.distributed.checkpoint`（DCP 原生支持 DTensor 分片读写与 reshard）外，**`torch.distributed.pipelining` 在 2.15 中已深度集成 DTensor**（`PipelineStage`、`build_stage`、`microbatch`、`schedules` 支持 DTensor 激活收发、元数据缓存重建与保分片 microbatch 切分）。
2. **`torch.utils.*` 公开 API 中无直接 DTensor 专有分支，但半公开模块有 2 处直接耦合**：
   - **`torch.utils._debug_mode`**（`DebugMode`、`get_active_debug_mode`、`hash_tensor_fn`）：源码显式识别 `DTensor`/`DTensorSpec`/`LocalTensor`，记录 DTensor 算子输出 Placement 与 `redistribute` 通信轨迹。
   - **`torch.utils._foreach_utils`**（`_foreach_supported_types`、`_group_tensors_by_device_and_dtype`）：`torch.distributed.tensor` 导入时显式将 `DTensor` 注册进 `_foreach_supported_types`，使优化器与 `clip_grad_norm_` 走融合 foreach 路径。
   - 其余 `torch.utils.checkpoint`、`torch.utils.swap_tensors`、`torch.utils.hooks`、`torch.utils._python_dispatch`、`torch.utils._pytree` 属于 **L4 机制协同**。
3. **`torch.autograd.*` 公开 Python API 无直接 DTensor 专有分支，属 L4 机制协同 + C++ 快速路径支撑**：
   - 70 个公开 API 源码中均无直接 `DTensor` 分支；`DTensor` 依靠自定义 `torch.autograd.Function` 与 `__torch_dispatch__` 透明接入 `backward`/`grad`，并由 `input_reshard`、`CommDebugMode`、FSDP2 复用 `saved_tensors_hooks`、`register_multi_grad_hook`。
   - 底层 C++ `torch/csrc/autograd/python_variable.cpp` 内置了 2.15 的 DTensor 快速路径构造/分发与缓存查询函数（挂载于 `torch._C`）。

---

## 2. 涉及 DTensor 特性的 API 专题汇总

本节按源码证据将 DTensor 相关性划分为四个明确层级：

- **L1-核心原生**：直接定义、构造、分发、重分片、调试或仿真 `DTensor` / `DeviceMesh` / `Placement` 的原生 API。
- **L2-深度集成**：高层并行与状态管理模块（FSDP2 / FSDP1 / DCP / Pipelining / Composable Replicate / `_state_dict_utils`），其核心数据模型或运行契约直接依赖或显式承接 `DTensor`。
- **L3-显式适配**：工具或底层通信模块，源码中存在显式 `DTensor`/`DeviceMesh` 类型分支、注册表写入或跳过逻辑（如 `torch.utils._debug_mode`、`torch.utils._foreach_utils`、`torch.distributed._functional_collectives`、`torch.distributed._tools`）。
- **L4-机制协同**（非直接 DTensor 专有代码，但为关键运行时基础设施）：`torch.utils` 与 `torch.autograd` 公开 Python 源码中无直接 `DTensor` 分支，但作为 `__torch_dispatch__`、`autograd.Function`、`saved_tensors_hooks`、`pytree`、激活重计算与 `swap_tensors` 等基础机制，在 DTensor / FSDP2 / TP / PP 运行链路中被高频调用；同时 PyTorch 2.15 在 C++ `torch/csrc/autograd/python_variable.cpp` 中内置了 DTensor 快速路径。

### 2.1 L1-核心原生 DTensor API（公开 34 个，半公开 20 个）

#### 公开 API

| API | 类型 | 官方文档 | 源码位置 | 说明 |
|---|---|:---:|---|---|
| `torch.distributed.device_mesh.DeviceMesh` | class | 是 | `torch/distributed/device_mesh.py:L188` | DeviceMesh represents a mesh of devices, where layout of devices could be |
| `torch.distributed.device_mesh.init_device_mesh` | function | 是 | `torch/distributed/device_mesh.py:L1640` | Initializes a `DeviceMesh` based on `device_type`, `mesh_shape`, and `mesh_dim_names` parameters. |
| `torch.distributed.tensor.DTensor` | class | 是 | `torch/distributed/tensor/_api.py:L356` | ``DTensor`` (Distributed Tensor) is a subclass of ``torch.Tensor`` that provides single-device like |
| `torch.distributed.tensor.debug.CommDebugMode` | class | 是 | `torch/distributed/tensor/debug/_comm_mode.py:L225` | functional collectives within its context. It does this using a |
| `torch.distributed.tensor.debug.visualize_sharding` | function | 是 | `torch/distributed/tensor/debug/_visualize_sharding.py:L155` | Visualizes sharding in the terminal for :class:`DTensor` that are 1D or 2D. |
| `torch.distributed.tensor.distribute_module` | function | 是 | `torch/distributed/tensor/_api.py:L1151` | Convert a module's parameters/buffers to :class:`DTensor` s, and optionally |
| `torch.distributed.tensor.distribute_tensor` | function | 是 | `torch/distributed/tensor/_api.py:L939` | Distribute a leaf ``torch.Tensor`` (i.e. nn.Parameter/buffers) to the ``device_mesh`` according |
| `torch.distributed.tensor.empty` | function | 是 | `torch/distributed/tensor/_api.py:L1567` | Returns a :class:`DTensor` filled with uninitialized data. The shape of the :class:`DTensor` |
| `torch.distributed.tensor.experimental.context_parallel` | context_manager | 是 | `torch/distributed/tensor/experimental/_context_parallel/_attention.py:L1541` | ``context_parallel`` is an experimental API to enable context |
| `torch.distributed.tensor.experimental.implicit_replication` | context_manager | 是 | `torch/distributed/tensor/experimental/__init__.py:L15` | This context manager allows :class:`DTensor` to implicitly treat all non-DTensors (``torch.Tensor``) |
| `torch.distributed.tensor.experimental.local_map` | function | 是 | `torch/distributed/tensor/experimental/_func_map.py:L218` | to a function that is written to be applied on ``torch.Tensor`` s. It is done by extracting |
| `torch.distributed.tensor.experimental.register_sharding` | function | 是 | `torch/distributed/tensor/experimental/_register_sharding.py:L23` | strategies for an operator when the tensor inputs and outputs are DTensor. |
| `torch.distributed.tensor.full` | function | 是 | `torch/distributed/tensor/_api.py:L1610` | Returns a :class:`DTensor` filled with ``fill_value`` according to ``device_mesh`` and |
| `torch.distributed.tensor.linspace` | function | 是 | `torch/distributed/tensor/_api.py:L1657` | Returns a :class:`DTensor` of size ``steps`` whose values are evenly spaced from |
| `torch.distributed.tensor.logspace` | function | 是 | `torch/distributed/tensor/_api.py:L1726` | Returns a :class:`DTensor` of size ``steps`` whose values are evenly spaced from |
| `torch.distributed.tensor.ones` | function | 是 | `torch/distributed/tensor/_api.py:L1524` | Returns a :class:`DTensor` filled with the scalar value 1, with the shape defined |
| `torch.distributed.tensor.parallel.ColwiseParallel` | class | 是 | `torch/distributed/tensor/parallel/style.py:L45` | Partition a compatible nn.Module in a column-wise fashion. Currently supports nn.Linear and nn.Embedding. |
| `torch.distributed.tensor.parallel.ParallelStyle` | class | 否 | `torch/distributed/tensor/parallel/style.py:L31` | The parallel style contract defines how the module or submodule should be parallelized. |
| `torch.distributed.tensor.parallel.PrepareModuleInput` | class | 是 | `torch/distributed/tensor/parallel/style.py:L442` | Configure the nn.Module's inputs to convert the input tensors of the nn.Module to DTensors at runtime according to |
| `torch.distributed.tensor.parallel.PrepareModuleInputOutput` | class | 是 | `torch/distributed/tensor/parallel/style.py:L717` | Configure the nn.Module's inputs (and outputs) to convert the input tensors (and output tensors, respectively) of the nn.Module |
| `torch.distributed.tensor.parallel.PrepareModuleOutput` | class | 是 | `torch/distributed/tensor/parallel/style.py:L607` | Configure the nn.Module's outputs to convert the output tensors of the nn.Module to DTensors at runtime according to |
| `torch.distributed.tensor.parallel.RowwiseParallel` | class | 是 | `torch/distributed/tensor/parallel/style.py:L186` | Partition a compatible nn.Module in a row-wise fashion. Currently supports nn.Linear and nn.Embedding. |
| `torch.distributed.tensor.parallel.SequenceParallel` | class | 是 | `torch/distributed/tensor/parallel/style.py:L339` | SequenceParallel replicates a compatible ``nn.Module`` parameters and runs the sharded computation with |
| `torch.distributed.tensor.parallel.fsdp.DTensorExtensions` | class | 否 | `torch/distributed/tensor/parallel/fsdp.py:L327` | DTensorExtension is the TensorFlattener extension needed for 2D FSDP + TP. |
| `torch.distributed.tensor.parallel.input_reshard.input_reshard` | function | 是 | `torch/distributed/tensor/parallel/input_reshard.py:L15` | Register hooks to an nn.Module for input resharding, enabling sharding and restoration during backward computation. |
| `torch.distributed.tensor.parallel.loss_parallel` | context_manager | 是 | `torch/distributed/tensor/parallel/loss.py:L31` | A context manager that enables loss parallelism, where efficient parallelized loss computation |
| `torch.distributed.tensor.parallel.parallelize_module` | function | 是 | `torch/distributed/tensor/parallel/api.py:L14` | Apply Tensor Parallelism in PyTorch by parallelizing modules or sub-modules based on a user-specified plan. |
| `torch.distributed.tensor.placement_types.Partial` | class | 是 | `torch/distributed/tensor/placement_types.py:L1762` | DTensor 核心构造/Placement/分片原语（torch/distributed/tensor/placement_types.py:L1762） |
| `torch.distributed.tensor.placement_types.Placement` | class | 是 | `torch/_C/_distributed.pyi:L3` | DTensor 核心构造/Placement/分片原语（torch/_C/_distributed.pyi:L3） |
| `torch.distributed.tensor.placement_types.Replicate` | class | 是 | `torch/distributed/tensor/placement_types.py:L1697` | The ``Replicate()`` placement describes the DTensor replicating on a corresponding |
| `torch.distributed.tensor.placement_types.Shard` | class | 是 | `torch/distributed/tensor/placement_types.py:L162` | The ``Shard(dim)`` placement describes the DTensor sharding on tensor dimension |
| `torch.distributed.tensor.rand` | function | 是 | `torch/distributed/tensor/_api.py:L1799` | Returns a :class:`DTensor` filled with random numbers from a uniform distribution |
| `torch.distributed.tensor.randn` | function | 是 | `torch/distributed/tensor/_api.py:L1843` | Returns a :class:`DTensor` filled with random numbers from a normal distribution |
| `torch.distributed.tensor.zeros` | function | 是 | `torch/distributed/tensor/_api.py:L1887` | Returns a :class:`DTensor` filled with the scalar value 0. |

#### 半公开 / 仿真 / 兼容别名 API（`_local_tensor`、`_tensor`）

| API | 类型 | 源码位置 | 说明 |
|---|---|---|---|
| `torch.distributed._local_tensor.LocalIntNode` | class | `torch/distributed/_local_tensor/__init__.py:L423` | Like a LocalTensor, but for an int. We can't use a 0D tensor to represent this |
| `torch.distributed._local_tensor.LocalRunnerMode` | class | `torch/distributed/_local_tensor/__init__.py:L2001` | A class for running multiple SPMD functions concurrently, however at any point |
| `torch.distributed._local_tensor.LocalTensor` | class | `torch/distributed/_local_tensor/__init__.py:L922` | LocalTensor is a Tensor subclass that simulates a tensor distributed across multiple SPMD |
| `torch.distributed._local_tensor.LocalTensorMode` | class | `torch/distributed/_local_tensor/__init__.py:L1227` | A TorchDispatchMode that simulates SPMD (Single Program, Multiple Data) execution |
| `torch.distributed._local_tensor.enabled_local_tensor_mode` | function | `torch/distributed/_local_tensor/__init__.py:L1811` | Returns the current active LocalTensorMode only if it's enabled. |
| `torch.distributed._local_tensor.get_generator_seed_for_device_type` | function | `torch/distributed/_local_tensor/__init__.py:L1930` | Gets the generator seed for a specific device type, handling LocalTensor mode appropriately. |
| `torch.distributed._local_tensor.get_local_tensor_mode_list` | function | `torch/distributed/_local_tensor/__init__.py:L1196` | LocalTensor 单机多卡 DTensor 仿真 API（torch/distributed/_local_tensor/__init__.py:L1196） |
| `torch.distributed._local_tensor.local_tensor_mode` | function | `torch/distributed/_local_tensor/__init__.py:L1794` | Returns the current active LocalTensorMode if one exists. |
| `torch.distributed._local_tensor.maybe_disable_local_tensor_mode` | function | `torch/distributed/_local_tensor/__init__.py:L1898` | Context manager that disables LocalTensorMode for the duration of the context. |
| `torch.distributed._local_tensor.maybe_enable_local_tracker` | function | `torch/distributed/_local_tensor/__init__.py:L1906` | Returns a context manager for LocalTensor-mode RNG tracking if local tensor mode is enabled. |
| `torch.distributed._local_tensor.maybe_run_for_local_tensor` | function | `torch/distributed/_local_tensor/__init__.py:L1827` | Decorator that ensures a function is executed for each local tensor shard |
| `torch.distributed._local_tensor.rank_map` | function | `torch/distributed/_local_tensor/__init__.py:L1862` | Creates a tensor by mapping a callback over the current rank. |
| `torch.distributed._local_tensor.reconcile_args` | function | `torch/distributed/_local_tensor/__init__.py:L1767` | Reconciles arguments by converting any LocalTensor instances in the input |
| `torch.distributed._local_tensor.tensor_map` | function | `torch/distributed/_local_tensor/__init__.py:L1877` | Transforms a tensor by mapping a callback over the current rank and its |
| `torch.distributed._tensor.placement_types.DTensorSpec` | class | `torch/distributed/tensor/_dtensor_spec.py:L78` | DTensor 旧版命名空间别名（指向 torch.distributed.tensor）（torch/distributed/tensor/_dtensor_spec.py:L78） |
| `torch.distributed._tensor.placement_types.ShardOrder` | constant | `torch/distributed/tensor/_dtensor_spec.py:L64` | DTensor 旧版命名空间别名（指向 torch.distributed.tensor）（torch/distributed/tensor/_dtensor_spec.py:L64） |
| `torch.distributed._tensor.placement_types.ShardOrderEntry` | class | `torch/distributed/tensor/_dtensor_spec.py:L30` | Represents how a single tensor dimension is sharded across mesh dimensions. |
| `torch.distributed._tensor.placement_types.TensorMeta` | class | `torch/distributed/tensor/_dtensor_spec.py:L67` | DTensor 旧版命名空间别名（指向 torch.distributed.tensor）（torch/distributed/tensor/_dtensor_spec.py:L67） |
| `torch.distributed.tensor.placement_types._MaskPartial` | class | `torch/distributed/tensor/placement_types.py:L1893` | A partial mask placement devised for rowwise sharded embedding op, where we need |
| `torch.distributed.tensor.placement_types._StridedShard` | class | `torch/distributed/tensor/placement_types.py:L823` | _StridedShard was originally introduced to support 2D FSDP2 + TP sharding where the tensor |

### 2.2 L2-深度集成 DTensor 的高层并行与检查点 API（共 58 个）

#### FSDP2 与 FSDP1（`torch.distributed.fsdp`）（13 个）

| API | 可见性 | 类型 | 源码位置 | DTensor 涉及方式 |
|---|---|---|---|---|
| `torch.distributed.fsdp.CPUOffloadPolicy` | 公开 | class | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L239` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L239） |
| `torch.distributed.fsdp.DataParallelMeshDims` | 公开 | class | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L188` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L188） |
| `torch.distributed.fsdp.FSDPModule` | 公开 | class | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L330` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fully_shard.py:L330） |
| `torch.distributed.fsdp.FullyShardedDataParallel` | 公开 | class | `torch/distributed/fsdp/fully_sharded_data_parallel.py:L118` | FSDP1 API，显式支持 DeviceMesh 与 DTensor 格式 Sharded StateDict（torch/distributed/fsdp/fully_sharded_data_parallel.py:L118） |
| `torch.distributed.fsdp.GradientReductionHandle` | 公开 | class | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1123` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1123） |
| `torch.distributed.fsdp.MixedPrecisionPolicy` | 公开 | class | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L15` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L15） |
| `torch.distributed.fsdp.OffloadPolicy` | 公开 | class | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L231` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L231） |
| `torch.distributed.fsdp.ShardedOptimStateDictConfig` | 公开 | class | `torch/distributed/fsdp/api.py:L394` | FSDP1 API，显式支持 DeviceMesh 与 DTensor 格式 Sharded StateDict（torch/distributed/fsdp/api.py:L394） |
| `torch.distributed.fsdp.ShardedStateDictConfig` | 公开 | class | `torch/distributed/fsdp/api.py:L340` | FSDP1 API，显式支持 DeviceMesh 与 DTensor 格式 Sharded StateDict（torch/distributed/fsdp/api.py:L340） |
| `torch.distributed.fsdp.UnshardHandle` | 公开 | class | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1154` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1154） |
| `torch.distributed.fsdp.fully_shard` | 公开 | function | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L100` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fully_shard.py:L100） |
| `torch.distributed.fsdp.register_fsdp_forward_method` | 公开 | function | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1179` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1179） |
| `torch.distributed.fsdp.share_comm_ctx` | 公开 | function | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1217` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1217） |

#### 分布式检查点 DCP（`torch.distributed.checkpoint`）（22 个）

| API | 可见性 | 类型 | 源码位置 | DTensor 涉及方式 |
|---|---|---|---|---|
| `torch.distributed.checkpoint.CheckpointableTensor` | 公开 | class | `torch/distributed/checkpoint/protocol.py:L14` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/protocol.py:L14） |
| `torch.distributed.checkpoint.DefaultLoadPlanner` | 公开 | class | `torch/distributed/checkpoint/default_planner.py:L292` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/default_planner.py:L292） |
| `torch.distributed.checkpoint.DefaultSavePlanner` | 公开 | class | `torch/distributed/checkpoint/default_planner.py:L71` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/default_planner.py:L71） |
| `torch.distributed.checkpoint.default_planner.create_default_local_load_plan` | 公开 | function | `torch/distributed/checkpoint/default_planner.py:L478` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/default_planner.py:L478） |
| `torch.distributed.checkpoint.default_planner.create_default_local_save_plan` | 公开 | function | `torch/distributed/checkpoint/default_planner.py:L537` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/default_planner.py:L537） |
| `torch.distributed.checkpoint.format_utils.dcp_to_torch_save` | 公开 | function | `torch/distributed/checkpoint/format_utils.py:L208` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/format_utils.py:L208） |
| `torch.distributed.checkpoint.format_utils.torch_save_to_dcp` | 公开 | function | `torch/distributed/checkpoint/format_utils.py:L233` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/format_utils.py:L233） |
| `torch.distributed.checkpoint.optimizer.load_sharded_optimizer_state_dict` | 公开 | function | `torch/distributed/checkpoint/optimizer.py:L218` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/optimizer.py:L218） |
| `torch.distributed.checkpoint.planner_helpers.create_read_items_for_chunk_list` | 公开 | function | `torch/distributed/checkpoint/planner_helpers.py:L281` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/planner_helpers.py:L281） |
| `torch.distributed.checkpoint.state_dict.StateDictOptions` | 公开 | class | `torch/distributed/checkpoint/state_dict.py:L94` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict.py:L94） |
| `torch.distributed.checkpoint.state_dict.get_model_state_dict` | 公开 | function | `torch/distributed/checkpoint/state_dict.py:L1189` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict.py:L1189） |
| `torch.distributed.checkpoint.state_dict.get_optimizer_state_dict` | 公开 | function | `torch/distributed/checkpoint/state_dict.py:L1226` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict.py:L1226） |
| `torch.distributed.checkpoint.state_dict.get_state_dict` | 公开 | function | `torch/distributed/checkpoint/state_dict.py:L1271` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict.py:L1271） |
| `torch.distributed.checkpoint.state_dict.set_model_state_dict` | 公开 | function | `torch/distributed/checkpoint/state_dict.py:L1399` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict.py:L1399） |
| `torch.distributed.checkpoint.state_dict.set_optimizer_state_dict` | 公开 | function | `torch/distributed/checkpoint/state_dict.py:L1438` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict.py:L1438） |
| `torch.distributed.checkpoint.state_dict.set_state_dict` | 公开 | function | `torch/distributed/checkpoint/state_dict.py:L1481` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict.py:L1481） |
| `torch.distributed.checkpoint.state_dict_loader.load` | 公开 | function | `torch/distributed/checkpoint/state_dict_loader.py:L60` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict_loader.py:L60） |
| `torch.distributed.checkpoint.state_dict_loader.load_state_dict` | 公开 | function | `torch/distributed/checkpoint/state_dict_loader.py:L36` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict_loader.py:L36） |
| `torch.distributed.checkpoint.state_dict_saver.async_save` | 公开 | function | `torch/distributed/checkpoint/state_dict_saver.py:L221` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict_saver.py:L221） |
| `torch.distributed.checkpoint.state_dict_saver.save` | 公开 | function | `torch/distributed/checkpoint/state_dict_saver.py:L89` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict_saver.py:L89） |
| `torch.distributed.checkpoint.state_dict_saver.save_state_dict` | 公开 | function | `torch/distributed/checkpoint/state_dict_saver.py:L64` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/state_dict_saver.py:L64） |
| `torch.distributed.checkpoint.utils.find_tensor_shard` | 公开 | function | `torch/distributed/checkpoint/utils.py:L350` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/utils.py:L350） |

#### 流水线并行（`torch.distributed.pipelining`，PyTorch 2.15 原生增强 DTensor 支持）（12 个）

| API | 可见性 | 类型 | 源码位置 | DTensor 涉及方式 |
|---|---|---|---|---|
| `torch.distributed.pipelining.microbatch.TensorChunkSpec` | 公开 | class | `torch/distributed/pipelining/microbatch.py:L60` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/microbatch.py:L60） |
| `torch.distributed.pipelining.microbatch.merge_chunks` | 公开 | function | `torch/distributed/pipelining/microbatch.py:L493` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/microbatch.py:L493） |
| `torch.distributed.pipelining.microbatch.split_args_kwargs_into_chunks` | 公开 | function | `torch/distributed/pipelining/microbatch.py:L378` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/microbatch.py:L378） |
| `torch.distributed.pipelining.schedules.Schedule1F1B` | 公开 | class | `torch/distributed/pipelining/schedules.py:L1415` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/schedules.py:L1415） |
| `torch.distributed.pipelining.schedules.ScheduleDualPipeV` | 公开 | class | `torch/distributed/pipelining/schedules.py:L4626` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/schedules.py:L4626） |
| `torch.distributed.pipelining.schedules.ScheduleGPipe` | 公开 | class | `torch/distributed/pipelining/schedules.py:L1281` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/schedules.py:L1281） |
| `torch.distributed.pipelining.schedules.ScheduleInterleaved1F1B` | 公开 | class | `torch/distributed/pipelining/schedules.py:L4048` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/schedules.py:L4048） |
| `torch.distributed.pipelining.schedules.ScheduleInterleavedZeroBubble` | 公开 | class | `torch/distributed/pipelining/schedules.py:L4192` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/schedules.py:L4192） |
| `torch.distributed.pipelining.schedules.ScheduleLoopedBFS` | 公开 | class | `torch/distributed/pipelining/schedules.py:L3797` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/schedules.py:L3797） |
| `torch.distributed.pipelining.schedules.ScheduleZBVZeroBubble` | 公开 | class | `torch/distributed/pipelining/schedules.py:L4408` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/schedules.py:L4408） |
| `torch.distributed.pipelining.stage.PipelineStage` | 公开 | class | `torch/distributed/pipelining/stage.py:L1885` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/stage.py:L1885） |
| `torch.distributed.pipelining.stage.build_stage` | 公开 | function | `torch/distributed/pipelining/stage.py:L1855` | 2.15 流水线并行 API，显式支持 DTensor 激活收发、元数据重建与保分片 microbatch 切分（torch/distributed/pipelining/stage.py:L1855） |

#### Composable 并行与 StateDict 工具（`_composable`、`_state_dict_utils`）（11 个）

| API | 可见性 | 类型 | 源码位置 | DTensor 涉及方式 |
|---|---|---|---|---|
| `torch.distributed._composable.replicate` | 半公开 | function | `torch/distributed/_composable/replicate.py:L182` | Composable Replicate（DDP/FSDP2 风格），支持 DeviceMesh 及 DTensor 本地化处理（torch/distributed/_composable/replicate.py:L182） |
| `torch.distributed._composable.replicate.DDP` | 半公开 | class | `torch/distributed/_composable/replicate.py:L155` | Composable Replicate（DDP/FSDP2 风格），支持 DeviceMesh 及 DTensor 本地化处理（torch/distributed/_composable/replicate.py:L155） |
| `torch.distributed._composable.replicate_with_fsdp.ReplicateModule` | 半公开 | class | `torch/distributed/_composable/replicate_with_fsdp.py:L181` | Composable Replicate（DDP/FSDP2 风格），支持 DeviceMesh 及 DTensor 本地化处理（torch/distributed/_composable/replicate_with_fsdp.py:L181） |
| `torch.distributed._composable.replicate_with_fsdp.is_composable_with_replicate` | 半公开 | function | `torch/distributed/_composable/replicate_with_fsdp.py:L187` | Composable Replicate（DDP/FSDP2 风格），支持 DeviceMesh 及 DTensor 本地化处理（torch/distributed/_composable/replicate_with_fsdp.py:L187） |
| `torch.distributed._composable.replicate_with_fsdp.replicate` | 半公开 | function | `torch/distributed/_composable/replicate_with_fsdp.py:L109` | Composable Replicate（DDP/FSDP2 风格），支持 DeviceMesh 及 DTensor 本地化处理（torch/distributed/_composable/replicate_with_fsdp.py:L109） |
| `torch.distributed._state_dict_utils._broadcast_state_dict` | 半公开 | function | `torch/distributed/_state_dict_utils.py:L640` | 分布式 StateDict 工具函数，显式分支处理 DTensor 广播/聚合/分发（torch/distributed/_state_dict_utils.py:L640） |
| `torch.distributed._state_dict_utils._copy_state_dict` | 半公开 | function | `torch/distributed/_state_dict_utils.py:L342` | 分布式 StateDict 工具函数，显式分支处理 DTensor 广播/聚合/分发（torch/distributed/_state_dict_utils.py:L342） |
| `torch.distributed._state_dict_utils._create_cpu_state_dict` | 半公开 | function | `torch/distributed/_state_dict_utils.py:L392` | 分布式 StateDict 工具函数，显式分支处理 DTensor 广播/聚合/分发（torch/distributed/_state_dict_utils.py:L392） |
| `torch.distributed._state_dict_utils._distribute_tensors` | 半公开 | function | `torch/distributed/_state_dict_utils.py:L598` | 分布式 StateDict 工具函数，显式分支处理 DTensor 广播/聚合/分发（torch/distributed/_state_dict_utils.py:L598） |
| `torch.distributed._state_dict_utils._gather_state_dict` | 半公开 | function | `torch/distributed/_state_dict_utils.py:L213` | 分布式 StateDict 工具函数，显式分支处理 DTensor 广播/聚合/分发（torch/distributed/_state_dict_utils.py:L213） |
| `torch.distributed._state_dict_utils._offload_state_dict_to_cpu` | 半公开 | function | `torch/distributed/_state_dict_utils.py:L301` | 分布式 StateDict 工具函数，显式分支处理 DTensor 广播/聚合/分发（torch/distributed/_state_dict_utils.py:L301） |

### 2.3 L3-显式适配 DTensor 的工具与底层通信 API（共 65 个）

#### `torch.utils` 下直接涉及 DTensor 的 API

| API | 可见性 | 类型 | 源码位置 | DTensor 涉及方式 |
|---|---|---|---|---|
| `torch.utils._debug_mode.DebugMode` | 半公开 | class | `torch/utils/_debug_mode/_mode.py:L206` | DebugMode 源码显式检测 DTensor/DTensorSpec/LocalTensor 并记录 redistribute（torch/utils/_debug_mode/_mode.py:L206） |
| `torch.utils._debug_mode.get_active_debug_mode` | 半公开 | function | `torch/utils/_debug_mode/_mode.py:L1112` | DebugMode 源码显式检测 DTensor/DTensorSpec/LocalTensor 并记录 redistribute（torch/utils/_debug_mode/_mode.py:L1112） |
| `torch.utils._debug_mode.hash_tensor_fn` | 半公开 | function | `torch/utils/_debug_mode/_utils.py:L152` | DebugMode 源码显式检测 DTensor/DTensorSpec/LocalTensor 并记录 redistribute（torch/utils/_debug_mode/_utils.py:L152） |
| `torch.utils._foreach_utils._foreach_supported_types` | 半公开 | constant | `torch/utils/_foreach_utils.py:L28` | `torch.distributed.tensor` 导入时将 DTensor 显式注册至 `_foreach_supported_types`（torch/distributed/tensor/__init__.py:L81） |
| `torch.utils._foreach_utils._group_tensors_by_device_and_dtype` | 半公开 | function | `torch/utils/_foreach_utils.py:L43` | `torch.distributed.tensor` 导入时将 DTensor 显式注册至 `_foreach_supported_types`（torch/distributed/tensor/__init__.py:L81） |

#### `torch.distributed._tools` 下显式适配 DTensor 的分析工具

| API | 可见性 | 类型 | 源码位置 | DTensor 涉及方式 |
|---|---|---|---|---|
| `torch.distributed._tools.FSDPMemTracker` | 半公开 | class | `torch/distributed/_tools/fsdp2_mem_tracker.py:L122` | 分布式显存分析工具，源码显式识别 DTensor 并跳过 DTensor sharding propagation 调度（torch/distributed/_tools/fsdp2_mem_tracker.py:L122） |
| `torch.distributed._tools.MemTracker` | 半公开 | class | `torch/distributed/_tools/mem_tracker.py:L324` | 分布式显存分析工具，源码显式识别 DTensor 并跳过 DTensor sharding propagation 调度（torch/distributed/_tools/mem_tracker.py:L324） |
| `torch.distributed._tools.RuntimeEstimator` | 半公开 | class | `torch/distributed/_tools/runtime_estimator.py:L28` | 分布式显存分析工具，源码显式识别 DTensor 并跳过 DTensor sharding propagation 调度（torch/distributed/_tools/runtime_estimator.py:L28） |

#### `torch.distributed._functional_collectives`（DTensor 底层函数式集合通信，共 57 个）

> `torch.distributed._functional_collectives` 显式接受 `DeviceMesh` 与 `(DeviceMesh, dim)` 参数，同时是 `DTensor._redistribute` 的核心可微通信后端。核心入口包括：`all_reduce`、`all_reduce_coalesced`、`all_gather_tensor`、`all_gather_tensor_autograd`、`all_gather_tensor_coalesced`、`reduce_scatter_tensor`、`reduce_scatter_tensor_autograd`、`reduce_scatter_tensor_coalesced`、`all_to_all_single`、`all_to_all_single_autograd`、`permute_tensor`、`wait_tensor`、`AsyncCollectiveTensor` 等（完整 57 项见第 3.2 节与随附 CSV）。

### 2.4 L4-机制协同 API（`torch.utils` 与 `torch.autograd`，共 18 个）及 C++ Autograd 快速路径说明

> **核心结论（`torch.utils` 与 `torch.autograd` 的 DTensor 边界）**：

> 1. **`torch.utils` 公开 API**（444 个）源码中 **0 个**存在直接 `DTensor` 专有代码；直接操作 `DTensor`/`DTensorSpec` 的均位于半公开模块 **`torch.utils._debug_mode`**（`DebugMode`、`get_active_debug_mode`、`hash_tensor_fn`）与 **`torch.utils._foreach_utils`**（`_foreach_supported_types` 被 `torch.distributed.tensor` 导入时追加 `DTensor`）。
> 2. **`torch.autograd` 公开 Python API**（70 个）源码中 **0 个**存在直接 `DTensor` 专有代码；`DTensor` 作为 `torch.Tensor` 子类，通过 `__torch_dispatch__` 和自定义 `torch.autograd.Function`（`_ToTorchTensor`/`_FromTorchTensor`/`Redistribute`/`NestedRedistribute`）透明接入 `torch.autograd.backward` / `torch.autograd.grad`。
> 3. **C++ `torch/csrc/autograd/python_variable.cpp`（PyTorch 2.15 重要细节）**：底层 C++ 实现了 DTensor 快速路径构造与分发（`_dtensor__new__`、`dispatchDTensorOp`、`_DTensor_OpSchema_post_init`、`_DTensor_OpSchema_recompute_comparison_key`、`_DTensor_compute_global_tensor_info`、`_get_DTensor_sharding_propagator_cache_stats`、`_clear_DTensor_sharding_propagator_cache`、`_reinit_DTensor_dispatch_logger`），挂载于 `torch._C`，不属于 `torch.autograd.*` 公开命名空间，但直接服务于 `torch.distributed.tensor` 性能与缓存调试。

| API | 命名空间 | 可见性 | 类型 | 协同方式（源码验证） |
|---|---|---|---|---|
| `torch.autograd.Function` | `torch.autograd` | 公开 | class | 机制协同：DTensor 的 _ToTorchTensor/_FromTorchTensor/Redistribute/NestedRedistribute 及 FSDP2 反向钩子均继承此类 |
| `torch.autograd.backward` | `torch.autograd` | 公开 | function | 机制协同：透明支持对 DTensor 触发反向传播，并被 pipelining 用于 DTensor stage 反向 |
| `torch.autograd.grad` | `torch.autograd` | 公开 | function | 机制协同：透明支持对 DTensor 求导（经 __torch_dispatch__ + Redistribute 反向），并被 pipelining 用于 DTensor 激活反向 |
| `torch.autograd.graph.register_multi_grad_hook` | `torch.autograd` | 公开 | function | 机制协同：被 `torch.distributed.tensor.debug.CommDebugMode` 与 FSDP2 用于反向梯度钩子追踪 |
| `torch.autograd.graph.saved_tensors_hooks` | `torch.autograd` | 公开 | class | 机制协同：被 `torch.distributed.tensor.parallel.input_reshard` 直接用于 TP 输入保存与重分片 |
| `torch.utils.swap_tensors` | `torch.utils` | 公开 | function | 机制协同：被 FSDP2 `_fsdp_init.py` 直接调用，用于将模块参数原地 swap 为设备/DTensor 分片参数 |
| `torch.utils.checkpoint.checkpoint` | `torch.utils` | 公开 | function | 机制协同：通过 preserve_rng_state/fork_rng 与 DTensor OffsetBasedRNGTracker 协同，是 FSDP2/DTensor 激活重计算核心入口 |
| `torch.utils.checkpoint.checkpoint_sequential` | `torch.utils` | 公开 | function | 机制协同：内部调用 checkpoint，与 DTensor/FSDP2 激活重计算协同 |
| `torch.utils.checkpoint.create_selective_checkpoint_contexts` | `torch.utils` | 公开 | function | 机制协同：选择性激活重计算（SAC）策略构造器，广泛与 FSDP2/DTensor/TP 组合使用 |
| `torch.utils.hooks.RemovableHandle` | `torch.utils` | 公开 | class | 机制协同：被 FSDP2 `_fsdp_param_group.py` 等用于管理前反向 hook |
| `torch.utils._python_dispatch.TorchDispatchMode` | `torch.utils` | 半公开 | class | 机制协同：DTensor 分发、_CaptureAtenOp、CommDebugMode、DebugMode 及 FSDP2 内存追踪均基于 TorchDispatchMode |
| `torch.utils._python_dispatch.is_traceable_wrapper_subclass` | `torch.utils` | 半公开 | function | 机制协同：FSDP2 `_fsdp_init.py` 用于识别 DTensor 等可追踪包装子类 |
| `torch.utils._python_dispatch.return_and_correct_aliasing` | `torch.utils` | 半公开 | function | 机制协同：DTensor `_dispatch.py` 直接调用该函数维护张量别名语义 |
| `torch.utils._pytree.register_pytree_node` | `torch.utils` | 半公开 | function | 机制协同：用于支持 DTensor/DTensorSpec 在 torch.export / pytree 中的序列化与遍历 |
| `torch.utils._pytree.tree_flatten` | `torch.utils` | 半公开 | function | 机制协同：DTensor `CommDebugMode`/CP/pipelining 用于展平含 DTensor 的嵌套结构 |
| `torch.utils._pytree.tree_map` | `torch.utils` | 半公开 | function | 机制协同：DTensor `_api.py`/`_dispatch.py`/`_sharding_prop.py`/`_op_schema.py` 全链路高频调用 |
| `torch.utils._pytree.tree_map_only` | `torch.utils` | 半公开 | function | 机制协同：DTensor `_decompositions.py`/DCP `state_dict.py`/FSDP2 `_optim_utils.py` 高频调用 |
| `torch.utils._pytree.tree_unflatten` | `torch.utils` | 半公开 | function | 机制协同：DTensor CP/pipelining 用于重构含 DTensor 的嵌套输出 |

---

## 3. 分布式类全量 API 清单（`torch.distributed.*`）

### 3.1 公开 API 子模块概览（共 553 个公开 API）

| 子模块 | API 数 | 官方文档收录 | 涉及 DTensor (L1-L3) | 机制协同 (L4) |
|---|---:|---:|---:|---:|
| `torch.distributed` | 100 | 65 | 0 | 0 |
| `torch.distributed.algorithms` | 26 | 21 | 0 | 0 |
| `torch.distributed.argparse_util` | 2 | 0 | 0 | 0 |
| `torch.distributed.autograd` | 5 | 1 | 0 | 0 |
| `torch.distributed.checkpoint` | 72 | 51 | 22 | 0 |
| `torch.distributed.collective_utils` | 4 | 1 | 0 | 0 |
| `torch.distributed.config` | 3 | 0 | 0 | 0 |
| `torch.distributed.constants` | 1 | 0 | 0 | 0 |
| `torch.distributed.debug` | 2 | 0 | 0 | 0 |
| `torch.distributed.device_mesh` | 2 | 2 | 2 | 0 |
| `torch.distributed.distributed_c10d` | 7 | 7 | 0 | 0 |
| `torch.distributed.elastic` | 132 | 73 | 0 | 0 |
| `torch.distributed.flight_recorder` | 38 | 0 | 0 | 0 |
| `torch.distributed.fsdp` | 35 | 30 | 13 | 0 |
| `torch.distributed.launch` | 3 | 3 | 0 | 0 |
| `torch.distributed.launcher` | 3 | 1 | 0 | 0 |
| `torch.distributed.nn` | 14 | 1 | 0 | 0 |
| `torch.distributed.optim` | 8 | 1 | 0 | 0 |
| `torch.distributed.pipelining` | 22 | 22 | 12 | 0 |
| `torch.distributed.rendezvous` | 1 | 1 | 0 | 0 |
| `torch.distributed.rpc` | 31 | 7 | 0 | 0 |
| `torch.distributed.run` | 10 | 7 | 0 | 0 |
| `torch.distributed.tensor` | 32 | 30 | 32 | 0 |

### 3.2 公开 API 完整明细

#### `torch.distributed` （共 100 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.AllToAllOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L214` |  |
| `torch.distributed.AllreduceCoalescedOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L180` |  |
| `torch.distributed.AllreduceOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L174` |  |
| `torch.distributed.Backend` | class | 是 | 否 | `torch/distributed/distributed_c10d.py:L558` | An enum-like class for backends. |
| `torch.distributed.BackendConfig` | class | 否 | 否 | `torch/distributed/distributed_c10d.py:L1047` | Backend configuration class. |
| `torch.distributed.BarrierOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L208` |  |
| `torch.distributed.BroadcastOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L168` |  |
| `torch.distributed.BuiltinCommHookType` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L22` |  |
| `torch.distributed.DebugLevel` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L115` |  |
| `torch.distributed.DistBackendError` | exception | 是 | 否 | `torch/distributed/__init__.py:L66` |  |
| `torch.distributed.DistError` | exception | 是 | 否 | `torch/distributed/__init__.py:L65` |  |
| `torch.distributed.DistNetworkError` | exception | 是 | 否 | `torch/distributed/__init__.py:L67` |  |
| `torch.distributed.DistStoreError` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L1` |  |
| `torch.distributed.FileStore` | class | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L331` |  |
| `torch.distributed.GatherOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L193` |  |
| `torch.distributed.GradBucket` | class | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L34` |  |
| `torch.distributed.GroupMember` | class | 否 | 否 | `torch/distributed/distributed_c10d.py:L1546` | Group member class. |
| `torch.distributed.HashStore` | class | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L334` |  |
| `torch.distributed.Logger` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L91` |  |
| `torch.distributed.P2POp` | class | 是 | 否 | `torch/distributed/distributed_c10d.py:L1265` | A class to build point-to-point operations for ``batch_isend_irecv``. |
| `torch.distributed.PrefixStore` | class | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L358` |  |
| `torch.distributed.ProcessGroup` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L482` |  |
| `torch.distributed.ProcessGroupGloo` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L874` |  |
| `torch.distributed.ProcessGroupMPI` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L966` |  |
| `torch.distributed.ProcessGroupNCCL` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L912` |  |
| `torch.distributed.ProcessGroupNCCL2` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L1186` |  |
| `torch.distributed.ProcessGroupNCCLLazy` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L1201` |  |
| `torch.distributed.ProcessGroupUCC` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L957` |  |
| `torch.distributed.ProcessGroupXCCL` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L1161` |  |
| `torch.distributed.QueueEmptyError` | exception | 否 | 否 | `torch/distributed/__init__.py:L69` |  |
| `torch.distributed.ReduceOp` | class | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L124` |  |
| `torch.distributed.ReduceOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L182` |  |
| `torch.distributed.ReduceScatterOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L203` |  |
| `torch.distributed.Reducer` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L42` |  |
| `torch.distributed.ScatterOptions` | class | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L198` |  |
| `torch.distributed.Store` | class | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L306` |  |
| `torch.distributed.TCPStore` | class | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L340` |  |
| `torch.distributed.Work` | class | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L393` |  |
| `torch.distributed.all_gather` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L5213` | Gathers tensors from the whole group in a list. |
| `torch.distributed.all_gather_coalesced` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L5494` | Gathers input tensors from the whole group in a list in a coalesced manner. |
| `torch.distributed.all_gather_into_tensor` | function | 否 | 否 | `torch/distributed/distributed_c10d.py:L5436` | Gather tensors from all ranks and put them in a single output tensor. |
| `torch.distributed.all_gather_object` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L4390` | Gathers picklable objects from the whole group into a list. |
| `torch.distributed.all_gather_single` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L5321` | Gather tensors from all ranks and put them in a single output tensor. |
| `torch.distributed.all_reduce` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L4080` | Reduces the tensor data across all machines in a way that all get the final result. |
| `torch.distributed.all_reduce_coalesced` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L4193` | WARNING: at this time individual shape checking is not implemented across nodes. |
| `torch.distributed.all_to_all` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L6380` | Scatters list of input tensors to all processes in a group and return gathered list of tensors in output list. |
| `torch.distributed.all_to_all_single` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L6230` | Split input tensor and then scatter the split list to all processes in a group. |
| `torch.distributed.barrier` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L6542` | Synchronize all processes. |
| `torch.distributed.batch_isend_irecv` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3892` | Send or Receive a batch of tensors asynchronously and return a list of requests. |
| `torch.distributed.breakpoint` | function | 是 | 否 | `torch/distributed/__init__.py:L122` | Set a breakpoint, but only on a single rank. All other ranks will wait for you to be |
| `torch.distributed.broadcast` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3990` | Broadcasts the tensor to the whole group. |
| `torch.distributed.broadcast_object_list` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L4909` | Broadcasts picklable objects in ``object_list`` to the whole group. |
| `torch.distributed.default_pg_timeout` | constant | 否 | 否 | `torch/distributed/constants.py:L12` |  |
| `torch.distributed.gather` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L5614` | Gathers a list of tensors in a single process. |
| `torch.distributed.gather_into_tensor` | function | 否 | 否 | `torch/distributed/distributed_c10d.py:L5827` | Gather the input tensor from all ranks into a single output tensor on ``dst``. |
| `torch.distributed.gather_object` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L4491` | Gathers picklable objects from the whole group in a single process. |
| `torch.distributed.gather_single` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L5719` | Gather the input tensor from all ranks into a single output tensor on ``dst``. |
| `torch.distributed.get_backend` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2194` | Return the backend of the given process group. |
| `torch.distributed.get_backend_config` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2174` | Return the backend configuration of the given process group. |
| `torch.distributed.get_backend_impl` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2220` | get_backend_impl(group=None, device=None) -> torch._C._distributed_c10d.Backend |
| `torch.distributed.get_debug_level` | function | 是 | 否 | `torch/_C/_distributed_c10d.pyi:L120` |  |
| `torch.distributed.get_default_backend_for_device` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2278` | Return the default backend for the given device. |
| `torch.distributed.get_global_rank` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L1857` | Translate a group rank into a global rank. |
| `torch.distributed.get_group_rank` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L1829` | Translate a global rank into a group rank. |
| `torch.distributed.get_node_local_rank` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2346` | Return the local rank of the current process relative to the node. |
| `torch.distributed.get_pg_count` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2338` | Return the number of process groups. |
| `torch.distributed.get_process_group_ranks` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L1895` | Get all ranks associated with ``group``. |
| `torch.distributed.get_rank` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3450` | Return the rank of the current process in the provided ``group``, default otherwise. |
| `torch.distributed.get_world_size` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3477` | Return the number of processes in the current process group. |
| `torch.distributed.group` | class | 否 | 否 | `torch/distributed/distributed_c10d.py:L1542` | Group class. Placeholder. |
| `torch.distributed.init_process_group` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2455` | Initialize the default distributed process group. |
| `torch.distributed.irecv` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3553` | Receives a tensor asynchronously. |
| `torch.distributed.is_available` | function | 是 | 否 | `torch/distributed/__init__.py:L18` | Return ``True`` if the distributed package is available. |
| `torch.distributed.is_gloo_available` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2064` | Check if the Gloo backend is available. |
| `torch.distributed.is_initialized` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2117` | Check if the default process group has been initialized. |
| `torch.distributed.is_mpi_available` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2054` | Check if the MPI backend is available. |
| `torch.distributed.is_nccl_available` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2059` | Check if the NCCL backend is available. |
| `torch.distributed.is_torchelastic_launched` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2122` | Check whether this process was launched with ``torch.distributed.elastic`` (aka torchelastic). |
| `torch.distributed.isend` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3496` | Send a tensor asynchronously. |
| `torch.distributed.monitored_barrier` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L6619` | Synchronize processes similar to ``torch.distributed.barrier``, but consider a configurable timeout. |
| `torch.distributed.new_group` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L7046` | Create a new distributed group. |
| `torch.distributed.new_subgroups` | function | 否 | 否 | `torch/distributed/distributed_c10d.py:L7322` | Create subgroups of equal size. |
| `torch.distributed.new_subgroups_by_enumeration` | function | 否 | 否 | `torch/distributed/distributed_c10d.py:L7434` | Create subgroups by dividing the global world. |
| `torch.distributed.recv` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3655` | Receives a tensor synchronously. |
| `torch.distributed.recv_object_list` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L4759` | Receives picklable objects in ``object_list`` synchronously. |
| `torch.distributed.reduce` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L4272` | Reduces the tensor data across all machines. |
| `torch.distributed.reduce_op` | constant | 是 | 否 | `torch/distributed/distributed_c10d.py:L1262` |  |
| `torch.distributed.reduce_scatter` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L5986` | Reduces, then scatters a list of tensors to all processes in a group. |
| `torch.distributed.reduce_scatter_single` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L6069` | Reduces, then scatters a tensor to all ranks in a group. |
| `torch.distributed.reduce_scatter_tensor` | function | 否 | 否 | `torch/distributed/distributed_c10d.py:L6177` | Reduces, then scatters a tensor to all ranks in a group. |
| `torch.distributed.rendezvous` | function | 否 | 否 | `torch/distributed/rendezvous.py:L104` |  |
| `torch.distributed.scatter` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L5846` | Scatters a list of tensors to all processes in a group. |
| `torch.distributed.scatter_object_list` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L5052` | Scatters picklable objects in ``scatter_object_input_list`` to the whole group. |
| `torch.distributed.send` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3611` | Send a tensor synchronously. |
| `torch.distributed.send_object_list` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L4632` | Sends picklable objects in ``object_list`` synchronously. |
| `torch.distributed.set_debug_level` | function | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L121` |  |
| `torch.distributed.set_debug_level_from_env` | function | 否 | 否 | `torch/_C/_distributed_c10d.pyi:L122` |  |
| `torch.distributed.set_timeout` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2396` | Set the default timeout for all future operations on a process group. |
| `torch.distributed.split_group` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L6783` | Create a new process group split from the given parent process group. |
| `torch.distributed.supports_complex` | function | 否 | 否 | `torch/distributed/distributed_c10d.py:L544` | Return true if reduce ops is supported. False otherwise. |

#### `torch.distributed.algorithms` （共 26 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.algorithms.Join` | class | 是 | 否 | `torch/distributed/algorithms/join.py:L104` | This class defines the generic join context manager, which allows custom hooks to be called after a process joins. |
| `torch.distributed.algorithms.JoinHook` | class | 是 | 否 | `torch/distributed/algorithms/join.py:L14` | This defines a join hook, which provides two entry points in the join context manager. |
| `torch.distributed.algorithms.Joinable` | class | 是 | 否 | `torch/distributed/algorithms/join.py:L44` | This defines an abstract base class for joinable classes. |
| `torch.distributed.algorithms.ddp_comm_hooks.DDPCommHookType` | enum | 否 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/__init__.py:L59` | Enumerate ``ddp_comm_hooks`` and ``ddp_comm_hook_wrapper`` communication hook types. |
| `torch.distributed.algorithms.ddp_comm_hooks.ddp_zero_hook.hook_with_zero_step` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/ddp_zero_hook.py:L183` | Modify ``hook`` to overlap :class:`ZeroRedundancyOptimizer` optimizer step with :class:`DistributedDataParallel` backward pass. |
| `torch.distributed.algorithms.ddp_comm_hooks.ddp_zero_hook.hook_with_zero_step_interleaved` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/ddp_zero_hook.py:L344` | Modify ``hook`` to overlap :class:`ZeroRedundancyOptimizer` optimizer step with :class:`DistributedDataParallel` backward pass |
| `torch.distributed.algorithms.ddp_comm_hooks.debugging_hooks.noop_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/debugging_hooks.py:L10` | Return a future that wraps the input, so it is a no-op that does not incur any communication overheads. |
| `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.allreduce_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py:L35` | Call ``allreduce`` using ``GradBucket`` tensors. |
| `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.bf16_compress_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py:L116` | Warning: This API is experimental, and it requires NCCL version later than 2.9.6. |
| `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.bf16_compress_wrapper` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py:L175` | Warning: This API is experimental, and it requires NCCL version later than 2.9.6. |
| `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.fp16_compress_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py:L96` | Compress by casting ``GradBucket`` to ``torch.float16`` divided by process group size. |
| `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.fp16_compress_wrapper` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/default_hooks.py:L137` | Cast input tensor to ``torch.float16``, cast result of hook back to input dtype. |
| `torch.distributed.algorithms.ddp_comm_hooks.post_localSGD_hook.PostLocalSGDState` | class | 否 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/post_localSGD_hook.py:L13` | Store state for all-reducing gradients globally until given step, then locally after. |
| `torch.distributed.algorithms.ddp_comm_hooks.post_localSGD_hook.post_localSGD_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/post_localSGD_hook.py:L69` | Run post-localSGD algorithm. |
| `torch.distributed.algorithms.ddp_comm_hooks.powerSGD_hook.PowerSGDState` | class | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/powerSGD_hook.py:L122` | Store both the algorithm's hyperparameters and internal state for all gradients during training. |
| `torch.distributed.algorithms.ddp_comm_hooks.powerSGD_hook.batched_powerSGD_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/powerSGD_hook.py:L655` | Implement simplified PowerSGD algorithm. |
| `torch.distributed.algorithms.ddp_comm_hooks.powerSGD_hook.powerSGD_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/powerSGD_hook.py:L340` | Implement PowerSGD algorithm. |
| `torch.distributed.algorithms.ddp_comm_hooks.quantization_hooks.quantization_perchannel_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/quantization_hooks.py:L125` | Apply``torch.quantize_per_channel`` logic to DDP using ``allgather`` protocol. |
| `torch.distributed.algorithms.ddp_comm_hooks.quantization_hooks.quantization_pertensor_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/quantization_hooks.py:L46` | Apply ``torch.quantize_per_tensor`` logic to DDP using ``allgather`` protocol. |
| `torch.distributed.algorithms.ddp_comm_hooks.register_ddp_comm_hook` | function | 是 | 否 | `torch/distributed/algorithms/ddp_comm_hooks/__init__.py:L127` | Register ``ddp_comm_hooks`` to DDP model. |
| `torch.distributed.algorithms.model_averaging.averagers.ModelAverager` | class | 否 | 否 | `torch/distributed/algorithms/model_averaging/averagers.py:L15` | Base class for all model averagers. |
| `torch.distributed.algorithms.model_averaging.averagers.PeriodicModelAverager` | class | 否 | 否 | `torch/distributed/algorithms/model_averaging/averagers.py:L36` | Averages parameters periodically after the warm-up stage. |
| `torch.distributed.algorithms.model_averaging.hierarchical_model_averager.HierarchicalModelAverager` | class | 否 | 否 | `torch/distributed/algorithms/model_averaging/hierarchical_model_averager.py:L17` | Runs hierarchical model averaging (`hierarchical SGD <https://arxiv.org/pdf/2010.12998.pdf>`_). |
| `torch.distributed.algorithms.model_averaging.utils.average_parameters` | function | 是 | 否 | `torch/distributed/algorithms/model_averaging/utils.py:L21` | Averages all the given parameters. |
| `torch.distributed.algorithms.model_averaging.utils.average_parameters_or_parameter_groups` | function | 是 | 否 | `torch/distributed/algorithms/model_averaging/utils.py:L81` | Averages parameters of a model or parameter groups of an optimizer. |
| `torch.distributed.algorithms.model_averaging.utils.get_params_to_average` | function | 是 | 否 | `torch/distributed/algorithms/model_averaging/utils.py:L52` | Return a list of parameters that need to average. |

#### `torch.distributed.argparse_util` （共 2 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.argparse_util.check_env` | class | 否 | 否 | `torch/distributed/argparse_util.py:L61` | Check whether the env var ``PET_{dest}`` exists before defaulting to the given ``default`` value. |
| `torch.distributed.argparse_util.env` | class | 否 | 否 | `torch/distributed/argparse_util.py:L13` | Get argument values from ``PET_{dest}`` before defaulting to the given ``default`` value. |

#### `torch.distributed.autograd` （共 5 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.autograd.DistAutogradContext` | class | 否 | 否 | `torch/_C/_distributed_autograd.pyi:L7` |  |
| `torch.distributed.autograd.backward` | function | 否 | 否 | `torch/_C/_distributed_autograd.pyi:L21` |  |
| `torch.distributed.autograd.context` | class | 否 | 否 | `torch/distributed/autograd/__init__.py:L37` | Context object to wrap forward and backward passes when using |
| `torch.distributed.autograd.get_gradients` | function | 否 | 否 | `torch/_C/_distributed_autograd.pyi:L26` |  |
| `torch.distributed.autograd.is_available` | function | 是 | 否 | `torch/distributed/autograd/__init__.py:L12` |  |

#### `torch.distributed.checkpoint` （共 72 个，含 DTensor 相关 22 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.checkpoint.BytesStorageMetadata` | class | 否 | 否 | `torch/distributed/checkpoint/metadata.py:L137` |  |
| `torch.distributed.checkpoint.CheckpointException` | exception | 否 | 否 | `torch/distributed/checkpoint/api.py:L30` | Exception raised if failure was detected as part of a checkpoint load or save. |
| `torch.distributed.checkpoint.CheckpointableTensor` | class | 否 | L2-深度集成 | `torch/distributed/checkpoint/protocol.py:L14` | Protocol fields for checkpointing a local tensor as global tensor shards. |
| `torch.distributed.checkpoint.ChunkStorageMetadata` | class | 否 | 否 | `torch/distributed/checkpoint/metadata.py:L24` | Each chunk is expected to have the same properties of the TensorStorageMetadata |
| `torch.distributed.checkpoint.DefaultLoadPlanner` | class | 是 | L2-深度集成 | `torch/distributed/checkpoint/default_planner.py:L292` | DefaultLoadPlanner that adds multiple features on top of LoadPlanner. |
| `torch.distributed.checkpoint.DefaultSavePlanner` | class | 是 | L2-深度集成 | `torch/distributed/checkpoint/default_planner.py:L71` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/default_planner.py:L71） |
| `torch.distributed.checkpoint.FileSystemReader` | class | 是 | 否 | `torch/distributed/checkpoint/filesystem.py:L845` |  |
| `torch.distributed.checkpoint.FileSystemWriter` | class | 是 | 否 | `torch/distributed/checkpoint/filesystem.py:L973` | Basic implementation of StorageWriter using file IO. |
| `torch.distributed.checkpoint.FsspecReader` | class | 否 | 否 | `torch/distributed/checkpoint/fsspec_filesystem.py:L163` |  |
| `torch.distributed.checkpoint.FsspecWriter` | class | 否 | 否 | `torch/distributed/checkpoint/fsspec_filesystem.py:L100` | Basic implementation of StorageWriter using fsspec. |
| `torch.distributed.checkpoint.HuggingFaceStorageReader` | class | 是 | 否 | `torch/distributed/checkpoint/hf_storage.py:L202` | A reader that reads a checkpoint in the huggingface safetensors format. |
| `torch.distributed.checkpoint.HuggingFaceStorageWriter` | class | 是 | 否 | `torch/distributed/checkpoint/hf_storage.py:L49` | A writer that writes to storage in the huggingface safetensors format. |
| `torch.distributed.checkpoint.LoadPlan` | class | 是 | 否 | `torch/distributed/checkpoint/planner.py:L115` |  |
| `torch.distributed.checkpoint.LoadPlanner` | class | 是 | 否 | `torch/distributed/checkpoint/planner.py:L304` | Abstract class defining the protocol used by load_state_dict to plan the load process. |
| `torch.distributed.checkpoint.Metadata` | class | 否 | 否 | `torch/distributed/checkpoint/metadata.py:L154` | This class represents the metadata of the checkpoint. |
| `torch.distributed.checkpoint.QuantizedHuggingFaceStorageReader` | class | 是 | 否 | `torch/distributed/checkpoint/quantized_hf_storage.py:L21` | Extension of HuggingFaceStorageReader that handles quantized tensors. |
| `torch.distributed.checkpoint.ReadItem` | class | 是 | 否 | `torch/distributed/checkpoint/planner.py:L86` |  |
| `torch.distributed.checkpoint.SavePlan` | class | 是 | 否 | `torch/distributed/checkpoint/planner.py:L105` |  |
| `torch.distributed.checkpoint.SavePlanner` | class | 是 | 否 | `torch/distributed/checkpoint/planner.py:L121` | Abstract class defining the protocol used by save_state_dict to plan the save process. |
| `torch.distributed.checkpoint.StorageReader` | class | 是 | 否 | `torch/distributed/checkpoint/storage.py:L168` | Interface used by ``load_state_dict`` to read from storage. |
| `torch.distributed.checkpoint.StorageWriter` | class | 是 | 否 | `torch/distributed/checkpoint/storage.py:L27` | Interface used by ``save_state_dict`` to write to storage. |
| `torch.distributed.checkpoint.default_planner.create_default_global_load_plan` | function | 是 | 否 | `torch/distributed/checkpoint/default_planner.py:L525` | Create global load plan used by DefaultLoadPlanner. |
| `torch.distributed.checkpoint.default_planner.create_default_global_save_plan` | function | 是 | 否 | `torch/distributed/checkpoint/default_planner.py:L564` | Create the global plan and metadata used by DefaultSavePlanner. |
| `torch.distributed.checkpoint.default_planner.create_default_local_load_plan` | function | 否 | L2-深度集成 | `torch/distributed/checkpoint/default_planner.py:L478` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/default_planner.py:L478） |
| `torch.distributed.checkpoint.default_planner.create_default_local_save_plan` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/default_planner.py:L537` | Create the ``SavePlan`` used by DefaultSavePlanner. |
| `torch.distributed.checkpoint.filesystem.FileSystem` | class | 是 | 否 | `torch/distributed/checkpoint/filesystem.py:L517` |  |
| `torch.distributed.checkpoint.filesystem.FileSystemBase` | class | 是 | 否 | `torch/distributed/checkpoint/filesystem.py:L485` |  |
| `torch.distributed.checkpoint.filesystem.SerializationFormat` | enum | 是 | 否 | `torch/distributed/checkpoint/filesystem.py:L92` |  |
| `torch.distributed.checkpoint.format_utils.BroadcastingTorchSaveReader` | class | 是 | 否 | `torch/distributed/checkpoint/format_utils.py:L39` | StorageReader for reading a Torch Save file. This reader will read the entire checkpoint |
| `torch.distributed.checkpoint.format_utils.DynamicMetaLoadPlanner` | class | 是 | 否 | `torch/distributed/checkpoint/format_utils.py:L162` | Extension of DefaultLoadPlanner, which creates a new Metadata object based on the passed in state dict, |
| `torch.distributed.checkpoint.format_utils.dcp_to_torch_save` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/format_utils.py:L208` | Given a directory containing a DCP checkpoint, this function will convert it into a |
| `torch.distributed.checkpoint.format_utils.torch_save_to_dcp` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/format_utils.py:L233` | Given the location of a torch save file, converts it into a DCP checkpoint. |
| `torch.distributed.checkpoint.logging_handlers.DCP_LOGGER_NAME` | constant | 否 | 否 | `torch/distributed/checkpoint/logging_handlers.py:L8` |  |
| `torch.distributed.checkpoint.metadata.MetadataIndex` | class | 否 | 否 | `torch/distributed/checkpoint/metadata.py:L170` | This class represents a lookup key for items in a state dict or Metadata. |
| `torch.distributed.checkpoint.metadata.StorageMeta` | class | 是 | 否 | `torch/distributed/checkpoint/metadata.py:L146` |  |
| `torch.distributed.checkpoint.metadata.TensorProperties` | class | 是 | 否 | `torch/distributed/checkpoint/metadata.py:L43` | Properties used to create :class:`Tensor` |
| `torch.distributed.checkpoint.metadata.TensorStorageMetadata` | class | 是 | 否 | `torch/distributed/checkpoint/metadata.py:L130` |  |
| `torch.distributed.checkpoint.optimizer.load_sharded_optimizer_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/optimizer.py:L218` | Load a state_dict in conjunction with FSDP sharded optimizer state. |
| `torch.distributed.checkpoint.planner.BytesIOWriteData` | class | 是 | 否 | `torch/distributed/checkpoint/planner.py:L46` |  |
| `torch.distributed.checkpoint.planner.LoadItemType` | enum | 否 | 否 | `torch/distributed/checkpoint/planner.py:L40` |  |
| `torch.distributed.checkpoint.planner.TensorWriteData` | class | 是 | 否 | `torch/distributed/checkpoint/planner.py:L51` |  |
| `torch.distributed.checkpoint.planner.WriteItem` | class | 是 | 否 | `torch/distributed/checkpoint/planner.py:L58` | Dataclass which holds information about what needs to be written to storage. |
| `torch.distributed.checkpoint.planner.WriteItemType` | enum | 否 | 否 | `torch/distributed/checkpoint/planner.py:L34` |  |
| `torch.distributed.checkpoint.planner_helpers.create_read_items_for_chunk_list` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/planner_helpers.py:L281` | Create a list of ``ReadItem`` based on the checkpoint and local chunks. |
| `torch.distributed.checkpoint.staging.AsyncStager` | class | 是 | 否 | `torch/distributed/checkpoint/staging.py:L40` | This protocol is meant to provide customization and extensibility for dcp.async_save, allowing users |
| `torch.distributed.checkpoint.staging.BlockingAsyncStager` | class | 是 | 否 | `torch/distributed/checkpoint/staging.py:L273` | An implementation of AsyncStager which stages the state_dict on CPU RAM and blocks until the copy is complete. |
| `torch.distributed.checkpoint.staging.DefaultStager` | class | 是 | 否 | `torch/distributed/checkpoint/staging.py:L133` | DefaultStager provides a full-featured staging implementation that combines |
| `torch.distributed.checkpoint.staging.StagingOptions` | class | 是 | 否 | `torch/distributed/checkpoint/staging.py:L106` | Configuration options for checkpoint staging behavior. |
| `torch.distributed.checkpoint.state_dict.DictValueType` | constant | 否 | 否 | `torch/distributed/checkpoint/state_dict.py:L74` |  |
| `torch.distributed.checkpoint.state_dict.FQNS_T` | constant | 否 | 否 | `torch/distributed/checkpoint/state_dict.py:L69` |  |
| `torch.distributed.checkpoint.state_dict.ListDictValueType` | constant | 否 | 否 | `torch/distributed/checkpoint/state_dict.py:L75` |  |
| `torch.distributed.checkpoint.state_dict.OptimizerStateType` | constant | 否 | 否 | `torch/distributed/checkpoint/state_dict.py:L76` |  |
| `torch.distributed.checkpoint.state_dict.StateDictOptions` | class | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict.py:L94` | This dataclass specifies how get_state_dict/set_state_dict will work. |
| `torch.distributed.checkpoint.state_dict.ValueType` | constant | 否 | 否 | `torch/distributed/checkpoint/state_dict.py:L71` |  |
| `torch.distributed.checkpoint.state_dict.get_model_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict.py:L1189` | Return the model state_dict of ``model``. |
| `torch.distributed.checkpoint.state_dict.get_optimizer_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict.py:L1226` | Return the combined state_dict for optimizers. |
| `torch.distributed.checkpoint.state_dict.get_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict.py:L1271` | Return the model state_dict and optimizers state_dict. |
| `torch.distributed.checkpoint.state_dict.set_model_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict.py:L1399` | Load the model state_dict. |
| `torch.distributed.checkpoint.state_dict.set_optimizer_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict.py:L1438` | Load the optimizers state_dict. |
| `torch.distributed.checkpoint.state_dict.set_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict.py:L1481` | Load the model state_dict and optimizers state_dict. |
| `torch.distributed.checkpoint.state_dict_loader.load` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict_loader.py:L60` | Load a checkpoint into a distributed state dict in SPMD style. |
| `torch.distributed.checkpoint.state_dict_loader.load_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict_loader.py:L36` | This method is deprecated. Please switch to 'load'. |
| `torch.distributed.checkpoint.state_dict_saver.AsyncCheckpointerType` | enum | 是 | 否 | `torch/distributed/checkpoint/state_dict_saver.py:L52` | Enum for async checkpointer type. |
| `torch.distributed.checkpoint.state_dict_saver.AsyncSaveResponse` | class | 是 | 否 | `torch/distributed/checkpoint/state_dict_saver.py:L207` | This class contains futures for staging and upload completion. |
| `torch.distributed.checkpoint.state_dict_saver.async_save` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict_saver.py:L221` | Asynchronous version of ``save``. This code first de-stages the state_dict on to the |
| `torch.distributed.checkpoint.state_dict_saver.save` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict_saver.py:L89` | Save a distributed model in SPMD style. |
| `torch.distributed.checkpoint.state_dict_saver.save_state_dict` | function | 是 | L2-深度集成 | `torch/distributed/checkpoint/state_dict_saver.py:L64` | This method is deprecated. Please switch to 'save'. |
| `torch.distributed.checkpoint.stateful.Stateful` | class | 是 | 否 | `torch/distributed/checkpoint/stateful.py:L9` | Stateful protocol for objects that can be checkpointed and restored. |
| `torch.distributed.checkpoint.stateful.StatefulT` | type | 否 | 否 | `torch/distributed/checkpoint/stateful.py:L42` |  |
| `torch.distributed.checkpoint.storage.WriteResult` | class | 否 | 否 | `torch/distributed/checkpoint/storage.py:L20` |  |
| `torch.distributed.checkpoint.utils.find_state_dict_object` | function | 否 | 否 | `torch/distributed/checkpoint/utils.py:L368` |  |
| `torch.distributed.checkpoint.utils.find_tensor_shard` | function | 否 | L2-深度集成 | `torch/distributed/checkpoint/utils.py:L350` | DCP 分布式检查点 API，源码显式支持 DTensor 分片读写/规划/重分片（torch/distributed/checkpoint/utils.py:L350） |

#### `torch.distributed.collective_utils` （共 4 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.collective_utils.SyncPayload` | class | 否 | 否 | `torch/distributed/collective_utils.py:L39` |  |
| `torch.distributed.collective_utils.all_gather` | function | 否 | 否 | `torch/distributed/collective_utils.py:L126` | A simple all_gather primitive with basic synchronization guard logic, |
| `torch.distributed.collective_utils.all_gather_object_enforce_type` | function | 是 | 否 | `torch/distributed/collective_utils.py:L205` | Similar to plain all_gather_object but with additional type checking |
| `torch.distributed.collective_utils.broadcast` | function | 否 | 否 | `torch/distributed/collective_utils.py:L46` | Broadcasts the data payload from rank 0 to all other ranks. |

#### `torch.distributed.config` （共 3 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.config.compile_on_one_rank` | config | 否 | 否 | `torch/distributed/config.py:L22` |  |
| `torch.distributed.config.pipeline_per_edge_p2p` | config | 否 | 否 | `torch/distributed/config.py:L48` |  |
| `torch.distributed.config.use_torchcomms` | config | 否 | 否 | `torch/distributed/config.py:L30` |  |

#### `torch.distributed.constants` （共 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.constants.default_pg_nccl_timeout` | constant | 否 | 否 | `torch/distributed/constants.py:L25` |  |

#### `torch.distributed.debug` （共 2 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.debug.start_debug_server` | function | 否 | 否 | `torch/distributed/debug/__init__.py:L27` | Start the debug server stack on all workers. The frontend debug server is |
| `torch.distributed.debug.stop_debug_server` | function | 否 | 否 | `torch/distributed/debug/__init__.py:L131` | Shutdown the debug server and stop the frontend debug server process. |

#### `torch.distributed.device_mesh` （共 2 个，含 DTensor 相关 2 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.device_mesh.DeviceMesh` | class | 是 | L1-核心原生 | `torch/distributed/device_mesh.py:L188` | DeviceMesh represents a mesh of devices, where layout of devices could be |
| `torch.distributed.device_mesh.init_device_mesh` | function | 是 | L1-核心原生 | `torch/distributed/device_mesh.py:L1640` | Initializes a `DeviceMesh` based on `device_type`, `mesh_shape`, and `mesh_dim_names` parameters. |

#### `torch.distributed.distributed_c10d` （共 7 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.distributed_c10d.GroupName` | type | 是 | 否 | `torch/distributed/distributed_c10d.py:L321` |  |
| `torch.distributed.distributed_c10d.destroy_process_group` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L3232` | Destroy a given process group, and deinitialize the distributed package. |
| `torch.distributed.distributed_c10d.is_backend_available` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2092` | Check backend availability. |
| `torch.distributed.distributed_c10d.is_ucc_available` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2069` | Check if the UCC backend is available. |
| `torch.distributed.distributed_c10d.is_xccl_available` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L2074` | Check if the XCCL backend is available. |
| `torch.distributed.distributed_c10d.record_comm` | context_manager | 是 | 否 | `torch/distributed/distributed_c10d.py:L8155` | Context manager to set a custom profiling name for communication collectives. |
| `torch.distributed.distributed_c10d.shrink_group` | function | 是 | 否 | `torch/distributed/distributed_c10d.py:L7616` | Shrinks a process group by excluding specified ranks. |

#### `torch.distributed.elastic` （共 132 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.elastic.agent.server.ElasticAgent` | class | 是 | 否 | `torch/distributed/elastic/agent/server/api.py:L392` | An agent process responsible for managing one or more worker processes. |
| `torch.distributed.elastic.agent.server.SimpleElasticAgent` | class | 是 | 否 | `torch/distributed/elastic/agent/server/api.py:L454` | An ``ElasticAgent`` that manages one particular type of worker role. |
| `torch.distributed.elastic.agent.server.TORCHELASTIC_ENABLE_FILE_TIMER` | constant | 否 | 否 | `torch/distributed/elastic/agent/server/local_elastic_agent.py:L65` |  |
| `torch.distributed.elastic.agent.server.TORCHELASTIC_TIMER_FILE` | constant | 否 | 否 | `torch/distributed/elastic/agent/server/local_elastic_agent.py:L67` |  |
| `torch.distributed.elastic.agent.server.Worker` | class | 是 | 否 | `torch/distributed/elastic/agent/server/api.py:L138` | A worker instance. |
| `torch.distributed.elastic.agent.server.WorkerGroup` | class | 是 | 否 | `torch/distributed/elastic/agent/server/api.py:L265` | A set of ``Worker`` instances. |
| `torch.distributed.elastic.agent.server.WorkerSpec` | class | 是 | 否 | `torch/distributed/elastic/agent/server/api.py:L50` | Blueprint information about a particular type of worker. |
| `torch.distributed.elastic.agent.server.WorkerState` | enum | 是 | 否 | `torch/distributed/elastic/agent/server/api.py:L211` | A state of the ``WorkerGroup``. |
| `torch.distributed.elastic.agent.server.api.RunResult` | class | 是 | 否 | `torch/distributed/elastic/agent/server/api.py:L355` | Return results of the worker executions. |
| `torch.distributed.elastic.agent.server.health_check_server.HealthCheckServer` | class | 否 | 否 | `torch/distributed/elastic/agent/server/health_check_server.py:L19` | Interface for health check monitoring server, which can be extended |
| `torch.distributed.elastic.agent.server.health_check_server.create_healthcheck_server` | function | 是 | 否 | `torch/distributed/elastic/agent/server/health_check_server.py:L61` | creates health check server object |
| `torch.distributed.elastic.agent.server.local_elastic_agent.LocalElasticAgent` | class | 是 | 否 | `torch/distributed/elastic/agent/server/local_elastic_agent.py:L118` | An implementation of :py:class:`torchelastic.agent.server.ElasticAgent` that handles host-local workers. |
| `torch.distributed.elastic.agent.server.local_elastic_agent.TORCHELASTIC_HEALTH_CHECK_PORT` | constant | 否 | 否 | `torch/distributed/elastic/agent/server/local_elastic_agent.py:L66` |  |
| `torch.distributed.elastic.agent.server.local_elastic_agent.TORCHELASTIC_UNINTERRUPTIBLE_STATE_TIMEOUT` | constant | 否 | 否 | `torch/distributed/elastic/agent/server/local_elastic_agent.py:L72` |  |
| `torch.distributed.elastic.control_plane.worker_main` | context_manager | 是 | 否 | `torch/distributed/elastic/control_plane.py:L28` | This is a context manager that wraps your main entry function. This combines |
| `torch.distributed.elastic.events.RdzvEvent` | class | 否 | 否 | `torch/distributed/elastic/events/api.py:L74` | Dataclass to represent any rendezvous event. |
| `torch.distributed.elastic.events.api.Event` | class | 是 | 否 | `torch/distributed/elastic/events/api.py:L29` | The class represents the generic event that occurs during the torchelastic job execution. |
| `torch.distributed.elastic.events.api.EventMetadataValue` | constant | 是 | 否 | `torch/distributed/elastic/events/api.py:L18` |  |
| `torch.distributed.elastic.events.api.EventSource` | enum | 是 | 否 | `torch/distributed/elastic/events/api.py:L21` | Known identifiers of the event producers. |
| `torch.distributed.elastic.events.api.NodeState` | enum | 是 | 否 | `torch/distributed/elastic/events/api.py:L64` | The states that a node can be in rendezvous. |
| `torch.distributed.elastic.events.construct_and_record_rdzv_event` | function | 是 | 否 | `torch/distributed/elastic/events/__init__.py:L77` | Initialize rendezvous event object and record its operations. |
| `torch.distributed.elastic.events.get_logging_handler` | function | 是 | 否 | `torch/distributed/elastic/events/handlers.py:L19` |  |
| `torch.distributed.elastic.events.record` | function | 是 | 否 | `torch/distributed/elastic/events/__init__.py:L69` |  |
| `torch.distributed.elastic.events.record_rdzv_event` | function | 是 | 否 | `torch/distributed/elastic/events/__init__.py:L73` |  |
| `torch.distributed.elastic.metrics.MetricData` | class | 否 | 否 | `torch/distributed/elastic/metrics/api.py:L33` |  |
| `torch.distributed.elastic.metrics.MetricsConfig` | class | 否 | 否 | `torch/distributed/elastic/metrics/api.py:L36` |  |
| `torch.distributed.elastic.metrics.api.ConsoleMetricHandler` | class | 是 | 否 | `torch/distributed/elastic/metrics/api.py:L51` |  |
| `torch.distributed.elastic.metrics.api.MetricHandler` | class | 是 | 否 | `torch/distributed/elastic/metrics/api.py:L45` |  |
| `torch.distributed.elastic.metrics.api.MetricStream` | class | 否 | 否 | `torch/distributed/elastic/metrics/api.py:L63` |  |
| `torch.distributed.elastic.metrics.api.NullMetricHandler` | class | 是 | 否 | `torch/distributed/elastic/metrics/api.py:L58` |  |
| `torch.distributed.elastic.metrics.configure` | function | 是 | 否 | `torch/distributed/elastic/metrics/api.py:L79` |  |
| `torch.distributed.elastic.metrics.getStream` | function | 否 | 否 | `torch/distributed/elastic/metrics/api.py:L89` |  |
| `torch.distributed.elastic.metrics.get_elapsed_time_ms` | function | 否 | 否 | `torch/distributed/elastic/metrics/api.py:L213` | Return the elapsed time in millis from the given start time. |
| `torch.distributed.elastic.metrics.initialize_metrics` | function | 否 | 否 | `torch/distributed/elastic/metrics/__init__.py:L161` |  |
| `torch.distributed.elastic.metrics.prof` | function | 是 | 否 | `torch/distributed/elastic/metrics/api.py:L107` | @profile decorator publishes duration.ms, count, success, failure metrics for the function that it decorates. |
| `torch.distributed.elastic.metrics.profile` | function | 否 | 否 | `torch/distributed/elastic/metrics/api.py:L152` | @profile decorator adds latency and success/failure metrics to any given function. |
| `torch.distributed.elastic.metrics.publish_metric` | function | 否 | 否 | `torch/distributed/elastic/metrics/api.py:L208` |  |
| `torch.distributed.elastic.metrics.put_metric` | function | 是 | 否 | `torch/distributed/elastic/metrics/api.py:L190` | Publish a metric data point. |
| `torch.distributed.elastic.multiprocessing.SignalException` | exception | 否 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L65` | Exception is raised inside the torchelastic agent process by the termination handler |
| `torch.distributed.elastic.multiprocessing.Std` | class | 否 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L120` |  |
| `torch.distributed.elastic.multiprocessing.api.DefaultLogsSpecs` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L245` | Default LogsSpecs implementation: |
| `torch.distributed.elastic.multiprocessing.api.LogsDest` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L184` | For each log type, holds mapping of local rank ids to file paths. |
| `torch.distributed.elastic.multiprocessing.api.LogsSpecs` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L198` | Defines logs processing and redirection for each worker process. |
| `torch.distributed.elastic.multiprocessing.api.MultiprocessContext` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L711` | ``PContext`` holding worker processes invoked as a function. |
| `torch.distributed.elastic.multiprocessing.api.PContext` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L444` | The base class that standardizes operations over a set of processes that are launched via different mechanisms. |
| `torch.distributed.elastic.multiprocessing.api.RunProcsResult` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L422` | Results of a completed run of processes started with ``start_processes()``. Returned by ``PContext``. |
| `torch.distributed.elastic.multiprocessing.api.SubprocessContext` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L917` | ``PContext`` holding worker processes invoked as a binary. |
| `torch.distributed.elastic.multiprocessing.api.get_std_cm` | function | 否 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L670` |  |
| `torch.distributed.elastic.multiprocessing.errors.ChildFailedError` | exception | 是 | 否 | `torch/distributed/elastic/multiprocessing/errors/__init__.py:L205` | Special exception type that can be raised from a function annotated with the |
| `torch.distributed.elastic.multiprocessing.errors.ErrorHandler` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/errors/error_handler.py:L24` | Write the provided exception object along with some other metadata about |
| `torch.distributed.elastic.multiprocessing.errors.ProcessFailure` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/errors/__init__.py:L92` | Represent the failed process result. When the worker process fails, it may record failure root cause into the file. |
| `torch.distributed.elastic.multiprocessing.errors.get_error_handler` | function | 否 | 否 | `torch/distributed/elastic/multiprocessing/errors/handlers.py:L17` |  |
| `torch.distributed.elastic.multiprocessing.errors.record` | function | 是 | 否 | `torch/distributed/elastic/multiprocessing/errors/__init__.py:L331` | Syntactic sugar to record errors/exceptions that happened in the decorated |
| `torch.distributed.elastic.multiprocessing.redirects.IS_MACOS` | constant | 否 | 否 | `torch/distributed/elastic/multiprocessing/redirects.py:L21` |  |
| `torch.distributed.elastic.multiprocessing.redirects.IS_WINDOWS` | constant | 否 | 否 | `torch/distributed/elastic/multiprocessing/redirects.py:L20` |  |
| `torch.distributed.elastic.multiprocessing.redirects.get_libc` | function | 否 | 否 | `torch/distributed/elastic/multiprocessing/redirects.py:L33` |  |
| `torch.distributed.elastic.multiprocessing.redirects.libc` | constant | 否 | 否 | `torch/distributed/elastic/multiprocessing/redirects.py:L53` |  |
| `torch.distributed.elastic.multiprocessing.redirects.redirect` | context_manager | 否 | 否 | `torch/distributed/elastic/multiprocessing/redirects.py:L180` | Redirect ``std`` (one of ``"stdout"`` or ``"stderr"``) to a file in the path specified by ``to_file``. |
| `torch.distributed.elastic.multiprocessing.redirects.redirect_stderr` | constant | 否 | 否 | `torch/distributed/elastic/multiprocessing/redirects.py:L229` |  |
| `torch.distributed.elastic.multiprocessing.redirects.redirect_stdout` | constant | 否 | 否 | `torch/distributed/elastic/multiprocessing/redirects.py:L228` |  |
| `torch.distributed.elastic.multiprocessing.start_processes` | function | 是 | 否 | `torch/distributed/elastic/multiprocessing/__init__.py:L103` | Start ``n`` copies of ``entrypoint`` processes with the provided options. |
| `torch.distributed.elastic.multiprocessing.subprocess_handler.handlers.get_subprocess_handler` | function | 是 | 否 | `torch/distributed/elastic/multiprocessing/subprocess_handler/handlers.py:L16` |  |
| `torch.distributed.elastic.multiprocessing.subprocess_handler.subprocess_handler.SubprocessHandler` | class | 是 | 否 | `torch/distributed/elastic/multiprocessing/subprocess_handler/subprocess_handler.py:L30` | Convenience wrapper around python's ``subprocess.Popen``. Keeps track of |
| `torch.distributed.elastic.multiprocessing.tail_log.TailLog` | class | 否 | 否 | `torch/distributed/elastic/multiprocessing/tail_log.py:L68` | Tail the given log files. |
| `torch.distributed.elastic.multiprocessing.tail_log.tail_logfile` | function | 否 | 否 | `torch/distributed/elastic/multiprocessing/tail_log.py:L27` |  |
| `torch.distributed.elastic.multiprocessing.to_map` | function | 否 | 否 | `torch/distributed/elastic/multiprocessing/api.py:L159` | Certain APIs take redirect settings either as a single value (e.g. apply to all |
| `torch.distributed.elastic.rendezvous.RendezvousHandler` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L145` | Main rendezvous interface. |
| `torch.distributed.elastic.rendezvous.RendezvousHandlerCreator` | constant | 否 | 否 | `torch/distributed/elastic/rendezvous/api.py:L329` |  |
| `torch.distributed.elastic.rendezvous.RendezvousHandlerRegistry` | class | 否 | 否 | `torch/distributed/elastic/rendezvous/api.py:L332` | Represent a registry of :py:class:`RendezvousHandler` backends. |
| `torch.distributed.elastic.rendezvous.RendezvousInfo` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L109` | Holds the information about the rendezvous. |
| `torch.distributed.elastic.rendezvous.RendezvousParameters` | class | 否 | 否 | `torch/distributed/elastic/rendezvous/api.py:L241` | Hold the parameters to construct a :py:class:`RendezvousHandler`. |
| `torch.distributed.elastic.rendezvous.api.RendezvousClosedError` | exception | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L39` | Raised when a rendezvous is closed. |
| `torch.distributed.elastic.rendezvous.api.RendezvousConnectionError` | exception | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L47` | Raised when the connection to a rendezvous backend has failed. |
| `torch.distributed.elastic.rendezvous.api.RendezvousError` | exception | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L35` | Represents the base type for rendezvous errors. |
| `torch.distributed.elastic.rendezvous.api.RendezvousGracefulExitError` | exception | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L55` | Raised when node wasn't included in rendezvous and gracefully exits. |
| `torch.distributed.elastic.rendezvous.api.RendezvousStateError` | exception | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L51` | Raised when the state of a rendezvous is corrupt. |
| `torch.distributed.elastic.rendezvous.api.RendezvousStoreInfo` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L63` | Store address and port that can be used to bootstrap trainer distributed comms |
| `torch.distributed.elastic.rendezvous.api.RendezvousTimeoutError` | exception | 是 | 否 | `torch/distributed/elastic/rendezvous/api.py:L43` | Raised when a rendezvous did not complete on time. |
| `torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.C10dRendezvousBackend` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py:L35` | Represents a C10d-backed rendezvous backend. |
| `torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.DEFAULT_PORT` | constant | 否 | 否 | `torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py:L32` |  |
| `torch.distributed.elastic.rendezvous.c10d_rendezvous_backend.create_backend` | function | 是 | 否 | `torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py:L213` | Create a new :py:class:`C10dRendezvousBackend` from the specified parameters. |
| `torch.distributed.elastic.rendezvous.dynamic_rendezvous.DynamicRendezvousHandler` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py:L1002` | Represent a handler that sets up a rendezvous among a set of nodes. |
| `torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousBackend` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py:L63` | Represent a backend that holds the rendezvous state. |
| `torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousSettings` | class | 否 | 否 | `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py:L197` | Hold the settings of the rendezvous. |
| `torch.distributed.elastic.rendezvous.dynamic_rendezvous.RendezvousTimeout` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py:L124` | Hold the timeout configuration of a rendezvous. |
| `torch.distributed.elastic.rendezvous.dynamic_rendezvous.create_handler` | function | 是 | 否 | `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py:L1407` | Create a new :py:class:`DynamicRendezvousHandler` from the specified parameters. |
| `torch.distributed.elastic.rendezvous.etcd_rendezvous.EtcdRendezvous` | class | 否 | 否 | `torch/distributed/elastic/rendezvous/etcd_rendezvous.py:L221` | A rendezvous implementation that uses `etcd <https://etcd.io/>`__ as the backend store. |
| `torch.distributed.elastic.rendezvous.etcd_rendezvous.EtcdRendezvousHandler` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/etcd_rendezvous.py:L91` | Implements a |
| `torch.distributed.elastic.rendezvous.etcd_rendezvous.EtcdRendezvousRetryImmediately` | exception | 否 | 否 | `torch/distributed/elastic/rendezvous/etcd_rendezvous.py:L64` |  |
| `torch.distributed.elastic.rendezvous.etcd_rendezvous.EtcdRendezvousRetryableFailure` | exception | 否 | 否 | `torch/distributed/elastic/rendezvous/etcd_rendezvous.py:L58` |  |
| `torch.distributed.elastic.rendezvous.etcd_rendezvous.create_rdzv_handler` | function | 否 | 否 | `torch/distributed/elastic/rendezvous/etcd_rendezvous.py:L1014` | Usage: |
| `torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.EtcdRendezvousBackend` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/etcd_rendezvous_backend.py:L28` | Represents an etcd-based rendezvous backend. |
| `torch.distributed.elastic.rendezvous.etcd_rendezvous_backend.create_backend` | function | 是 | 否 | `torch/distributed/elastic/rendezvous/etcd_rendezvous_backend.py:L184` | Create a new :py:class:`EtcdRendezvousBackend` from the specified parameters. |
| `torch.distributed.elastic.rendezvous.etcd_server.EtcdServer` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/etcd_server.py:L80` | Starts and stops a local standalone etcd server on a random free |
| `torch.distributed.elastic.rendezvous.etcd_server.find_free_port` | function | 否 | 否 | `torch/distributed/elastic/rendezvous/etcd_server.py:L30` | Find a free port and binds a temporary socket to it so that the port can be "reserved" until used. |
| `torch.distributed.elastic.rendezvous.etcd_server.stop_etcd` | function | 否 | 否 | `torch/distributed/elastic/rendezvous/etcd_server.py:L69` |  |
| `torch.distributed.elastic.rendezvous.etcd_store.EtcdStore` | class | 是 | 否 | `torch/distributed/elastic/rendezvous/etcd_store.py:L30` | Implement a c10 Store interface by piggybacking on the rendezvous etcd instance. |
| `torch.distributed.elastic.rendezvous.etcd_store.cas_delay` | function | 否 | 否 | `torch/distributed/elastic/rendezvous/etcd_store.py:L25` |  |
| `torch.distributed.elastic.rendezvous.registry.get_rendezvous_handler` | function | 是 | 否 | `torch/distributed/elastic/rendezvous/registry.py:L74` | Obtain a reference to a :py:class`RendezvousHandler`. |
| `torch.distributed.elastic.rendezvous.rendezvous_handler_registry` | constant | 否 | 否 | `torch/distributed/elastic/rendezvous/api.py:L391` |  |
| `torch.distributed.elastic.rendezvous.static_tcp_rendezvous.StaticTCPRendezvous` | class | 否 | 否 | `torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py:L31` | Static rendezvous that is a wrapper around the TCPStore. |
| `torch.distributed.elastic.rendezvous.static_tcp_rendezvous.create_rdzv_handler` | function | 否 | 否 | `torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py:L101` |  |
| `torch.distributed.elastic.rendezvous.utils.parse_rendezvous_endpoint` | function | 否 | 否 | `torch/distributed/elastic/rendezvous/utils.py:L68` | Extract the hostname and the port number from a rendezvous endpoint. |
| `torch.distributed.elastic.timer.FileTimerClient` | class | 是 | 否 | `torch/distributed/elastic/timer/file_based_local_timer.py:L107` | Client side of ``FileTimerServer``. This client is meant to be used |
| `torch.distributed.elastic.timer.FileTimerRequest` | class | 否 | 否 | `torch/distributed/elastic/timer/file_based_local_timer.py:L61` | Data object representing a countdown timer acquisition and release |
| `torch.distributed.elastic.timer.FileTimerServer` | class | 是 | 否 | `torch/distributed/elastic/timer/file_based_local_timer.py:L179` | Server that works with ``FileTimerClient``. Clients are expected to be |
| `torch.distributed.elastic.timer.LocalTimerClient` | class | 是 | 否 | `torch/distributed/elastic/timer/local_timer.py:L23` | Client side of ``LocalTimerServer``. This client is meant to be used |
| `torch.distributed.elastic.timer.LocalTimerServer` | class | 是 | 否 | `torch/distributed/elastic/timer/local_timer.py:L78` | Server that works with ``LocalTimerClient``. Clients are expected to be |
| `torch.distributed.elastic.timer.TimerClient` | class | 是 | 否 | `torch/distributed/elastic/timer/api.py:L57` | Client library to acquire and release countdown timers by communicating |
| `torch.distributed.elastic.timer.TimerRequest` | class | 是 | 否 | `torch/distributed/elastic/timer/api.py:L28` | Data object representing a countdown timer acquisition and release |
| `torch.distributed.elastic.timer.TimerServer` | class | 是 | 否 | `torch/distributed/elastic/timer/api.py:L113` | Entity that monitors active timers and expires them |
| `torch.distributed.elastic.timer.api.RequestQueue` | class | 否 | 否 | `torch/distributed/elastic/timer/api.py:L80` | Consumer queue holding timer acquisition/release requests |
| `torch.distributed.elastic.timer.configure` | function | 是 | 否 | `torch/distributed/elastic/timer/api.py:L240` | Configures a timer client. Must be called before using ``expires``. |
| `torch.distributed.elastic.timer.debug_info_logging.log_debug_info_for_expired_timers` | function | 是 | 否 | `torch/distributed/elastic/timer/debug_info_logging.py:L19` |  |
| `torch.distributed.elastic.timer.expires` | context_manager | 是 | 否 | `torch/distributed/elastic/timer/api.py:L250` | Acquires a countdown timer that expires in ``after`` seconds from now, |
| `torch.distributed.elastic.timer.local_timer.MultiprocessingRequestQueue` | class | 否 | 否 | `torch/distributed/elastic/timer/local_timer.py:L47` | A ``RequestQueue`` backed by python ``multiprocessing.Queue`` |
| `torch.distributed.elastic.utils.api.get_env_variable_or_raise` | function | 是 | 否 | `torch/distributed/elastic/utils/api.py:L15` | Tries to retrieve environment variable. Raises ``ValueError`` |
| `torch.distributed.elastic.utils.data.CyclingIterator` | class | 否 | 否 | `torch/distributed/elastic/utils/data/cycling_iterator.py:L19` | An iterator decorator that cycles through the |
| `torch.distributed.elastic.utils.data.ElasticDistributedSampler` | class | 否 | 否 | `torch/distributed/elastic/utils/data/elastic_distributed_sampler.py:L23` | Sampler that restricts data loading to a subset of |
| `torch.distributed.elastic.utils.distributed.create_c10d_store` | function | 否 | 否 | `torch/distributed/elastic/utils/distributed.py:L29` |  |
| `torch.distributed.elastic.utils.distributed.get_free_port` | function | 是 | 否 | `torch/distributed/elastic/utils/distributed.py:L124` | Returns a port that is unused on all local addresses. |
| `torch.distributed.elastic.utils.distributed.get_socket_with_port` | function | 否 | 否 | `torch/distributed/elastic/utils/distributed.py:L148` | Returns a free port that is "reserved" by binding a temporary socket to it |
| `torch.distributed.elastic.utils.get_socket_with_port` | function | 否 | 否 | `torch/distributed/elastic/utils/api.py:L30` | See :func:`torch.distributed.elastic.utils.distributed.get_socket_with_port`. |
| `torch.distributed.elastic.utils.log_level.get_log_level` | function | 是 | 否 | `torch/distributed/elastic/utils/log_level.py:L10` | Return default log level for pytorch. |
| `torch.distributed.elastic.utils.logging.get_logger` | function | 是 | 否 | `torch/distributed/elastic/utils/logging.py:L17` | Util function to set up a simple logger that writes |
| `torch.distributed.elastic.utils.macros` | class | 否 | 否 | `torch/distributed/elastic/utils/api.py:L39` | Defines simple macros for caffe2.distributed.launch cmd args substitution |
| `torch.distributed.elastic.utils.process_state.is_uninterruptible_state` | function | 否 | 否 | `torch/distributed/elastic/utils/process_state.py:L47` | Return True if ``state`` is Linux uninterruptible sleep ('D'). |
| `torch.distributed.elastic.utils.process_state.read_proc_state` | function | 否 | 否 | `torch/distributed/elastic/utils/process_state.py:L22` | Read the process state char from ``/proc/<pid>/stat``. Linux-only. |
| `torch.distributed.elastic.utils.store.barrier` | function | 否 | 否 | `torch/distributed/elastic/utils/store.py:L166` | A global lock between agents. This will pause all workers until at least |
| `torch.distributed.elastic.utils.store.get_all` | function | 否 | 否 | `torch/distributed/elastic/utils/store.py:L46` | Given a store and a prefix, the method goes through the array of keys |
| `torch.distributed.elastic.utils.store.store_timeout` | context_manager | 否 | 否 | `torch/distributed/elastic/utils/store.py:L30` | This sets the timeout and then restores the old timeout when the context |
| `torch.distributed.elastic.utils.store.synchronize` | function | 否 | 否 | `torch/distributed/elastic/utils/store.py:L81` | Synchronizes ``world_size`` agents between each other using the underlying c10d store. |

#### `torch.distributed.flight_recorder` （共 38 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.flight_recorder.components.builder.build_collectives` | function | 否 | 否 | `torch/distributed/flight_recorder/components/builder.py:L141` | groups, memberships are the non-flat dicts that are indexable |
| `torch.distributed.flight_recorder.components.builder.build_db` | function | 否 | 否 | `torch/distributed/flight_recorder/components/builder.py:L410` |  |
| `torch.distributed.flight_recorder.components.builder.build_groups_memberships` | function | 否 | 否 | `torch/distributed/flight_recorder/components/builder.py:L68` | pg_config: { |
| `torch.distributed.flight_recorder.components.builder.transform_ft` | function | 否 | 否 | `torch/distributed/flight_recorder/components/builder.py:L394` |  |
| `torch.distributed.flight_recorder.components.config_manager.JobConfig` | class | 否 | 否 | `torch/distributed/flight_recorder/components/config_manager.py:L20` | A helper class to manage the script configuration. |
| `torch.distributed.flight_recorder.components.fr_logger.FlightRecorderLogger` | class | 否 | 否 | `torch/distributed/flight_recorder/components/fr_logger.py:L15` |  |
| `torch.distributed.flight_recorder.components.loader.read_dir` | function | 否 | 否 | `torch/distributed/flight_recorder/components/loader.py:L88` |  |
| `torch.distributed.flight_recorder.components.loader.read_dump` | function | 否 | 否 | `torch/distributed/flight_recorder/components/loader.py:L30` |  |
| `torch.distributed.flight_recorder.components.types.Collective` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L137` |  |
| `torch.distributed.flight_recorder.components.types.Database` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L170` |  |
| `torch.distributed.flight_recorder.components.types.EntryState` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L246` | Util class to keep track of the state of an entry and standardize the way we |
| `torch.distributed.flight_recorder.components.types.Group` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L121` |  |
| `torch.distributed.flight_recorder.components.types.MatchInfo` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L79` | Aside from the match state, we also store some dynamic info for the match such as the culprit rank |
| `torch.distributed.flight_recorder.components.types.MatchState` | enum | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L57` | Enum representing the possible states of matching for collective operations. |
| `torch.distributed.flight_recorder.components.types.MatchStateRecord` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L708` |  |
| `torch.distributed.flight_recorder.components.types.Membership` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L127` |  |
| `torch.distributed.flight_recorder.components.types.NCCLCall` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L158` |  |
| `torch.distributed.flight_recorder.components.types.Op` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L411` | Parses relevant info about operation out of 'event' dict |
| `torch.distributed.flight_recorder.components.types.Ref` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L37` |  |
| `torch.distributed.flight_recorder.components.types.Traceback` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L132` |  |
| `torch.distributed.flight_recorder.components.types.TypeInfo` | class | 否 | 否 | `torch/distributed/flight_recorder/components/types.py:L41` |  |
| `torch.distributed.flight_recorder.components.utils.add_stack_id_in_entries` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L726` |  |
| `torch.distributed.flight_recorder.components.utils.align_trace_from_beginning` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L747` | Align the trace entries by record ID for entries. |
| `torch.distributed.flight_recorder.components.utils.check_current_entry_match` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L425` |  |
| `torch.distributed.flight_recorder.components.utils.check_no_missing_dump_files` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L699` |  |
| `torch.distributed.flight_recorder.components.utils.check_size_alltoall` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L416` |  |
| `torch.distributed.flight_recorder.components.utils.check_version` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L709` |  |
| `torch.distributed.flight_recorder.components.utils.error_analysis` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L469` |  |
| `torch.distributed.flight_recorder.components.utils.find_coalesced_group` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L578` | Given a list of entries, if the collective_seq_id of the first entry matches that of subsequent ones, |
| `torch.distributed.flight_recorder.components.utils.find_coalesced_group_with_non_p2p` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L612` | Given a list of entries, if the collective_seq_id of the first entry matches that of subsequent ones, |
| `torch.distributed.flight_recorder.components.utils.format_frame` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L53` |  |
| `torch.distributed.flight_recorder.components.utils.format_frames` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L60` |  |
| `torch.distributed.flight_recorder.components.utils.get_version_detail` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L717` |  |
| `torch.distributed.flight_recorder.components.utils.just_print_entries` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L646` |  |
| `torch.distributed.flight_recorder.components.utils.match_coalesced_groups` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L78` | all_rank_events: { |
| `torch.distributed.flight_recorder.components.utils.match_coalesced_groups_with_non_p2p` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L208` | all_rank_events: { |
| `torch.distributed.flight_recorder.components.utils.match_one_event` | function | 否 | 否 | `torch/distributed/flight_recorder/components/utils.py:L67` |  |
| `torch.distributed.flight_recorder.fr_trace.main` | function | 否 | 否 | `torch/distributed/flight_recorder/fr_trace.py:L43` |  |

#### `torch.distributed.fsdp` （共 35 个，含 DTensor 相关 13 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.fsdp.BackwardPrefetch` | enum | 是 | 否 | `torch/distributed/fsdp/api.py:L72` | This configures explicit backward prefetching, which improves throughput by |
| `torch.distributed.fsdp.CPUOffload` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L230` | This configures CPU offloading. |
| `torch.distributed.fsdp.CPUOffloadPolicy` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L239` | This offload policy offloads parameters, gradients, and optimizer states to |
| `torch.distributed.fsdp.DataParallelMeshDims` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L188` | Specifies which dimensions of a full SPMD :class:`DeviceMesh` correspond to |
| `torch.distributed.fsdp.FSDPModule` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L330` | FSDP2 核心 API，底层参数/梯度/分片状态原生以 DTensor 表示（torch/distributed/fsdp/_fully_shard/_fully_shard.py:L330） |
| `torch.distributed.fsdp.FullOptimStateDictConfig` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L377` | Attributes: |
| `torch.distributed.fsdp.FullStateDictConfig` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L293` | ``FullStateDictConfig`` is a config class meant to be used with |
| `torch.distributed.fsdp.FullyShardedDataParallel` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/fully_sharded_data_parallel.py:L118` | A wrapper for sharding module parameters across data parallel workers. |
| `torch.distributed.fsdp.GradientReductionHandle` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1123` | A handle for asynchronous backward finalization. |
| `torch.distributed.fsdp.LocalOptimStateDictConfig` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L389` |  |
| `torch.distributed.fsdp.LocalStateDictConfig` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L335` |  |
| `torch.distributed.fsdp.MixedPrecision` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L112` | This configures FSDP-native mixed precision training. |
| `torch.distributed.fsdp.MixedPrecisionPolicy` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L15` | This configures FSDP's mixed precision. Unlike autocast, parameter casting |
| `torch.distributed.fsdp.OffloadPolicy` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py:L231` | This base class represents the policy of no offloading and is only used as |
| `torch.distributed.fsdp.OptimStateDictConfig` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L359` | ``OptimStateDictConfig`` is the base class for all ``optim_state_dict`` |
| `torch.distributed.fsdp.OptimStateKeyType` | enum | 否 | 否 | `torch/distributed/fsdp/fully_sharded_data_parallel.py:L111` | Represents the type of key in an optimizer state-dict. |
| `torch.distributed.fsdp.ShardedOptimStateDictConfig` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/api.py:L394` | ``ShardedOptimStateDictConfig`` is a config class meant to be used with |
| `torch.distributed.fsdp.ShardedStateDictConfig` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/api.py:L340` | ``ShardedStateDictConfig`` is a config class meant to be used with |
| `torch.distributed.fsdp.ShardingStrategy` | enum | 是 | 否 | `torch/distributed/fsdp/api.py:L32` | This specifies the sharding strategy to be used for distributed training by |
| `torch.distributed.fsdp.StateDictConfig` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L276` | ``StateDictConfig`` is the base class for all ``state_dict`` configuration |
| `torch.distributed.fsdp.StateDictSettings` | class | 是 | 否 | `torch/distributed/fsdp/api.py:L413` |  |
| `torch.distributed.fsdp.StateDictType` | enum | 否 | 否 | `torch/distributed/fsdp/api.py:L244` | This enum indicates that which type of ``state_dict`` the FSDP module is |
| `torch.distributed.fsdp.UnshardHandle` | class | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1154` | A handle to wait on a :meth:`FSDPModule.unshard` op. |
| `torch.distributed.fsdp.fully_shard` | function | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L100` | Apply fully sharded data parallelism (FSDP) to ``module``, where FSDP |
| `torch.distributed.fsdp.register_fsdp_forward_method` | function | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1179` | Registers a method on ``module`` to be considered a forward method for |
| `torch.distributed.fsdp.sharded_grad_scaler.ShardedGradScaler` | class | 否 | 否 | `torch/distributed/fsdp/sharded_grad_scaler.py:L46` | ShardedGradScaler helps perform gradient scaling in a shard aware manner. It extends |
| `torch.distributed.fsdp.share_comm_ctx` | function | 是 | L2-深度集成 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:L1217` | Share cuda streams for multiple FSDPModules |
| `torch.distributed.fsdp.wrap.CustomPolicy` | class | 否 | 否 | `torch/distributed/fsdp/wrap.py:L215` | This policy takes in a lambda function that maps a given ``nn.Module`` to |
| `torch.distributed.fsdp.wrap.ModuleWrapPolicy` | class | 否 | 否 | `torch/distributed/fsdp/wrap.py:L178` | This policy applies to every module of the specified module classes, |
| `torch.distributed.fsdp.wrap.always_wrap_policy` | function | 是 | 否 | `torch/distributed/fsdp/wrap.py:L117` | A simple recursive wrap policy that always returns ``True``. This means |
| `torch.distributed.fsdp.wrap.enable_wrap` | context_manager | 是 | 否 | `torch/distributed/fsdp/wrap.py:L401` | Context manager to wrap modules using a wrapper. |
| `torch.distributed.fsdp.wrap.lambda_auto_wrap_policy` | function | 是 | 否 | `torch/distributed/fsdp/wrap.py:L270` | A convenient auto wrap policy to wrap submodules based on an arbitrary user |
| `torch.distributed.fsdp.wrap.size_based_auto_wrap_policy` | function | 是 | 否 | `torch/distributed/fsdp/wrap.py:L341` | A size-based auto wrap policy. |
| `torch.distributed.fsdp.wrap.transformer_auto_wrap_policy` | function | 是 | 否 | `torch/distributed/fsdp/wrap.py:L298` | See :func:`_module_wrap_policy`, where ``transformer_layer_cls`` is the |
| `torch.distributed.fsdp.wrap.wrap` | function | 是 | 否 | `torch/distributed/fsdp/wrap.py:L436` | Annotate that a module should be wrapped. Annotated modules will only be |

#### `torch.distributed.launch` （共 3 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.launch.launch` | function | 是 | 否 | `torch/distributed/launch.py:L183` |  |
| `torch.distributed.launch.main` | function | 是 | 否 | `torch/distributed/launch.py:L201` |  |
| `torch.distributed.launch.parse_args` | function | 是 | 否 | `torch/distributed/launch.py:L168` |  |

#### `torch.distributed.launcher` （共 3 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.launcher.LaunchConfig` | class | 否 | 否 | `torch/distributed/launcher/api.py:L48` | Creates a rendezvous config. |
| `torch.distributed.launcher.api.launch_agent` | function | 是 | 否 | `torch/distributed/launcher/api.py:L244` |  |
| `torch.distributed.launcher.elastic_launch` | class | 否 | 否 | `torch/distributed/launcher/api.py:L159` | Launches a torchelastic agent on the container that invoked the entrypoint. |

#### `torch.distributed.nn` （共 14 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.nn.all_gather` | function | 否 | 否 | `torch/distributed/nn/functional.py:L148` | Gathers tensors from the whole group in a list. |
| `torch.distributed.nn.all_reduce` | function | 否 | 否 | `torch/distributed/nn/functional.py:L267` | Reduces the tensor data across all machines in such a way that all get the final result. |
| `torch.distributed.nn.all_to_all` | function | 否 | 否 | `torch/distributed/nn/functional.py:L209` | Each process scatters list of input tensors to all processes in a group and return gathered list of tensors in output list. |
| `torch.distributed.nn.all_to_all_single` | function | 否 | 否 | `torch/distributed/nn/functional.py:L227` | Each process splits input tensor and then scatters the split list to all processes in a group. |
| `torch.distributed.nn.api.remote_module.RemoteModule` | class | 是 | 否 | `torch/distributed/nn/api/remote_module.py:L605` | A RemoteModule instance can only be created after RPC initialization. |
| `torch.distributed.nn.broadcast` | function | 否 | 否 | `torch/distributed/nn/functional.py:L32` | Broadcasts the tensor to the whole group. |
| `torch.distributed.nn.gather` | function | 否 | 否 | `torch/distributed/nn/functional.py:L58` | Gathers a list of tensors in a single process. |
| `torch.distributed.nn.jit.instantiator.get_arg_return_types_from_interface` | function | 否 | 否 | `torch/distributed/nn/jit/instantiator.py:L16` |  |
| `torch.distributed.nn.jit.instantiator.instantiate_non_scriptable_remote_module_template` | function | 否 | 否 | `torch/distributed/nn/jit/instantiator.py:L158` |  |
| `torch.distributed.nn.jit.instantiator.instantiate_scriptable_remote_module_template` | function | 否 | 否 | `torch/distributed/nn/jit/instantiator.py:L117` |  |
| `torch.distributed.nn.jit.templates.remote_module_template.get_remote_module_template` | function | 否 | 否 | `torch/distributed/nn/jit/templates/remote_module_template.py:L5` |  |
| `torch.distributed.nn.reduce` | function | 否 | 否 | `torch/distributed/nn/functional.py:L97` | Reduces the tensor data across all machines. |
| `torch.distributed.nn.reduce_scatter` | function | 否 | 否 | `torch/distributed/nn/functional.py:L120` | Reduces, then scatters a list of tensors to all processes in a group. |
| `torch.distributed.nn.scatter` | function | 否 | 否 | `torch/distributed/nn/functional.py:L75` | Scatters a list of tensors to all processes in a group. |

#### `torch.distributed.optim` （共 8 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.optim.DistributedOptimizer` | class | 否 | 否 | `torch/distributed/optim/optimizer.py:L98` | DistributedOptimizer takes remote references to parameters scattered |
| `torch.distributed.optim.PostLocalSGDOptimizer` | class | 否 | 否 | `torch/distributed/optim/post_localSGD_optimizer.py:L8` | Wraps an arbitrary :class:`torch.optim.Optimizer` and runs `post-local SGD <https://arxiv.org/abs/1808.07217>`_, |
| `torch.distributed.optim.ZeroRedundancyOptimizer` | class | 否 | 否 | `torch/distributed/optim/zero_redundancy_optimizer.py:L290` | Wrap an arbitrary :class:`optim.Optimizer <torch.optim.Optimizer>` and shard its states across ranks in the group. |
| `torch.distributed.optim.apply_optimizer_in_backward.param_to_acc_grad_map` | constant | 否 | 否 | `torch/distributed/optim/apply_optimizer_in_backward.py:L14` |  |
| `torch.distributed.optim.apply_optimizer_in_backward.param_to_optim_hook_handle_map` | constant | 否 | 否 | `torch/distributed/optim/apply_optimizer_in_backward.py:L13` |  |
| `torch.distributed.optim.as_functional_optim` | function | 否 | 否 | `torch/distributed/optim/utils.py:L50` |  |
| `torch.distributed.optim.utils.functional_optim_map` | constant | 否 | 否 | `torch/distributed/optim/utils.py:L19` |  |
| `torch.distributed.optim.utils.register_functional_optim` | function | 是 | 否 | `torch/distributed/optim/utils.py:L31` | Interface to insert a new functional optimizer to functional_optim_map. |

#### `torch.distributed.pipelining` （共 22 个，含 DTensor 相关 12 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.pipelining.Pipe` | class | 是 | 否 | `torch/distributed/pipelining/_IR.py:L561` |  |
| `torch.distributed.pipelining.PipelineStageInfo` | class | 是 | 否 | `torch/distributed/pipelining/stage.py:L74` | Identify one pipeline-stage forward invocation. |
| `torch.distributed.pipelining.SplitPoint` | enum | 是 | 否 | `torch/distributed/pipelining/_IR.py:L1192` | Enum representing the points at which a split can occur in the execution of a submodule. |
| `torch.distributed.pipelining.microbatch.TensorChunkSpec` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/microbatch.py:L60` | Class used to specify chunking of inputs |
| `torch.distributed.pipelining.microbatch.merge_chunks` | function | 是 | L2-深度集成 | `torch/distributed/pipelining/microbatch.py:L493` | Given a list of chunks, merge them into a single value according to |
| `torch.distributed.pipelining.microbatch.split_args_kwargs_into_chunks` | function | 是 | L2-深度集成 | `torch/distributed/pipelining/microbatch.py:L378` | Given a sequence of args and kwargs, split them into a number of chunks |
| `torch.distributed.pipelining.pipe_split` | function | 是 | 否 | `torch/distributed/pipelining/_IR.py:L363` | pipe_split is a special operator that is used to mark the boundary between |
| `torch.distributed.pipelining.pipeline` | function | 是 | 否 | `torch/distributed/pipelining/_IR.py:L1247` | Split a module based on a specification. |
| `torch.distributed.pipelining.schedules.PipelineActivationLiveness` | class | 是 | 否 | `torch/distributed/pipelining/schedules.py:L4878` | Reusable activation slots derived from a pipeline schedule. |
| `torch.distributed.pipelining.schedules.PipelineScheduleMulti` | class | 是 | 否 | `torch/distributed/pipelining/schedules.py:L2636` | Base class for multi-stage schedules. |
| `torch.distributed.pipelining.schedules.PipelineScheduleSingle` | class | 是 | 否 | `torch/distributed/pipelining/schedules.py:L1036` | Base class for single-stage schedules. |
| `torch.distributed.pipelining.schedules.Schedule1F1B` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/schedules.py:L1415` | The 1F1B schedule. |
| `torch.distributed.pipelining.schedules.ScheduleDualPipeV` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/schedules.py:L4626` | The DualPipeV schedule. A more efficient schedule variant based on the |
| `torch.distributed.pipelining.schedules.ScheduleGPipe` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/schedules.py:L1281` | The GPipe schedule. |
| `torch.distributed.pipelining.schedules.ScheduleInterleaved1F1B` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/schedules.py:L4048` | The Interleaved 1F1B schedule. |
| `torch.distributed.pipelining.schedules.ScheduleInterleavedZeroBubble` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/schedules.py:L4192` | The Interleaved Zero Bubble schedule. |
| `torch.distributed.pipelining.schedules.ScheduleLoopedBFS` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/schedules.py:L3797` | Breadth-First Pipeline Parallelism. |
| `torch.distributed.pipelining.schedules.ScheduleZBVZeroBubble` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/schedules.py:L4408` | The Zero Bubble schedule (ZBV variant). |
| `torch.distributed.pipelining.schedules.analyze_pipeline_activation_liveness` | function | 是 | 否 | `torch/distributed/pipelining/schedules.py:L5027` | Analyze activation lifetimes and assign reusable pipeline slots. |
| `torch.distributed.pipelining.schedules.get_schedule_class` | function | 是 | 否 | `torch/distributed/pipelining/schedules.py:L5220` | Maps a schedule name (case insensitive) to its corresponding class object. |
| `torch.distributed.pipelining.stage.PipelineStage` | class | 是 | L2-深度集成 | `torch/distributed/pipelining/stage.py:L1885` | A pipeline stage for pipeline parallelism with sequential model partitioning. |
| `torch.distributed.pipelining.stage.build_stage` | function | 是 | L2-深度集成 | `torch/distributed/pipelining/stage.py:L1855` | Create a pipeline stage given a stage_module to be wrapped by this stage |

#### `torch.distributed.rendezvous` （共 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.rendezvous.register_rendezvous_handler` | function | 是 | 否 | `torch/distributed/rendezvous.py:L25` | Register a new rendezvous handler. |

#### `torch.distributed.rpc` （共 31 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.rpc.BackendType` | constant | 是 | 否 | `torch/distributed/rpc/backend_registry.py:L43` |  |
| `torch.distributed.rpc.PyRRef` | class | 是 | 否 | `torch/_C/_distributed_rpc.pyi:L51` |  |
| `torch.distributed.rpc.RpcBackendOptions` | class | 是 | 否 | `torch/_C/_distributed_rpc.pyi:L21` |  |
| `torch.distributed.rpc.TensorPipeRpcBackendOptions` | class | 是 | 否 | `torch/distributed/rpc/options.py:L50` | The backend options for |
| `torch.distributed.rpc.api.AllGatherStates` | class | 否 | 否 | `torch/distributed/rpc/api.py:L104` |  |
| `torch.distributed.rpc.api.get_worker_info` | function | 否 | 否 | `torch/distributed/rpc/api.py:L428` | Get :class:`~torch.distributed.rpc.WorkerInfo` of a given worker name. |
| `torch.distributed.rpc.api.method_factory` | function | 否 | 否 | `torch/distributed/rpc/api.py:L517` |  |
| `torch.distributed.rpc.api.remote` | function | 否 | 否 | `torch/distributed/rpc/api.py:L555` | Make a remote call to run ``func`` on worker ``to`` and return an |
| `torch.distributed.rpc.api.rpc_async` | function | 否 | 否 | `torch/distributed/rpc/api.py:L846` | Make a non-blocking RPC call to run function ``func`` on worker ``to``. RPC |
| `torch.distributed.rpc.api.rpc_sync` | function | 否 | 否 | `torch/distributed/rpc/api.py:L772` | Make a blocking RPC call to run function ``func`` on worker ``to``. RPC |
| `torch.distributed.rpc.api.shutdown` | function | 否 | 否 | `torch/distributed/rpc/api.py:L327` | Perform a shutdown of the RPC agent, and then destroy the RPC agent. This |
| `torch.distributed.rpc.backend_registry.BackendValue` | constant | 否 | 否 | `torch/distributed/rpc/backend_registry.py:L24` |  |
| `torch.distributed.rpc.backend_registry.backend_registered` | function | 是 | 否 | `torch/distributed/rpc/backend_registry.py:L51` | Checks if backend_name is registered as an RPC backend. |
| `torch.distributed.rpc.backend_registry.construct_rpc_backend_options` | function | 否 | 否 | `torch/distributed/rpc/backend_registry.py:L102` |  |
| `torch.distributed.rpc.backend_registry.init_backend` | function | 否 | 否 | `torch/distributed/rpc/backend_registry.py:L113` |  |
| `torch.distributed.rpc.backend_registry.register_backend` | function | 是 | 否 | `torch/distributed/rpc/backend_registry.py:L64` | Registers a new RPC backend. |
| `torch.distributed.rpc.constants.DEFAULT_INIT_METHOD` | constant | 否 | 否 | `torch/distributed/rpc/constants.py:L13` |  |
| `torch.distributed.rpc.constants.DEFAULT_NUM_WORKER_THREADS` | constant | 否 | 否 | `torch/distributed/rpc/constants.py:L17` |  |
| `torch.distributed.rpc.constants.DEFAULT_PROCESS_GROUP_TIMEOUT` | constant | 否 | 否 | `torch/distributed/rpc/constants.py:L20` |  |
| `torch.distributed.rpc.constants.DEFAULT_RPC_TIMEOUT_SEC` | constant | 否 | 否 | `torch/distributed/rpc/constants.py:L12` |  |
| `torch.distributed.rpc.constants.DEFAULT_SHUTDOWN_TIMEOUT` | constant | 否 | 否 | `torch/distributed/rpc/constants.py:L14` |  |
| `torch.distributed.rpc.constants.UNSET_RPC_TIMEOUT` | constant | 否 | 否 | `torch/distributed/rpc/constants.py:L22` |  |
| `torch.distributed.rpc.functions.async_execution` | function | 是 | 否 | `torch/distributed/rpc/functions.py:L5` | A decorator for a function indicating that the return value of the function |
| `torch.distributed.rpc.init_rpc` | function | 否 | 否 | `torch/distributed/rpc/__init__.py:L93` | Initializes RPC primitives such as the local RPC agent |
| `torch.distributed.rpc.internal.PythonUDF` | constant | 否 | 否 | `torch/distributed/rpc/internal.py:L285` |  |
| `torch.distributed.rpc.internal.RPCExecMode` | enum | 否 | 否 | `torch/distributed/rpc/internal.py:L25` |  |
| `torch.distributed.rpc.internal.RemoteException` | exception | 否 | 否 | `torch/distributed/rpc/internal.py:L286` |  |
| `torch.distributed.rpc.internal.deserialize` | function | 否 | 否 | `torch/distributed/rpc/internal.py:L194` |  |
| `torch.distributed.rpc.internal.serialize` | function | 否 | 否 | `torch/distributed/rpc/internal.py:L190` |  |
| `torch.distributed.rpc.is_available` | function | 否 | 否 | `torch/distributed/rpc/__init__.py:L24` |  |
| `torch.distributed.rpc.rref_proxy.RRefProxy` | class | 否 | 否 | `torch/distributed/rpc/rref_proxy.py:L71` |  |

#### `torch.distributed.run` （共 10 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.run.config_from_args` | function | 是 | 否 | `torch/distributed/run.py:L948` |  |
| `torch.distributed.run.determine_local_world_size` | function | 是 | 否 | `torch/distributed/run.py:L853` |  |
| `torch.distributed.run.get_args_parser` | function | 否 | 否 | `torch/distributed/run.py:L483` | Parse the command line options. |
| `torch.distributed.run.get_rdzv_endpoint` | function | 否 | 否 | `torch/distributed/run.py:L898` |  |
| `torch.distributed.run.get_use_env` | function | 否 | 否 | `torch/distributed/run.py:L904` | Retrieve ``use_env`` from the args. |
| `torch.distributed.run.main` | function | 是 | 否 | `torch/distributed/run.py:L1136` |  |
| `torch.distributed.run.parse_args` | function | 是 | 否 | `torch/distributed/run.py:L834` |  |
| `torch.distributed.run.parse_min_max_nnodes` | function | 是 | 否 | `torch/distributed/run.py:L839` |  |
| `torch.distributed.run.run` | function | 是 | 否 | `torch/distributed/run.py:L1095` |  |
| `torch.distributed.run.run_script_path` | function | 是 | 否 | `torch/distributed/run.py:L1082` | Run the provided `training_script` from within this interpreter. |

#### `torch.distributed.tensor` （共 32 个，含 DTensor 相关 32 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.distributed.tensor.DTensor` | class | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L356` | ``DTensor`` (Distributed Tensor) is a subclass of ``torch.Tensor`` that provides single-device like |
| `torch.distributed.tensor.debug.CommDebugMode` | class | 是 | L1-核心原生 | `torch/distributed/tensor/debug/_comm_mode.py:L225` | functional collectives within its context. It does this using a |
| `torch.distributed.tensor.debug.visualize_sharding` | function | 是 | L1-核心原生 | `torch/distributed/tensor/debug/_visualize_sharding.py:L155` | Visualizes sharding in the terminal for :class:`DTensor` that are 1D or 2D. |
| `torch.distributed.tensor.distribute_module` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1151` | Convert a module's parameters/buffers to :class:`DTensor` s, and optionally |
| `torch.distributed.tensor.distribute_tensor` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L939` | Distribute a leaf ``torch.Tensor`` (i.e. nn.Parameter/buffers) to the ``device_mesh`` according |
| `torch.distributed.tensor.empty` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1567` | Returns a :class:`DTensor` filled with uninitialized data. The shape of the :class:`DTensor` |
| `torch.distributed.tensor.experimental.context_parallel` | context_manager | 是 | L1-核心原生 | `torch/distributed/tensor/experimental/_context_parallel/_attention.py:L1541` | ``context_parallel`` is an experimental API to enable context |
| `torch.distributed.tensor.experimental.implicit_replication` | context_manager | 是 | L1-核心原生 | `torch/distributed/tensor/experimental/__init__.py:L15` | This context manager allows :class:`DTensor` to implicitly treat all non-DTensors (``torch.Tensor``) |
| `torch.distributed.tensor.experimental.local_map` | function | 是 | L1-核心原生 | `torch/distributed/tensor/experimental/_func_map.py:L218` | to a function that is written to be applied on ``torch.Tensor`` s. It is done by extracting |
| `torch.distributed.tensor.experimental.register_sharding` | function | 是 | L1-核心原生 | `torch/distributed/tensor/experimental/_register_sharding.py:L23` | strategies for an operator when the tensor inputs and outputs are DTensor. |
| `torch.distributed.tensor.full` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1610` | Returns a :class:`DTensor` filled with ``fill_value`` according to ``device_mesh`` and |
| `torch.distributed.tensor.linspace` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1657` | Returns a :class:`DTensor` of size ``steps`` whose values are evenly spaced from |
| `torch.distributed.tensor.logspace` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1726` | Returns a :class:`DTensor` of size ``steps`` whose values are evenly spaced from |
| `torch.distributed.tensor.ones` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1524` | Returns a :class:`DTensor` filled with the scalar value 1, with the shape defined |
| `torch.distributed.tensor.parallel.ColwiseParallel` | class | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/style.py:L45` | Partition a compatible nn.Module in a column-wise fashion. Currently supports nn.Linear and nn.Embedding. |
| `torch.distributed.tensor.parallel.ParallelStyle` | class | 否 | L1-核心原生 | `torch/distributed/tensor/parallel/style.py:L31` | The parallel style contract defines how the module or submodule should be parallelized. |
| `torch.distributed.tensor.parallel.PrepareModuleInput` | class | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/style.py:L442` | Configure the nn.Module's inputs to convert the input tensors of the nn.Module to DTensors at runtime according to |
| `torch.distributed.tensor.parallel.PrepareModuleInputOutput` | class | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/style.py:L717` | Configure the nn.Module's inputs (and outputs) to convert the input tensors (and output tensors, respectively) of the nn.Module |
| `torch.distributed.tensor.parallel.PrepareModuleOutput` | class | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/style.py:L607` | Configure the nn.Module's outputs to convert the output tensors of the nn.Module to DTensors at runtime according to |
| `torch.distributed.tensor.parallel.RowwiseParallel` | class | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/style.py:L186` | Partition a compatible nn.Module in a row-wise fashion. Currently supports nn.Linear and nn.Embedding. |
| `torch.distributed.tensor.parallel.SequenceParallel` | class | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/style.py:L339` | SequenceParallel replicates a compatible ``nn.Module`` parameters and runs the sharded computation with |
| `torch.distributed.tensor.parallel.fsdp.DTensorExtensions` | class | 否 | L1-核心原生 | `torch/distributed/tensor/parallel/fsdp.py:L327` | DTensorExtension is the TensorFlattener extension needed for 2D FSDP + TP. |
| `torch.distributed.tensor.parallel.input_reshard.input_reshard` | function | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/input_reshard.py:L15` | Register hooks to an nn.Module for input resharding, enabling sharding and restoration during backward computation. |
| `torch.distributed.tensor.parallel.loss_parallel` | context_manager | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/loss.py:L31` | A context manager that enables loss parallelism, where efficient parallelized loss computation |
| `torch.distributed.tensor.parallel.parallelize_module` | function | 是 | L1-核心原生 | `torch/distributed/tensor/parallel/api.py:L14` | Apply Tensor Parallelism in PyTorch by parallelizing modules or sub-modules based on a user-specified plan. |
| `torch.distributed.tensor.placement_types.Partial` | class | 是 | L1-核心原生 | `torch/distributed/tensor/placement_types.py:L1762` | DTensor 核心构造/Placement/分片原语（torch/distributed/tensor/placement_types.py:L1762） |
| `torch.distributed.tensor.placement_types.Placement` | class | 是 | L1-核心原生 | `torch/_C/_distributed.pyi:L3` | DTensor 核心构造/Placement/分片原语（torch/_C/_distributed.pyi:L3） |
| `torch.distributed.tensor.placement_types.Replicate` | class | 是 | L1-核心原生 | `torch/distributed/tensor/placement_types.py:L1697` | The ``Replicate()`` placement describes the DTensor replicating on a corresponding |
| `torch.distributed.tensor.placement_types.Shard` | class | 是 | L1-核心原生 | `torch/distributed/tensor/placement_types.py:L162` | The ``Shard(dim)`` placement describes the DTensor sharding on tensor dimension |
| `torch.distributed.tensor.rand` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1799` | Returns a :class:`DTensor` filled with random numbers from a uniform distribution |
| `torch.distributed.tensor.randn` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1843` | Returns a :class:`DTensor` filled with random numbers from a normal distribution |
| `torch.distributed.tensor.zeros` | function | 是 | L1-核心原生 | `torch/distributed/tensor/_api.py:L1887` | Returns a :class:`DTensor` filled with the scalar value 0. |

### 3.3 关键半公开 / 实验 `_` 子模块 API（共 210 个）

> 以下 `_` 开头子模块虽非稳定公开 API，但被 FSDP2 / DTensor / TorchTitan / PTA 频繁引用或用于 DTensor 底层/调试，单独列出以便检索。

#### `torch.distributed._composable` （共 11 个，含 DTensor 相关 5 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._composable.checkpoint` | function | 否 | `torch/distributed/_composable/checkpoint_activation.py:L38` | This is a composable activation checkpointing API. Unlike functional |
| `torch.distributed._composable.contract` | function | 否 | `torch/distributed/_composable/contract.py:L45` | Decorate a function as a composable distributed API, where the first |
| `torch.distributed._composable.contract.REGISTRY_KEY` | constant | 否 | `torch/distributed/_composable/contract.py:L24` |  |
| `torch.distributed._composable.contract.RegistryItem` | class | 否 | `torch/distributed/_composable/contract.py:L31` |  |
| `torch.distributed._composable.contract.STATE_KEY` | constant | 否 | `torch/distributed/_composable/contract.py:L23` |  |
| `torch.distributed._composable.contract.generate_state_key` | function | 否 | `torch/distributed/_composable/contract.py:L19` |  |
| `torch.distributed._composable.replicate` | function | L2-深度集成 | `torch/distributed/_composable/replicate.py:L182` | Replicates a module |
| `torch.distributed._composable.replicate.DDP` | class | L2-深度集成 | `torch/distributed/_composable/replicate.py:L155` | Composable Replicate（DDP/FSDP2 风格），支持 DeviceMesh 及 DTensor 本地化处理（torch/distributed/_composable/replicate.py:L155） |
| `torch.distributed._composable.replicate_with_fsdp.ReplicateModule` | class | L2-深度集成 | `torch/distributed/_composable/replicate_with_fsdp.py:L181` | Composable Replicate（DDP/FSDP2 风格），支持 DeviceMesh 及 DTensor 本地化处理（torch/distributed/_composable/replicate_with_fsdp.py:L181） |
| `torch.distributed._composable.replicate_with_fsdp.is_composable_with_replicate` | function | L2-深度集成 | `torch/distributed/_composable/replicate_with_fsdp.py:L187` | Composable Replicate（DDP/FSDP2 风格），支持 DeviceMesh 及 DTensor 本地化处理（torch/distributed/_composable/replicate_with_fsdp.py:L187） |
| `torch.distributed._composable.replicate_with_fsdp.replicate` | function | L2-深度集成 | `torch/distributed/_composable/replicate_with_fsdp.py:L109` | Replicates a module |

#### `torch.distributed._functional_collectives` （共 57 个，含 DTensor 相关 57 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._functional_collectives.AsyncCollectiveTensor` | class | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1180` | A Tensor wrapper subclass that is used to trigger a call to wait |
| `torch.distributed._functional_collectives.RANK_TYPES` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L95` | 函数式集合通信原语，显式接受 DeviceMesh/(DeviceMesh, dim) 并为 DTensor redistribute 底层引擎（torch/distributed/_functional_collectives.py:L95） |
| `torch.distributed._functional_collectives.REDUCE_OP_TO_STR` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1866` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1866） |
| `torch.distributed._functional_collectives.all_gather_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1922` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1922） |
| `torch.distributed._functional_collectives.all_gather_into_tensor_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L789` | Backward for all_gather_into_tensor: reduce_scatter with sum. |
| `torch.distributed._functional_collectives.all_gather_into_tensor_coalesced` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L520` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L520） |
| `torch.distributed._functional_collectives.all_gather_into_tensor_coalesced_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1044` | Backward for all_gather_into_tensor_coalesced: reduce_scatter each gradient. |
| `torch.distributed._functional_collectives.all_gather_into_tensor_coalesced_setup_context` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1072` | Setup context for all_gather_into_tensor_coalesced backward. |
| `torch.distributed._functional_collectives.all_gather_into_tensor_setup_context` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L817` | Setup context for all_gather_into_tensor backward. |
| `torch.distributed._functional_collectives.all_gather_single` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L201` | Gather tensor data across from all machines and concatenate over ``gather_dim``. |
| `torch.distributed._functional_collectives.all_gather_single_autograd` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L247` | Gather tensor data across from all machines and concatenate over ``gather_dim``. |
| `torch.distributed._functional_collectives.all_gather_single_coalesced` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L440` | Gather a list of tensors across from all machines. |
| `torch.distributed._functional_collectives.all_gather_tensor` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L337` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L337） |
| `torch.distributed._functional_collectives.all_gather_tensor_autograd` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L353` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L353） |
| `torch.distributed._functional_collectives.all_gather_tensor_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1829` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1829） |
| `torch.distributed._functional_collectives.all_reduce` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L169` | Reduces the tensor data across all machines in such a way that all get |
| `torch.distributed._functional_collectives.all_reduce_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L722` | Backward for all_reduce: all_reduce with same reduce_op. |
| `torch.distributed._functional_collectives.all_reduce_coalesced` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L403` | Reduces a list of tensors across all machines in such a way that all get |
| `torch.distributed._functional_collectives.all_reduce_coalesced_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L964` | Backward for all_reduce_coalesced: all_reduce each gradient. |
| `torch.distributed._functional_collectives.all_reduce_coalesced_setup_context` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1021` | Setup context for all_reduce_coalesced backward. |
| `torch.distributed._functional_collectives.all_reduce_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1878` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1878） |
| `torch.distributed._functional_collectives.all_reduce_setup_context` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L767` | Setup context for all_reduce backward. |
| `torch.distributed._functional_collectives.all_to_all_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1895` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1895） |
| `torch.distributed._functional_collectives.all_to_all_single` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L568` | Each process splits input tensor and then scatters the split list |
| `torch.distributed._functional_collectives.all_to_all_single_autograd` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L621` | Same as all_to_all_single but supports autograd. |
| `torch.distributed._functional_collectives.all_to_all_single_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L894` | Backward for all_to_all_single: all_to_all with reversed split sizes. |
| `torch.distributed._functional_collectives.all_to_all_single_setup_context` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L922` | Setup context for all_to_all_single backward. |
| `torch.distributed._functional_collectives.allow_inflight_collective_as_graph_input_ctx` | context_manager | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1540` | Context manager to temporarily set whether inflight collectives are allowed as torch.compile graph inputs. |
| `torch.distributed._functional_collectives.batch_p2p_ops_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L2038` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L2038） |
| `torch.distributed._functional_collectives.broadcast` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L153` | Broadcasts the tensor to all processes in the given process group. |
| `torch.distributed._functional_collectives.irecv_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L2012` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L2012） |
| `torch.distributed._functional_collectives.is_torchdynamo_compiling` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L35` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L35） |
| `torch.distributed._functional_collectives.isend_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1983` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1983） |
| `torch.distributed._functional_collectives.legacy_lib` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1779` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1779） |
| `torch.distributed._functional_collectives.legacy_lib_impl` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1780` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1780） |
| `torch.distributed._functional_collectives.lib_impl` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1718` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1718） |
| `torch.distributed._functional_collectives.lib_impl_autograd` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1754` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1754） |
| `torch.distributed._functional_collectives.my_module` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1796` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1796） |
| `torch.distributed._functional_collectives.ops_defs` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1781` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1781） |
| `torch.distributed._functional_collectives.permute_tensor` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1149` | Permutes the elements of the tensor according to the given source/destination pairs. `src_dst` should |
| `torch.distributed._functional_collectives.reduce_scatter_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1957` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1957） |
| `torch.distributed._functional_collectives.reduce_scatter_single` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L267` | Reduces the tensor data across all machines in such a way that all get |
| `torch.distributed._functional_collectives.reduce_scatter_single_autograd` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L309` | Reduces the tensor data across all machines in such a way that all get |
| `torch.distributed._functional_collectives.reduce_scatter_single_coalesced` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L469` | Reduces a list of tensors across all machines in such a way that all get |
| `torch.distributed._functional_collectives.reduce_scatter_tensor` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L369` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L369） |
| `torch.distributed._functional_collectives.reduce_scatter_tensor_autograd` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L386` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L386） |
| `torch.distributed._functional_collectives.reduce_scatter_tensor_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L838` | Backward for reduce_scatter_tensor: all_gather. |
| `torch.distributed._functional_collectives.reduce_scatter_tensor_coalesced` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L533` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L533） |
| `torch.distributed._functional_collectives.reduce_scatter_tensor_coalesced_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1093` | Backward for reduce_scatter_tensor_coalesced: all_gather each gradient. |
| `torch.distributed._functional_collectives.reduce_scatter_tensor_coalesced_setup_context` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1127` | Setup context for reduce_scatter_tensor_coalesced backward. |
| `torch.distributed._functional_collectives.reduce_scatter_tensor_inplace` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L1847` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L1847） |
| `torch.distributed._functional_collectives.reduce_scatter_tensor_setup_context` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L872` | Setup context for reduce_scatter_tensor backward. |
| `torch.distributed._functional_collectives.traceable_collective_remaps` | constant | L3-显式适配 | `torch/distributed/_functional_collectives.py:L2161` | DTensor 底层函数式集合通信子模块成员（torch/distributed/_functional_collectives.py:L2161） |
| `torch.distributed._functional_collectives.wait_tensor` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L137` | Wait on a tensor returned by the collectives ops. |
| `torch.distributed._functional_collectives.wait_tensor_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L640` | Backward for wait_tensor: identity (no-op). |
| `torch.distributed._functional_collectives.wait_tensors` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L146` | Wait on tensors returned by the same multi-output collective. |
| `torch.distributed._functional_collectives.wait_tensors_backward` | function | L3-显式适配 | `torch/distributed/_functional_collectives.py:L661` | Backward for wait_tensors: identity (no-op), matching wait_tensor. |

#### `torch.distributed._local_tensor` （共 14 个，含 DTensor 相关 14 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._local_tensor.LocalIntNode` | class | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L423` | Like a LocalTensor, but for an int. We can't use a 0D tensor to represent this |
| `torch.distributed._local_tensor.LocalRunnerMode` | class | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L2001` | A class for running multiple SPMD functions concurrently, however at any point |
| `torch.distributed._local_tensor.LocalTensor` | class | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L922` | LocalTensor is a Tensor subclass that simulates a tensor distributed across multiple SPMD |
| `torch.distributed._local_tensor.LocalTensorMode` | class | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1227` | A TorchDispatchMode that simulates SPMD (Single Program, Multiple Data) execution |
| `torch.distributed._local_tensor.enabled_local_tensor_mode` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1811` | Returns the current active LocalTensorMode only if it's enabled. |
| `torch.distributed._local_tensor.get_generator_seed_for_device_type` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1930` | Gets the generator seed for a specific device type, handling LocalTensor mode appropriately. |
| `torch.distributed._local_tensor.get_local_tensor_mode_list` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1196` | LocalTensor 单机多卡 DTensor 仿真 API（torch/distributed/_local_tensor/__init__.py:L1196） |
| `torch.distributed._local_tensor.local_tensor_mode` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1794` | Returns the current active LocalTensorMode if one exists. |
| `torch.distributed._local_tensor.maybe_disable_local_tensor_mode` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1898` | Context manager that disables LocalTensorMode for the duration of the context. |
| `torch.distributed._local_tensor.maybe_enable_local_tracker` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1906` | Returns a context manager for LocalTensor-mode RNG tracking if local tensor mode is enabled. |
| `torch.distributed._local_tensor.maybe_run_for_local_tensor` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1827` | Decorator that ensures a function is executed for each local tensor shard |
| `torch.distributed._local_tensor.rank_map` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1862` | Creates a tensor by mapping a callback over the current rank. |
| `torch.distributed._local_tensor.reconcile_args` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1767` | Reconciles arguments by converting any LocalTensor instances in the input |
| `torch.distributed._local_tensor.tensor_map` | function | L1-核心原生 | `torch/distributed/_local_tensor/__init__.py:L1877` | Transforms a tensor by mapping a callback over the current rank and its |

#### `torch.distributed._shard` （共 17 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._shard.load_with_process_group` | context_manager | 否 | `torch/distributed/_shard/api.py:L135` | Context manager to set the process group with which to load a ShardedTensor. |
| `torch.distributed._shard.shard_module` | function | 否 | `torch/distributed/_shard/api.py:L225` | Shards a given module according to the provided sharding `plan`. This method |
| `torch.distributed._shard.shard_parameter` | function | 否 | `torch/distributed/_shard/api.py:L76` | Given a :class:`torch.nn.Module`, a ``param_name`` for a parameter in that |
| `torch.distributed._shard.sharded_optim.ShardedOptimizer` | class | 否 | `torch/distributed/_shard/sharded_optim/api.py:L10` |  |
| `torch.distributed._shard.sharded_optim.named_params_with_sharded_tensor` | function | 否 | `torch/distributed/_shard/sharded_optim/__init__.py:L10` | Returns an iterator over module parameters (together with the |
| `torch.distributed._shard.sharded_tensor.metadata.MEM_FORMAT_ENCODING` | enum | 否 | `torch/distributed/_shard/sharded_tensor/metadata.py:L10` |  |
| `torch.distributed._shard.sharded_tensor.reshard.build_reshard_metadata` | function | 否 | `torch/distributed/_shard/sharded_tensor/reshard.py:L42` | Based the given sharding spec, we calculate the offset and local shard size. |
| `torch.distributed._shard.sharded_tensor.reshard.get_idx_from_placements` | function | 否 | `torch/distributed/_shard/sharded_tensor/reshard.py:L18` | Return the position of the current rank in the given placements. |
| `torch.distributed._shard.sharded_tensor.reshard.reshard_local_shard` | function | 否 | `torch/distributed/_shard/sharded_tensor/reshard.py:L151` | Reshard a sharded tensor given the ``resharding_spec``. When the reshard dim is |
| `torch.distributed._shard.sharded_tensor.reshard.reshuffle_local_shard` | function | 否 | `torch/distributed/_shard/sharded_tensor/reshard.py:L82` | Reshuffle the local shard directly when the reshard dim is same as the original |
| `torch.distributed._shard.sharded_tensor.utils.build_global_metadata` | function | 否 | `torch/distributed/_shard/sharded_tensor/utils.py:L207` |  |
| `torch.distributed._shard.sharded_tensor.utils.build_metadata_from_local_shards` | function | 否 | `torch/distributed/_shard/sharded_tensor/utils.py:L115` |  |
| `torch.distributed._shard.sharded_tensor.utils.recalc_global_sharded_tensor_metadata` | function | 否 | `torch/distributed/_shard/sharded_tensor/utils.py:L283` |  |
| `torch.distributed._shard.sharder.Sharder` | class | 否 | `torch/distributed/_shard/sharder.py:L6` | This is an interface which allows user to create more advanced |
| `torch.distributed._shard.sharding_plan.ShardingPlan` | class | 否 | `torch/distributed/_shard/sharding_plan/api.py:L10` | Representation of a sharding plan, describes how to shard a module |
| `torch.distributed._shard.sharding_plan.ShardingPlanner` | class | 否 | `torch/distributed/_shard/sharding_plan/api.py:L69` | Default ShardingPlanner interface, can be extended and |
| `torch.distributed._shard.sharding_spec.api.custom_sharding_spec_op` | function | 否 | `torch/distributed/_shard/sharding_spec/api.py:L126` | Decorator to allow custom registration of ops. |

#### `torch.distributed._sharded_tensor` （共 24 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._sharded_tensor.Shard` | class | 否 | `torch/distributed/_shard/sharded_tensor/shard.py:L9` | Container which holds the data for a shard as a Tensor and also |
| `torch.distributed._sharded_tensor.ShardMetadata` | class | 否 | `torch/distributed/_shard/metadata.py:L9` | Represents a shard of the overall Tensor including its |
| `torch.distributed._sharded_tensor.ShardedTensor` | class | 否 | `torch/distributed/_shard/sharded_tensor/api.py:L197` | ShardedTensor is a torch.Tensor subclass to represent Tensors that are sharded |
| `torch.distributed._sharded_tensor.ShardedTensorBase` | class | 否 | `torch/distributed/_shard/sharded_tensor/api.py:L77` |  |
| `torch.distributed._sharded_tensor.ShardedTensorMetadata` | class | 否 | `torch/distributed/_shard/sharded_tensor/metadata.py:L100` | Represents metadata for :class:`ShardedTensor` |
| `torch.distributed._sharded_tensor.TensorProperties` | class | 否 | `torch/distributed/_shard/sharded_tensor/metadata.py:L17` | Properties used to create :class:`Tensor` |
| `torch.distributed._sharded_tensor.allclose` | function | 否 | `torch/distributed/_shard/sharded_tensor/_ops/binary_cmp.py:L81` |  |
| `torch.distributed._sharded_tensor.constant_` | function | 否 | `torch/distributed/_shard/sharded_tensor/_ops/init.py:L108` | Fills the input ShardedTensor with the value \text{val}val. |
| `torch.distributed._sharded_tensor.custom_sharded_op_impl` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L448` | Provides a way for users to write their own custom sharded operator. This |
| `torch.distributed._sharded_tensor.empty` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L26` | Returns a :class:`ShardedTensor` filled with uninitialized data. |
| `torch.distributed._sharded_tensor.equal` | function | 否 | `torch/distributed/_shard/sharded_tensor/_ops/binary_cmp.py:L76` |  |
| `torch.distributed._sharded_tensor.full` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L189` | Creates a :class:`ShardedTensor` filled with fill_value. The tensor's dtype |
| `torch.distributed._sharded_tensor.init_from_local_shards` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L358` | Creates an :class:`ShardedTensor` from local shards and the global metadata. |
| `torch.distributed._sharded_tensor.kaiming_uniform_` | function | 否 | `torch/distributed/_shard/sharded_tensor/_ops/init.py:L65` | Fills the Tensors in tensor.local_shards with values according to the method |
| `torch.distributed._sharded_tensor.normal_` | function | 否 | `torch/distributed/_shard/sharded_tensor/_ops/init.py:L39` | Fills the Tensors in tensor.local_shards with values drawn from the normal |
| `torch.distributed._sharded_tensor.ones` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L81` | Returns a :class:`ShardedTensor` with the scalar value 1. |
| `torch.distributed._sharded_tensor.pre_load_state_dict_hook` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L426` | Pre-load state dict hook to add ShardedTensor to the module. |
| `torch.distributed._sharded_tensor.rand` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L245` | Creates a :class:`ShardedTensor` filled with random numbers from a uniform distribution |
| `torch.distributed._sharded_tensor.randn` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L301` | Creates a :class:`ShardedTensor` filled with random numbers from a uniform distribution |
| `torch.distributed._sharded_tensor.sharded_embedding` | function | 否 | `torch/distributed/_shard/sharding_spec/chunk_sharding_spec_ops/embedding.py:L19` | Handles ``__torch_function__`` dispatch for ``torch.nn.functional.embedding``. |
| `torch.distributed._sharded_tensor.sharded_embedding_bag` | function | 否 | `torch/distributed/_shard/sharding_spec/chunk_sharding_spec_ops/embedding_bag.py:L22` | Handles ``__torch_function__`` dispatch for ``torch.nn.functional.embedding_bag``. |
| `torch.distributed._sharded_tensor.state_dict_hook` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L412` | Hook to add ShardedTensor to Module's ``state_dict``. Needs to be |
| `torch.distributed._sharded_tensor.uniform_` | function | 否 | `torch/distributed/_shard/sharded_tensor/_ops/init.py:L13` | Fills the Tensor in tensor.local_shards with values drawn from the uniform |
| `torch.distributed._sharded_tensor.zeros` | function | 否 | `torch/distributed/_shard/sharded_tensor/__init__.py:L135` | Returns a :class:`ShardedTensor` filled with the scalar value 0. |

#### `torch.distributed._sharding_spec` （共 5 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._sharding_spec.ChunkShardingSpec` | class | 否 | `torch/distributed/_shard/sharding_spec/chunk_sharding_spec.py:L27` | This is a type of PlacementSpec that defines the placement as being sharded |
| `torch.distributed._sharding_spec.DevicePlacementSpec` | class | 否 | `torch/distributed/_shard/sharding_spec/api.py:L37` | Associates placement of an entity with a single device. |
| `torch.distributed._sharding_spec.EnumerableShardingSpec` | class | 否 | `torch/distributed/_shard/sharding_spec/api.py:L142` | This is a type of PlacementSpec that allows users to specify a generic |
| `torch.distributed._sharding_spec.PlacementSpec` | class | 否 | `torch/distributed/_shard/sharding_spec/api.py:L28` | Base class representing the placement of an entity. Subclasses of this |
| `torch.distributed._sharding_spec.ShardingSpec` | class | 否 | `torch/distributed/_shard/sharding_spec/api.py:L52` | Base class representing sharding specifications. |

#### `torch.distributed._state_dict_utils` （共 7 个，含 DTensor 相关 6 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._state_dict_utils.CompanionMismatch` | exception | 否 | `torch/distributed/_state_dict_utils.py:L70` |  |
| `torch.distributed._state_dict_utils._broadcast_state_dict` | function | L2-深度集成 | `torch/distributed/_state_dict_utils.py:L640` | 分布式 StateDict 工具函数，显式分支处理 DTensor 广播/聚合/分发（torch/distributed/_state_dict_utils.py:L640） |
| `torch.distributed._state_dict_utils._copy_state_dict` | function | L2-深度集成 | `torch/distributed/_state_dict_utils.py:L342` | Copies all tensors in a given state dict into a different state_dict with the |
| `torch.distributed._state_dict_utils._create_cpu_state_dict` | function | L2-深度集成 | `torch/distributed/_state_dict_utils.py:L392` | Given a state_dict, create another state_dict with the same structure and elements. |
| `torch.distributed._state_dict_utils._distribute_tensors` | function | L2-深度集成 | `torch/distributed/_state_dict_utils.py:L598` | 分布式 StateDict 工具函数，显式分支处理 DTensor 广播/聚合/分发（torch/distributed/_state_dict_utils.py:L598） |
| `torch.distributed._state_dict_utils._gather_state_dict` | function | L2-深度集成 | `torch/distributed/_state_dict_utils.py:L213` | Given a state_dict, this API gathers all the ShardedTensors or DTensors in |
| `torch.distributed._state_dict_utils._offload_state_dict_to_cpu` | function | L2-深度集成 | `torch/distributed/_state_dict_utils.py:L301` | Given a state_dict, this API offload all the tensors to CPU memory. |

#### `torch.distributed._symmetric_memory` （共 12 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._symmetric_memory.all_to_all_nd` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2640` | all_to_all_nd(input, out, scatter_dim, gather_dim, *, group) -> None |
| `torch.distributed._symmetric_memory.empty` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2191` | Similar to :func:`torch.empty()`. The returned tensor can be used by |
| `torch.distributed._symmetric_memory.get` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2442` | get(dst, hdl, peer, offset=0) -> () |
| `torch.distributed._symmetric_memory.get_backend` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2314` | Get the backend for symmetric memory allocation for a given device. If not |
| `torch.distributed._symmetric_memory.get_mem_pool` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2384` | Get the symmetric memory pool for a given device. If not found, create a new |
| `torch.distributed._symmetric_memory.get_signal_pad_size` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2361` | Get the current signal pad size for symmetric memory allocations. |
| `torch.distributed._symmetric_memory.is_nvshmem_available` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2282` | is_nvshmem_available() -> bool |
| `torch.distributed._symmetric_memory.is_symm_mem_tensor` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2624` | is_symm_mem_tensor(tensor) -> bool |
| `torch.distributed._symmetric_memory.reduce_scatter_offset` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2549` | reduce_scatter_offset(input, out, group, *, dim, offsets, dst_ranks, red_op='sum') -> None |
| `torch.distributed._symmetric_memory.rendezvous` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2254` | rendezvous(tensor, group) -> _SymmetricMemory |
| `torch.distributed._symmetric_memory.set_backend` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2300` | Set the backend for symmetric memory allocation. This is a global setting |
| `torch.distributed._symmetric_memory.set_signal_pad_size` | function | 否 | `torch/distributed/_symmetric_memory/__init__.py:L2336` | Set the signal pad size for future symmetric memory allocations. |

#### `torch.distributed._tensor` （共 4 个，含 DTensor 相关 4 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._tensor.placement_types.DTensorSpec` | class | L1-核心原生 | `torch/distributed/tensor/_dtensor_spec.py:L78` | DTensor 旧版命名空间别名（指向 torch.distributed.tensor）（torch/distributed/tensor/_dtensor_spec.py:L78） |
| `torch.distributed._tensor.placement_types.ShardOrder` | constant | L1-核心原生 | `torch/distributed/tensor/_dtensor_spec.py:L64` | DTensor 旧版命名空间别名（指向 torch.distributed.tensor）（torch/distributed/tensor/_dtensor_spec.py:L64） |
| `torch.distributed._tensor.placement_types.ShardOrderEntry` | class | L1-核心原生 | `torch/distributed/tensor/_dtensor_spec.py:L30` | Represents how a single tensor dimension is sharded across mesh dimensions. |
| `torch.distributed._tensor.placement_types.TensorMeta` | class | L1-核心原生 | `torch/distributed/tensor/_dtensor_spec.py:L67` | DTensor 旧版命名空间别名（指向 torch.distributed.tensor）（torch/distributed/tensor/_dtensor_spec.py:L67） |

#### `torch.distributed._tools` （共 34 个，含 DTensor 相关 3 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._tools.FSDPMemTracker` | class | L3-显式适配 | `torch/distributed/_tools/fsdp2_mem_tracker.py:L122` | A ``TorchDispatchMode`` based context manager that extends ``torch.distributed._tools.mem_tracker.MemTracker`` to track |
| `torch.distributed._tools.MSPS` | class | 否 | `torch/distributed/_tools/sac_estimator.py:L122` | Represents Memory and Runtime Statistics for an operator/operator group. |
| `torch.distributed._tools.MemTracker` | class | L3-显式适配 | `torch/distributed/_tools/mem_tracker.py:L324` | A TorchDispatchMode to track, categorize and attribute the tensor memory created or accessed within its context. |
| `torch.distributed._tools.MemoryTracker` | class | 否 | `torch/distributed/_tools/memory_tracker.py:L46` | Collect and plot the memory stats at operator level. |
| `torch.distributed._tools.ModTracker` | class | 否 | `torch/distributed/_tools/mod_tracker.py:L18` | ``ModTracker`` is a context manager that tracks the nn.Module hierarchy during execution |
| `torch.distributed._tools.RuntimeEstimator` | class | L3-显式适配 | `torch/distributed/_tools/runtime_estimator.py:L28` | Estimates the GPU runtime in milliseconds using various estimation methods under the ``FakeTensorMode``. |
| `torch.distributed._tools.SACEstimator` | class | 否 | `torch/distributed/_tools/sac_estimator.py:L185` | Estimates the memory and recomputation time trade-offs for applying Selective Activation Checkpointing (SAC). |
| `torch.distributed._tools.SACGreedyOrderMeta` | class | 否 | `torch/distributed/_tools/sac_estimator.py:L166` | Stores metadata for Greedy-order SAC. |
| `torch.distributed._tools.SACStats` | class | 否 | `torch/distributed/_tools/sac_estimator.py:L97` | A class for storing Activation Checkpointing statistics corresponding to a module. |
| `torch.distributed._tools.SACTradeOffStats` | class | 否 | `torch/distributed/_tools/sac_estimator.py:L142` | Stores statistics for activation-checkpointing trade-off. |
| `torch.distributed._tools.common_utils.get_untyped_storages` | function | 否 | `torch/distributed/_tools/common_utils.py:L8` | Recursively extracts untyped storages from a tensor or its subclasses. |
| `torch.distributed._tools.fake_collectives.CollectiveOp` | class | 否 | `torch/distributed/_tools/fake_collectives.py:L79` |  |
| `torch.distributed._tools.fake_collectives.c10d` | constant | 否 | `torch/distributed/_tools/fake_collectives.py:L13` |  |
| `torch.distributed._tools.fake_collectives.collective_ops` | constant | 否 | `torch/distributed/_tools/fake_collectives.py:L76` |  |
| `torch.distributed._tools.fake_collectives.functional_collectives` | constant | 否 | `torch/distributed/_tools/fake_collectives.py:L44` |  |
| `torch.distributed._tools.fake_collectives.non_functional_collectives` | constant | 否 | `torch/distributed/_tools/fake_collectives.py:L26` |  |
| `torch.distributed._tools.fake_collectives.sync_ops` | constant | 否 | `torch/distributed/_tools/fake_collectives.py:L69` |  |
| `torch.distributed._tools.ilp_utils.Graph` | class | 否 | `torch/distributed/_tools/ilp_utils.py:L194` |  |
| `torch.distributed._tools.ilp_utils.ModOrder` | class | 否 | `torch/distributed/_tools/ilp_utils.py:L18` |  |
| `torch.distributed._tools.ilp_utils.ModRuntime` | class | 否 | `torch/distributed/_tools/ilp_utils.py:L25` |  |
| `torch.distributed._tools.ilp_utils.ModStats` | class | 否 | `torch/distributed/_tools/ilp_utils.py:L30` |  |
| `torch.distributed._tools.ilp_utils.ModuleInfo` | class | 否 | `torch/distributed/_tools/ilp_utils.py:L73` |  |
| `torch.distributed._tools.ilp_utils.Node` | class | 否 | `torch/distributed/_tools/ilp_utils.py:L189` |  |
| `torch.distributed._tools.ilp_utils.aggregate_stats` | function | 否 | `torch/distributed/_tools/ilp_utils.py:L78` | Collect modulewise stats for a given model, including memory, runtime, and AC tradeoff stats. |
| `torch.distributed._tools.ilp_utils.display_bytes` | function | 否 | `torch/distributed/_tools/ilp_utils.py:L257` | return a string that represent the number of bytes in a desired unit |
| `torch.distributed._tools.ilp_utils.get_peak_memory_runtime_baseline` | function | 否 | `torch/distributed/_tools/ilp_utils.py:L270` | Get the baseline peak memory and runtime. |
| `torch.distributed._tools.ilp_utils.is_self_or_submodule` | function | 否 | `torch/distributed/_tools/ilp_utils.py:L243` | check if name_descendant is a submodule of name_ancestor, or if they are the same |
| `torch.distributed._tools.ilp_utils.is_submodule` | function | 否 | `torch/distributed/_tools/ilp_utils.py:L250` | if name_descendant is a submodule of name_ancestor, but not the same |
| `torch.distributed._tools.ilp_utils.parse_module_info` | function | 否 | `torch/distributed/_tools/ilp_utils.py:L206` | Parse module info and create a graph (tree) of modules. The graph will be |
| `torch.distributed._tools.memory_tracker.BYTES_PER_MB` | constant | 否 | `torch/distributed/_tools/memory_tracker.py:L18` |  |
| `torch.distributed._tools.memory_tracker.MemoryProfileDispatchMode` | class | 否 | `torch/distributed/_tools/memory_tracker.py:L21` | Run in ``TorchDispatchMode`` to get memory stats at operator level. |
| `torch.distributed._tools.sac_ilp.SACDecision` | enum | 否 | `torch/distributed/_tools/sac_ilp.py:L222` |  |
| `torch.distributed._tools.sac_ilp.get_optimal_checkpointing_policy_per_module` | function | 否 | `torch/distributed/_tools/sac_ilp.py:L227` | This is adapted from -- |
| `torch.distributed._tools.sac_ilp.sac_milp` | function | 否 | `torch/distributed/_tools/sac_ilp.py:L34` | MILP to decide which modules to AC and how much memory to discard. |

#### `torch.distributed._transport` （共 15 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._transport.Memory` | class | 否 | `torch/distributed/_transport/_api.py:L51` | Memory registered with a transport. |
| `torch.distributed._transport.MemoryView` | class | 否 | `torch/distributed/_transport/_api.py:L20` | A read-only view of registered memory. |
| `torch.distributed._transport.MutableMemoryView` | class | 否 | `torch/distributed/_transport/_api.py:L27` | A view explicitly permitting writes to its registered memory. |
| `torch.distributed._transport.RemoteBuffer` | class | 否 | `torch/distributed/_transport/_api.py:L35` | A backend-defined wire descriptor, excluding tensor contents/native handles. |
| `torch.distributed._transport.Transport` | class | 否 | `torch/distributed/_transport/_api.py:L65` | Base class for one-sided tensor transports. |
| `torch.distributed._transport.available_transports` | function | 否 | `torch/distributed/_transport/_registry.py:L65` | Return registered and discoverable transport names. |
| `torch.distributed._transport.new_transport` | function | 否 | `torch/distributed/_transport/_registry.py:L72` | Construct a one-sided transport, optionally restricting tensor devices. |
| `torch.distributed._transport.new_transport_rank` | function | 否 | `torch/distributed/_transport/_bootstrap.py:L22` | Construct, bind, and connect a transport through a Store. |
| `torch.distributed._transport.nixl.NIXLMemory` | class | 否 | `torch/distributed/_transport/nixl/_memory.py:L72` | A tensor registered with a NIXL transport. |
| `torch.distributed._transport.nixl.NIXLMemoryView` | class | 否 | `torch/distributed/_transport/nixl/_memory.py:L54` | A byte range in NIXL-registered memory. |
| `torch.distributed._transport.nixl.NIXLMutableMemoryView` | class | 否 | `torch/distributed/_transport/nixl/_memory.py:L66` | A writable byte range in NIXL-registered memory. |
| `torch.distributed._transport.nixl.NIXLRemoteBuffer` | class | 否 | `torch/distributed/_transport/nixl/_memory.py:L17` | A serializable descriptor for memory registered by a NIXL peer. |
| `torch.distributed._transport.nixl.NIXLTransport` | class | 否 | `torch/distributed/_transport/nixl/_transport.py:L41` | One-sided tensor transport backed by a NIXL plugin. |
| `torch.distributed._transport.register_transport` | function | 否 | `torch/distributed/_transport/_registry.py:L20` | Register a transport factory for this process. |
| `torch.distributed._transport.wait_all` | function | 否 | `torch/distributed/_transport/_work.py:L64` | Await Work futures without blocking the asyncio loop. |

#### `torch.distributed._watchdog` （共 4 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed._watchdog.cpu_timeout` | function | 否 | `torch/distributed/_watchdog.py:L480` | Schedule callback to fire after timeout unless cancelled. |
| `torch.distributed._watchdog.op_timeout` | context_manager | 否 | `torch/distributed/_watchdog.py:L499` | CPU timeout guards the block; stream timeout monitors GPU work after exit. |
| `torch.distributed._watchdog.shutdown` | function | 否 | `torch/distributed/_watchdog.py:L392` | Shut down the watchdog singleton. After this, _get_watchdog() creates a fresh instance. |
| `torch.distributed._watchdog.stream_timeout` | function | 否 | `torch/distributed/_watchdog.py:L461` | Record a CUDA event and fire callback if the stream hasn't completed by deadline. |

#### `torch.distributed.distributed_c10d` （共 4 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed.distributed_c10d._get_reconfigure_handle` | function | 否 | `torch/distributed/distributed_c10d.py:L8194` | Return an opaque reconfigure handle for ``group``. |
| `torch.distributed.distributed_c10d._reconfigure` | function | 否 | `torch/distributed/distributed_c10d.py:L8212` | Reconfigure ``group`` with a new set of peers for fault tolerance. |
| `torch.distributed.distributed_c10d._supports_reconfigure` | function | 否 | `torch/distributed/distributed_c10d.py:L8179` | Return whether ``group`` supports the reconfigure-based fault tolerance API. |
| `torch.distributed.distributed_c10d._time_estimator` | context_manager | 否 | `torch/distributed/distributed_c10d.py:L3843` | _time_estimator(group=None, device=None) -> Iterator[_TimeEstimator] |

#### `torch.distributed.tensor` （共 2 个，含 DTensor 相关 2 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.distributed.tensor.placement_types._MaskPartial` | class | L1-核心原生 | `torch/distributed/tensor/placement_types.py:L1893` | A partial mask placement devised for rowwise sharded embedding op, where we need |
| `torch.distributed.tensor.placement_types._StridedShard` | class | L1-核心原生 | `torch/distributed/tensor/placement_types.py:L823` | _StridedShard was originally introduced to support 2D FSDP2 + TP sharding where the tensor |


---

## 4. 工具类全量 API 清单：torch.utils（`torch.utils.*`）

### 4.1 公开 API 子模块概览（共 444 个公开 API）

| 子模块 | API 数 | 官方文档收录 | 涉及 DTensor (L1-L3) | 机制协同 (L4) |
|---|---:|---:|---:|---:|
| `torch.utils` | 5 | 3 | 0 | 1 |
| `torch.utils.backcompat` | 3 | 0 | 0 | 0 |
| `torch.utils.backend_registration` | 2 | 2 | 0 | 0 |
| `torch.utils.benchmark` | 40 | 12 | 0 | 0 |
| `torch.utils.bundled_inputs` | 7 | 0 | 0 | 0 |
| `torch.utils.checkpoint` | 17 | 9 | 0 | 3 |
| `torch.utils.collect_env` | 42 | 8 | 0 | 0 |
| `torch.utils.cpp_extension` | 16 | 10 | 0 | 0 |
| `torch.utils.data` | 140 | 18 | 0 | 0 |
| `torch.utils.debug_log` | 1 | 0 | 0 | 0 |
| `torch.utils.dlpack` | 4 | 3 | 0 | 0 |
| `torch.utils.file_baton` | 1 | 0 | 0 | 0 |
| `torch.utils.flop_counter` | 12 | 12 | 0 | 0 |
| `torch.utils.hipify` | 94 | 26 | 0 | 0 |
| `torch.utils.hooks` | 4 | 1 | 0 | 1 |
| `torch.utils.jit` | 10 | 4 | 0 | 0 |
| `torch.utils.mkldnn` | 1 | 0 | 0 | 0 |
| `torch.utils.mobile_optimizer` | 3 | 2 | 0 | 0 |
| `torch.utils.model_dump` | 6 | 2 | 0 | 0 |
| `torch.utils.module_tracker` | 1 | 1 | 0 | 0 |
| `torch.utils.serialization` | 2 | 0 | 0 | 0 |
| `torch.utils.show_pickle` | 4 | 0 | 0 | 0 |
| `torch.utils.tensorboard` | 23 | 1 | 0 | 0 |
| `torch.utils.throughput_benchmark` | 2 | 1 | 0 | 0 |
| `torch.utils.weak` | 4 | 1 | 0 | 0 |

### 4.2 公开 API 完整明细

#### `torch.utils` （共 5 个，机制协同 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.ThroughputBenchmark` | class | 否 | 否 | `torch/utils/throughput_benchmark.py:L61` | This class is a wrapper around a c++ component throughput_benchmark::ThroughputBenchmark. |
| `torch.utils.cmake_prefix_path` | constant | 否 | 否 | `torch/utils/__init__.py:L32` |  |
| `torch.utils.get_cpp_backtrace` | function | 是 | 否 | `torch/utils/cpp_backtrace.py:L4` | Return a string containing the C++ stack trace of the current thread. |
| `torch.utils.set_module` | function | 是 | 否 | `torch/utils/__init__.py:L23` | Set the module attribute on a python object for a given object for nicer printing |
| `torch.utils.swap_tensors` | function | 是 | L4-机制协同 | `torch/utils/__init__.py:L35` | This function swaps the content of the two Tensor objects. |

#### `torch.utils.backcompat` （共 3 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.backcompat.Warning` | class | 否 | 否 | `torch/utils/backcompat/__init__.py:L10` |  |
| `torch.utils.backcompat.broadcast_warning` | constant | 否 | 否 | `torch/utils/backcompat/__init__.py:L24` |  |
| `torch.utils.backcompat.keepdim_warning` | constant | 否 | 否 | `torch/utils/backcompat/__init__.py:L27` |  |

#### `torch.utils.backend_registration` （共 2 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.backend_registration.generate_methods_for_privateuse1_backend` | function | 是 | 否 | `torch/utils/backend_registration.py:L416` | Automatically generate attributes and methods for the custom backend after rename privateuse1 backend. |
| `torch.utils.backend_registration.rename_privateuse1_backend` | function | 是 | 否 | `torch/utils/backend_registration.py:L76` | Rename the privateuse1 backend device to make it more convenient to use as a device name within PyTorch APIs. |

#### `torch.utils.benchmark` （共 40 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.benchmark.CallgrindStats` | class | 是 | 否 | `torch/utils/benchmark/utils/valgrind_wrapper/timer_interface.py:L170` | Top level container for Callgrind results collected by Timer. |
| `torch.utils.benchmark.Colorize` | enum | 否 | 否 | `torch/utils/benchmark/utils/compare.py:L21` |  |
| `torch.utils.benchmark.Compare` | class | 是 | 否 | `torch/utils/benchmark/utils/compare.py:L269` | Helper class for displaying the results of many measurements in a |
| `torch.utils.benchmark.CopyIfCallgrind` | class | 否 | 否 | `torch/utils/benchmark/utils/valgrind_wrapper/timer_interface.py:L313` | Signal that a global may be replaced with a deserialized copy. |
| `torch.utils.benchmark.FunctionCount` | class | 否 | 否 | `torch/utils/benchmark/utils/valgrind_wrapper/timer_interface.py:L38` |  |
| `torch.utils.benchmark.FunctionCounts` | class | 是 | 否 | `torch/utils/benchmark/utils/valgrind_wrapper/timer_interface.py:L45` | Container for manipulating Callgrind results. |
| `torch.utils.benchmark.FuzzedParameter` | class | 否 | 否 | `torch/utils/benchmark/utils/fuzzer.py:L23` | Specification for a parameter to be generated during fuzzing. |
| `torch.utils.benchmark.FuzzedSparseTensor` | class | 否 | 否 | `torch/utils/benchmark/utils/sparse_fuzzer.py:L7` |  |
| `torch.utils.benchmark.FuzzedTensor` | class | 否 | 否 | `torch/utils/benchmark/utils/fuzzer.py:L187` |  |
| `torch.utils.benchmark.Fuzzer` | class | 否 | 否 | `torch/utils/benchmark/utils/fuzzer.py:L353` |  |
| `torch.utils.benchmark.Language` | enum | 否 | 否 | `torch/utils/benchmark/utils/timer.py:L23` |  |
| `torch.utils.benchmark.Measurement` | class | 是 | 否 | `torch/utils/benchmark/utils/common.py:L75` | The result of a Timer measurement. |
| `torch.utils.benchmark.ParameterAlias` | class | 否 | 否 | `torch/utils/benchmark/utils/fuzzer.py:L137` | Indicates that a parameter should alias the value of another parameter. |
| `torch.utils.benchmark.TaskSpec` | class | 否 | 否 | `torch/utils/benchmark/utils/common.py:L32` | Container for information used to define a Timer. (except globals) |
| `torch.utils.benchmark.Timer` | class | 是 | 否 | `torch/utils/benchmark/utils/timer.py:L66` | Helper class for measuring execution time of PyTorch statements. |
| `torch.utils.benchmark.examples.op_benchmark.assert_dicts_equal` | function | 是 | 否 | `torch/utils/benchmark/examples/op_benchmark.py:L19` | Builtin dict comparison will not compare numpy arrays. |
| `torch.utils.benchmark.examples.spectral_ops_fuzz_test.run_benchmark` | function | 是 | 否 | `torch/utils/benchmark/examples/spectral_ops_fuzz_test.py:L23` |  |
| `torch.utils.benchmark.op_fuzzers.binary.BinaryOpFuzzer` | class | 否 | 否 | `torch/utils/benchmark/op_fuzzers/binary.py:L16` |  |
| `torch.utils.benchmark.op_fuzzers.sparse_binary.BinaryOpSparseFuzzer` | class | 否 | 否 | `torch/utils/benchmark/op_fuzzers/sparse_binary.py:L16` |  |
| `torch.utils.benchmark.op_fuzzers.sparse_unary.UnaryOpSparseFuzzer` | class | 否 | 否 | `torch/utils/benchmark/op_fuzzers/sparse_unary.py:L22` |  |
| `torch.utils.benchmark.op_fuzzers.spectral.SpectralOpFuzzer` | class | 否 | 否 | `torch/utils/benchmark/op_fuzzers/spectral.py:L30` |  |
| `torch.utils.benchmark.op_fuzzers.unary.UnaryOpFuzzer` | class | 否 | 否 | `torch/utils/benchmark/op_fuzzers/unary.py:L16` |  |
| `torch.utils.benchmark.ordered_unique` | function | 否 | 否 | `torch/utils/benchmark/utils/common.py:L286` |  |
| `torch.utils.benchmark.set_torch_threads` | context_manager | 否 | 否 | `torch/utils/benchmark/utils/common.py:L291` |  |
| `torch.utils.benchmark.timer` | function | 否 | 否 | `torch/utils/benchmark/utils/timer.py:L17` |  |
| `torch.utils.benchmark.unit_to_english` | function | 否 | 否 | `torch/utils/benchmark/utils/common.py:L268` |  |
| `torch.utils.benchmark.utils.common.select_unit` | function | 是 | 否 | `torch/utils/benchmark/utils/common.py:L258` | Determine how to scale times for O(1) magnitude. |
| `torch.utils.benchmark.utils.common.trim_sigfig` | function | 是 | 否 | `torch/utils/benchmark/utils/common.py:L277` | Trim `x` to `n` significant figures. (e.g. 3.14159, 2 -> 3.10000) |
| `torch.utils.benchmark.utils.compile.bench_all` | function | 是 | 否 | `torch/utils/benchmark/utils/compile.py:L127` | This is a simple utility that can be used to benchmark torch.compile |
| `torch.utils.benchmark.utils.compile.benchmark_compile` | function | 是 | 否 | `torch/utils/benchmark/utils/compile.py:L82` | Use this utility to benchmark torch.compile |
| `torch.utils.benchmark.utils.cpp_jit.COMPAT_CALLGRIND_BINDINGS` | constant | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L92` |  |
| `torch.utils.benchmark.utils.cpp_jit.CONDA_PREFIX` | constant | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L86` |  |
| `torch.utils.benchmark.utils.cpp_jit.CXX_FLAGS` | constant | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L83` |  |
| `torch.utils.benchmark.utils.cpp_jit.EXTRA_INCLUDE_PATHS` | constant | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L85` |  |
| `torch.utils.benchmark.utils.cpp_jit.LOCK` | constant | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L16` |  |
| `torch.utils.benchmark.utils.cpp_jit.SOURCE_ROOT` | constant | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L17` |  |
| `torch.utils.benchmark.utils.cpp_jit.compile_callgrind_template` | function | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L167` |  |
| `torch.utils.benchmark.utils.cpp_jit.compile_timeit_template` | function | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L156` |  |
| `torch.utils.benchmark.utils.cpp_jit.get_compat_bindings` | function | 否 | 否 | `torch/utils/benchmark/utils/cpp_jit.py:L93` |  |
| `torch.utils.benchmark.utils.fuzzer.prod` | function | 是 | 否 | `torch/utils/benchmark/utils/fuzzer.py:L177` | np.prod can overflow, so for sizes the product should be done in Python. |

#### `torch.utils.bundled_inputs` （共 7 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.bundled_inputs.InflatableArg` | class | 否 | 否 | `torch/utils/bundled_inputs.py:L15` | Helper type for bundled inputs. |
| `torch.utils.bundled_inputs.MAX_RAW_TENSOR_SIZE` | constant | 否 | 否 | `torch/utils/bundled_inputs.py:L13` |  |
| `torch.utils.bundled_inputs.augment_many_model_functions_with_bundled_inputs` | function | 否 | 否 | `torch/utils/bundled_inputs.py:L185` | Add bundled sample inputs to a model for an arbitrary list of public functions. |
| `torch.utils.bundled_inputs.augment_model_with_bundled_inputs` | function | 否 | 否 | `torch/utils/bundled_inputs.py:L131` | Add bundled sample inputs to a model for the forward function. |
| `torch.utils.bundled_inputs.bundle_inputs` | function | 否 | 否 | `torch/utils/bundled_inputs.py:L41` | Create and return a copy of the specified model with inputs attached. |
| `torch.utils.bundled_inputs.bundle_large_tensor` | function | 否 | 否 | `torch/utils/bundled_inputs.py:L470` | Wrap a tensor to allow bundling regardless of size. |
| `torch.utils.bundled_inputs.bundle_randn` | function | 否 | 否 | `torch/utils/bundled_inputs.py:L464` | Generate a tensor that will be inflated with torch.randn. |

#### `torch.utils.checkpoint` （共 17 个，机制协同 3 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.checkpoint.CheckpointError` | exception | 否 | 否 | `torch/utils/checkpoint.py:L1165` |  |
| `torch.utils.checkpoint.CheckpointFunction` | class | 否 | 否 | `torch/utils/checkpoint.py:L238` |  |
| `torch.utils.checkpoint.CheckpointPolicy` | enum | 是 | 否 | `torch/utils/checkpoint.py:L1480` | Enum for specifying the policy for checkpointing during backpropagation. |
| `torch.utils.checkpoint.DefaultDeviceType` | class | 否 | 否 | `torch/utils/checkpoint.py:L107` | A class that manages the default device type for checkpointing. |
| `torch.utils.checkpoint.GraphExecGroup` | class | 是 | 否 | `torch/utils/checkpoint.py:L2072` | Any checkpointed regions encountered by backward under the same instance |
| `torch.utils.checkpoint.SAC_IGNORED_OPS` | constant | 否 | 否 | `torch/utils/checkpoint.py:L1544` |  |
| `torch.utils.checkpoint.SelectiveCheckpointContext` | class | 是 | 否 | `torch/utils/checkpoint.py:L1450` | Context passed to policy function during selective checkpointing. |
| `torch.utils.checkpoint.check_backward_validity` | function | 否 | 否 | `torch/utils/checkpoint.py:L93` |  |
| `torch.utils.checkpoint.checkpoint` | function | 是 | L4-机制协同 | `torch/utils/checkpoint.py:L423` | Checkpoint a model or part of the model. |
| `torch.utils.checkpoint.checkpoint_sequential` | function | 是 | L4-机制协同 | `torch/utils/checkpoint.py:L701` | Checkpoint a sequential model to save memory. |
| `torch.utils.checkpoint.create_selective_checkpoint_contexts` | function | 是 | L4-机制协同 | `torch/utils/checkpoint.py:L1737` | Helper to avoid recomputing certain ops during activation checkpointing. |
| `torch.utils.checkpoint.detach_variable` | function | 否 | 否 | `torch/utils/checkpoint.py:L75` |  |
| `torch.utils.checkpoint.get_device_states` | function | 否 | 否 | `torch/utils/checkpoint.py:L178` |  |
| `torch.utils.checkpoint.noop_context_fn` | function | 否 | 否 | `torch/utils/checkpoint.py:L344` |  |
| `torch.utils.checkpoint.set_checkpoint_debug_enabled` | context_manager | 是 | 否 | `torch/utils/checkpoint.py:L54` | Context manager that sets whether checkpoint should print additional debug |
| `torch.utils.checkpoint.set_checkpoint_early_stop` | context_manager | 是 | 否 | `torch/utils/checkpoint.py:L936` | Controls whether checkpoint should stop recomputation early. |
| `torch.utils.checkpoint.set_device_states` | function | 是 | 否 | `torch/utils/checkpoint.py:L199` | Sets random number generator states for the specified devices. |

#### `torch.utils.collect_env` （共 42 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.collect_env.COMMON_PATTERNS` | constant | 否 | 否 | `torch/utils/collect_env.py:L58` |  |
| `torch.utils.collect_env.CONDA_PATTERNS` | constant | 否 | 否 | `torch/utils/collect_env.py:L107` |  |
| `torch.utils.collect_env.NVIDIA_PATTERNS` | constant | 否 | 否 | `torch/utils/collect_env.py:L65` |  |
| `torch.utils.collect_env.ONEAPI_PATTERNS` | constant | 否 | 否 | `torch/utils/collect_env.py:L83` |  |
| `torch.utils.collect_env.PIP_PATTERNS` | constant | 否 | 否 | `torch/utils/collect_env.py:L114` |  |
| `torch.utils.collect_env.SystemEnv` | class | 否 | 否 | `torch/utils/collect_env.py:L25` |  |
| `torch.utils.collect_env.TORCH_AVAILABLE` | constant | 否 | 否 | `torch/utils/collect_env.py:L22` |  |
| `torch.utils.collect_env.check_release_file` | function | 是 | 否 | `torch/utils/collect_env.py:L584` |  |
| `torch.utils.collect_env.env_info_fmt` | constant | 否 | 否 | `torch/utils/collect_env.py:L785` |  |
| `torch.utils.collect_env.get_cachingallocator_config` | function | 否 | 否 | `torch/utils/collect_env.py:L658` | Return the caching allocator configuration from environment variables. |
| `torch.utils.collect_env.get_clang_version` | function | 否 | 否 | `torch/utils/collect_env.py:L184` |  |
| `torch.utils.collect_env.get_cmake_version` | function | 否 | 否 | `torch/utils/collect_env.py:L190` |  |
| `torch.utils.collect_env.get_conda_packages` | function | 否 | 否 | `torch/utils/collect_env.py:L165` |  |
| `torch.utils.collect_env.get_cpu_info` | function | 否 | 否 | `torch/utils/collect_env.py:L513` |  |
| `torch.utils.collect_env.get_cuda_module_loading_config` | function | 否 | 否 | `torch/utils/collect_env.py:L673` |  |
| `torch.utils.collect_env.get_cudnn_version` | function | 否 | 否 | `torch/utils/collect_env.py:L234` | Return a list of libcudnn.so; it's hard to tell which one is being used. |
| `torch.utils.collect_env.get_env_info` | function | 否 | 否 | `torch/utils/collect_env.py:L691` | Collects environment information to aid in debugging. |
| `torch.utils.collect_env.get_gcc_version` | function | 否 | 否 | `torch/utils/collect_env.py:L180` |  |
| `torch.utils.collect_env.get_gpu_info` | function | 否 | 否 | `torch/utils/collect_env.py:L204` |  |
| `torch.utils.collect_env.get_intel_gpu_detected` | function | 否 | 否 | `torch/utils/collect_env.py:L423` |  |
| `torch.utils.collect_env.get_intel_gpu_driver_version` | function | 否 | 否 | `torch/utils/collect_env.py:L335` |  |
| `torch.utils.collect_env.get_intel_gpu_onboard` | function | 否 | 否 | `torch/utils/collect_env.py:L384` |  |
| `torch.utils.collect_env.get_libc_version` | function | 否 | 否 | `torch/utils/collect_env.py:L627` |  |
| `torch.utils.collect_env.get_linux_pkg_version` | function | 否 | 否 | `torch/utils/collect_env.py:L299` |  |
| `torch.utils.collect_env.get_lsb_version` | function | 否 | 否 | `torch/utils/collect_env.py:L578` |  |
| `torch.utils.collect_env.get_mac_version` | function | 否 | 否 | `torch/utils/collect_env.py:L560` |  |
| `torch.utils.collect_env.get_nvidia_driver_version` | function | 否 | 否 | `torch/utils/collect_env.py:L194` |  |
| `torch.utils.collect_env.get_nvidia_smi` | function | 否 | 否 | `torch/utils/collect_env.py:L271` |  |
| `torch.utils.collect_env.get_os` | function | 否 | 否 | `torch/utils/collect_env.py:L590` |  |
| `torch.utils.collect_env.get_pip_packages` | function | 否 | 否 | `torch/utils/collect_env.py:L635` | Return `pip list` output. Note: will also find conda-installed pytorch and numpy packages. |
| `torch.utils.collect_env.get_platform` | function | 否 | 否 | `torch/utils/collect_env.py:L547` |  |
| `torch.utils.collect_env.get_pretty_env_info` | function | 否 | 否 | `torch/utils/collect_env.py:L907` | Returns a pretty string of environment information. |
| `torch.utils.collect_env.get_python_platform` | function | 否 | 否 | `torch/utils/collect_env.py:L621` |  |
| `torch.utils.collect_env.get_running_cuda_version` | function | 否 | 否 | `torch/utils/collect_env.py:L230` |  |
| `torch.utils.collect_env.get_windows_version` | function | 否 | 否 | `torch/utils/collect_env.py:L564` |  |
| `torch.utils.collect_env.is_xnnpack_available` | function | 是 | 否 | `torch/utils/collect_env.py:L682` |  |
| `torch.utils.collect_env.main` | function | 是 | 否 | `torch/utils/collect_env.py:L922` |  |
| `torch.utils.collect_env.pretty_str` | function | 是 | 否 | `torch/utils/collect_env.py:L821` |  |
| `torch.utils.collect_env.run` | function | 是 | 否 | `torch/utils/collect_env.py:L121` | Return (return-code, stdout, stderr). |
| `torch.utils.collect_env.run_and_parse_first_match` | function | 是 | 否 | `torch/utils/collect_env.py:L146` | Run command using run_lambda, returns the first regex match if it exists. |
| `torch.utils.collect_env.run_and_read_all` | function | 是 | 否 | `torch/utils/collect_env.py:L138` | Run command using run_lambda; reads and returns entire output if rc is 0. |
| `torch.utils.collect_env.run_and_return_first_line` | function | 是 | 否 | `torch/utils/collect_env.py:L157` | Run command using run_lambda and returns first line if output is not empty. |

#### `torch.utils.cpp_extension` （共 16 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.cpp_extension.BuildExtension` | class | 是 | 否 | `torch/utils/cpp_extension.py:L791` | A custom :mod:`setuptools` build extension . |
| `torch.utils.cpp_extension.CUDAExtension` | function | 是 | 否 | `torch/utils/cpp_extension.py:L1505` | Create a :class:`setuptools.Extension` for CUDA/C++. |
| `torch.utils.cpp_extension.CppExtension` | function | 是 | 否 | `torch/utils/cpp_extension.py:L1435` | Create a :class:`setuptools.Extension` for C++. |
| `torch.utils.cpp_extension.SyclExtension` | function | 是 | 否 | `torch/utils/cpp_extension.py:L1702` | Creates a :class:`setuptools.Extension` for SYCL/C++. |
| `torch.utils.cpp_extension.check_compiler_is_gcc` | function | 否 | 否 | `torch/utils/cpp_extension.py:L2009` |  |
| `torch.utils.cpp_extension.check_compiler_ok_for_platform` | function | 否 | 否 | `torch/utils/cpp_extension.py:L580` | Verify that the compiler is the expected one for the current platform. |
| `torch.utils.cpp_extension.get_compiler_abi_compatibility_and_version` | function | 是 | 否 | `torch/utils/cpp_extension.py:L628` | Determine if the given compiler is ABI-compatible with PyTorch alongside its version. |
| `torch.utils.cpp_extension.get_cxx_compiler` | function | 否 | 否 | `torch/utils/cpp_extension.py:L534` |  |
| `torch.utils.cpp_extension.get_default_build_root` | function | 否 | 否 | `torch/utils/cpp_extension.py:L565` | Return the path to the root folder under which extensions will built. |
| `torch.utils.cpp_extension.include_paths` | function | 是 | 否 | `torch/utils/cpp_extension.py:L1783` | Get the include paths required to build a C++ or CUDA or SYCL extension. |
| `torch.utils.cpp_extension.is_ninja_available` | function | 是 | 否 | `torch/utils/cpp_extension.py:L2625` | Return ``True`` if the `ninja <https://ninja-build.org/>`_ build system is available on the system, ``False`` otherwise. |
| `torch.utils.cpp_extension.library_paths` | function | 否 | 否 | `torch/utils/cpp_extension.py:L1823` | Get the library paths required to build a C++ or CUDA extension. |
| `torch.utils.cpp_extension.load` | function | 是 | 否 | `torch/utils/cpp_extension.py:L1880` | Load a PyTorch C++ extension just-in-time (JIT). |
| `torch.utils.cpp_extension.load_inline` | function | 是 | 否 | `torch/utils/cpp_extension.py:L2162` | Load a PyTorch C++ extension just-in-time (JIT) from string sources. |
| `torch.utils.cpp_extension.remove_extension_h_precompiler_headers` | function | 否 | 否 | `torch/utils/cpp_extension.py:L2151` |  |
| `torch.utils.cpp_extension.verify_ninja_availability` | function | 是 | 否 | `torch/utils/cpp_extension.py:L2635` | Raise ``RuntimeError`` if `ninja <https://ninja-build.org/>`_ build system is not available on the system, does nothing otherwise. |

#### `torch.utils.data` （共 140 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.data.BatchSampler` | class | 是 | 否 | `torch/utils/data/sampler.py:L286` | Wraps another sampler to yield a mini-batch of indices. |
| `torch.utils.data.ChainDataset` | class | 否 | 否 | `torch/utils/data/dataset.py:L356` | Dataset for chaining multiple :class:`IterableDataset` s. |
| `torch.utils.data.ConcatDataset` | class | 否 | 否 | `torch/utils/data/dataset.py:L299` | Dataset as a concatenation of multiple datasets. |
| `torch.utils.data.DFIterDataPipe` | class | 否 | 否 | `torch/utils/data/datapipes/datapipe.py:L244` |  |
| `torch.utils.data.DataChunk` | class | 否 | 否 | `torch/utils/data/datapipes/datapipe.py:L39` |  |
| `torch.utils.data.DataLoader` | class | 否 | 否 | `torch/utils/data/dataloader.py:L149` | Data loader combines a dataset and a sampler, and provides an iterable over the given dataset. |
| `torch.utils.data.Dataset` | class | 否 | 否 | `torch/utils/data/dataset.py:L39` | An abstract class representing a :class:`Dataset`. |
| `torch.utils.data.IterDataPipe` | class | 否 | 否 | `torch/utils/data/datapipes/datapipe.py:L55` | Iterable-style DataPipe. |
| `torch.utils.data.IterableDataset` | class | 否 | 否 | `torch/utils/data/dataset.py:L73` | An iterable Dataset. |
| `torch.utils.data.MapDataPipe` | class | 否 | 否 | `torch/utils/data/datapipes/datapipe.py:L249` | Map-style DataPipe. |
| `torch.utils.data.RandomSampler` | class | 是 | 否 | `torch/utils/data/sampler.py:L116` | Samples elements randomly. If without replacement, then sample from a shuffled dataset. |
| `torch.utils.data.Sampler` | class | 是 | 否 | `torch/utils/data/sampler.py:L28` | Base class for all Samplers. |
| `torch.utils.data.SequentialSampler` | class | 是 | 否 | `torch/utils/data/sampler.py:L97` | Samples elements sequentially, always in the same order. |
| `torch.utils.data.StackDataset` | class | 否 | 否 | `torch/utils/data/dataset.py:L212` | Dataset as a stacking of multiple datasets. |
| `torch.utils.data.Subset` | class | 否 | 否 | `torch/utils/data/dataset.py:L386` | Subset of a dataset at specified indices. |
| `torch.utils.data.SubsetRandomSampler` | class | 是 | 否 | `torch/utils/data/sampler.py:L191` | Samples elements randomly from a given list of indices, without replacement. |
| `torch.utils.data.TensorDataset` | class | 否 | 否 | `torch/utils/data/dataset.py:L189` | Dataset wrapping tensors. |
| `torch.utils.data.WeightedRandomSampler` | class | 是 | 否 | `torch/utils/data/sampler.py:L213` | Samples elements from ``[0,..,len(weights)-1]`` with given probabilities (weights). |
| `torch.utils.data.argument_validation` | function | 否 | 否 | `torch/utils/data/datapipes/_decorator.py:L142` |  |
| `torch.utils.data.backward_compatibility.worker_init_fn` | function | 否 | 否 | `torch/utils/data/backward_compatibility.py:L10` |  |
| `torch.utils.data.datapipes.dataframe.CaptureDataFrame` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L396` |  |
| `torch.utils.data.datapipes.dataframe.DataFramesAsTuplesPipe` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/datapipes.py:L21` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.PandasWrapper` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L28` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.concat` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L111` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.create_dataframe` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L91` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.default_wrapper` | constant | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L79` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.get_columns` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L101` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.get_df_wrapper` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L82` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.get_item` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L121` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.get_len` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L126` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.is_column` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L106` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.is_dataframe` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L96` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.iterate` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L116` |  |
| `torch.utils.data.datapipes.dataframe.dataframe_wrapper.set_df_wrapper` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframe_wrapper.py:L86` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.Capture` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L73` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureA` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L193` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureAdd` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L318` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureCall` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L221` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureControl` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L40` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureDataFrameWithDataPipeOps` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L400` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureF` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L183` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureGetAttr` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L360` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureGetItem` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L286` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureInitial` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L384` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureLikeMock` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L202` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureMul` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L332` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureSetItem` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L301` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureSub` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L346` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureVariable` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L258` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.CaptureVariableAssign` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L248` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.DataFrameTracedOps` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L44` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.DataFrameTracer` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L453` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.disable_capture` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L36` |  |
| `torch.utils.data.datapipes.dataframe.dataframes.get_val` | function | 否 | 否 | `torch/utils/data/datapipes/dataframe/dataframes.py:L375` |  |
| `torch.utils.data.datapipes.dataframe.datapipes.ConcatDataFramesPipe` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/datapipes.py:L45` |  |
| `torch.utils.data.datapipes.dataframe.datapipes.ExampleAggregateAsDataFrames` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/datapipes.py:L116` |  |
| `torch.utils.data.datapipes.dataframe.datapipes.FilterDataFramesPipe` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/datapipes.py:L87` |  |
| `torch.utils.data.datapipes.dataframe.datapipes.PerRowDataFramesPipe` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/datapipes.py:L33` |  |
| `torch.utils.data.datapipes.dataframe.datapipes.ShuffleDataFramesPipe` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/datapipes.py:L62` |  |
| `torch.utils.data.datapipes.dataframe.structures.DataChunkDF` | class | 否 | 否 | `torch/utils/data/datapipes/dataframe/structures.py:L11` | DataChunkDF iterating over individual items inside of DataFrame containers, to access DataFrames user `raw_iterator`. |
| `torch.utils.data.datapipes.gen_pyi.REPO_ROOT` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L15` |  |
| `torch.utils.data.datapipes.gen_pyi.extract_class_name` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L100` | Extract class name from class definition in the form of "class {CLASS_NAME}({Type}):". |
| `torch.utils.data.datapipes.gen_pyi.extract_method_name` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L86` | Extract method name from decorator in the form of "@functional_datapipe({method_name})". |
| `torch.utils.data.datapipes.gen_pyi.find_file_paths` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L69` | When given a path to a directory, returns the paths to the relevant files within it. |
| `torch.utils.data.datapipes.gen_pyi.gen_from_template` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L50` |  |
| `torch.utils.data.datapipes.gen_pyi.get_method_definitions` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L227` | #.pyi generation for functional DataPipes Process. |
| `torch.utils.data.datapipes.gen_pyi.iterDP_deprecated_files` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L288` |  |
| `torch.utils.data.datapipes.gen_pyi.iterDP_file_path` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L286` |  |
| `torch.utils.data.datapipes.gen_pyi.iterDP_files_to_exclude` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L287` |  |
| `torch.utils.data.datapipes.gen_pyi.iterDP_method_to_special_output_type` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L289` |  |
| `torch.utils.data.datapipes.gen_pyi.main` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L300` | # Inject file into template datapipe.pyi.in. |
| `torch.utils.data.datapipes.gen_pyi.mapDP_deprecated_files` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L296` |  |
| `torch.utils.data.datapipes.gen_pyi.mapDP_file_path` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L294` |  |
| `torch.utils.data.datapipes.gen_pyi.mapDP_files_to_exclude` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L295` |  |
| `torch.utils.data.datapipes.gen_pyi.mapDP_method_to_special_output_type` | constant | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L297` |  |
| `torch.utils.data.datapipes.gen_pyi.materialize_lines` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L36` |  |
| `torch.utils.data.datapipes.gen_pyi.parse_datapipe_file` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L108` | Given a path to file, parses the file and returns a dictionary of method names to function signatures. |
| `torch.utils.data.datapipes.gen_pyi.parse_datapipe_files` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L160` |  |
| `torch.utils.data.datapipes.gen_pyi.process_signature` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L205` | Clean up a given raw function signature. |
| `torch.utils.data.datapipes.gen_pyi.split_outside_bracket` | function | 否 | 否 | `torch/utils/data/datapipes/gen_pyi.py:L186` | Given a line of text, split it on comma unless the comma is within a bracket '[]'. |
| `torch.utils.data.datapipes.iter.Batcher` | class | 否 | 否 | `torch/utils/data/datapipes/iter/grouping.py:L26` | Creates mini-batches of data (functional name: ``batch``). |
| `torch.utils.data.datapipes.iter.Collator` | class | 否 | 否 | `torch/utils/data/datapipes/iter/callable.py:L186` | Collates samples from DataPipe to Tensor(s) by a custom collate function (functional name: ``collate``). |
| `torch.utils.data.datapipes.iter.Concater` | class | 否 | 否 | `torch/utils/data/datapipes/iter/combining.py:L28` | Concatenates multiple Iterable DataPipes (functional name: ``concat``). |
| `torch.utils.data.datapipes.iter.Demultiplexer` | class | 否 | 否 | `torch/utils/data/datapipes/iter/combining.py:L381` | Splits the input DataPipe into multiple child DataPipes, using the given classification function (functional name: ``demux``). |
| `torch.utils.data.datapipes.iter.FileLister` | class | 否 | 否 | `torch/utils/data/datapipes/iter/filelister.py:L13` | Given path(s) to the root directory, yields file pathname(s) (path + filename) of files within the root directory. |
| `torch.utils.data.datapipes.iter.FileOpener` | class | 否 | 否 | `torch/utils/data/datapipes/iter/fileopener.py:L15` | Given pathnames, opens files and yield pathname and file stream in a tuple (functional name: ``open_files``). |
| `torch.utils.data.datapipes.iter.Filter` | class | 否 | 否 | `torch/utils/data/datapipes/iter/selecting.py:L23` | Filters out elements from the source datapipe according to input ``filter_fn`` (functional name: ``filter``). |
| `torch.utils.data.datapipes.iter.Forker` | class | 否 | 否 | `torch/utils/data/datapipes/iter/combining.py:L70` | Creates multiple instances of the same Iterable DataPipe (functional name: ``fork``). |
| `torch.utils.data.datapipes.iter.Grouper` | class | 否 | 否 | `torch/utils/data/datapipes/iter/grouping.py:L144` | Groups data from IterDataPipe by keys from ``group_key_fn``, yielding a ``DataChunk`` with batch size up to ``group_size``. |
| `torch.utils.data.datapipes.iter.IterableWrapper` | class | 否 | 否 | `torch/utils/data/datapipes/iter/utils.py:L14` | Wraps an iterable object to create an IterDataPipe. |
| `torch.utils.data.datapipes.iter.Mapper` | class | 否 | 否 | `torch/utils/data/datapipes/iter/callable.py:L28` | Applies a function over each item from the source DataPipe (functional name: ``map``). |
| `torch.utils.data.datapipes.iter.Multiplexer` | class | 否 | 否 | `torch/utils/data/datapipes/iter/combining.py:L604` | Yields one element at a time from each of the input Iterable DataPipes (functional name: ``mux``). |
| `torch.utils.data.datapipes.iter.RoutedDecoder` | class | 否 | 否 | `torch/utils/data/datapipes/iter/routeddecoder.py:L20` | Decodes binary streams from input DataPipe, yields pathname and decoded data in a tuple. |
| `torch.utils.data.datapipes.iter.Sampler` | class | 否 | 否 | `torch/utils/data/datapipes/iter/combinatorics.py:L21` | Generate sample elements using the provided ``Sampler`` (defaults to :class:`SequentialSampler`). |
| `torch.utils.data.datapipes.iter.ShardingFilter` | class | 否 | 否 | `torch/utils/data/datapipes/iter/sharding.py:L33` | Wrapper that allows DataPipe to be sharded (functional name: ``sharding_filter``). |
| `torch.utils.data.datapipes.iter.Shuffler` | class | 否 | 否 | `torch/utils/data/datapipes/iter/combinatorics.py:L65` | Shuffle the input DataPipe with a buffer (functional name: ``shuffle``). |
| `torch.utils.data.datapipes.iter.UnBatcher` | class | 否 | 否 | `torch/utils/data/datapipes/iter/grouping.py:L91` | Undoes batching of data (functional name: ``unbatch``). |
| `torch.utils.data.datapipes.iter.Zipper` | class | 否 | 否 | `torch/utils/data/datapipes/iter/combining.py:L675` | Aggregates elements into a tuple from each of the input DataPipes (functional name: ``zip``). |
| `torch.utils.data.datapipes.iter.sharding.SHARDING_PRIORITIES` | enum | 否 | 否 | `torch/utils/data/datapipes/iter/sharding.py:L16` |  |
| `torch.utils.data.datapipes.iter.streamreader.StreamReaderIterDataPipe` | class | 是 | 否 | `torch/utils/data/datapipes/iter/streamreader.py:L12` | Given IO streams and their label names, yield bytes with label name as tuple. |
| `torch.utils.data.datapipes.map.Batcher` | class | 否 | 否 | `torch/utils/data/datapipes/map/grouping.py:L16` | Create mini-batches of data (functional name: ``batch``). |
| `torch.utils.data.datapipes.map.Concater` | class | 否 | 否 | `torch/utils/data/datapipes/map/combining.py:L15` | Concatenate multiple Map DataPipes (functional name: ``concat``). |
| `torch.utils.data.datapipes.map.Mapper` | class | 否 | 否 | `torch/utils/data/datapipes/map/callable.py:L24` | Apply the input function over each item from the source DataPipe (functional name: ``map``). |
| `torch.utils.data.datapipes.map.SequenceWrapper` | class | 否 | 否 | `torch/utils/data/datapipes/map/utils.py:L14` | Wraps a sequence object into a MapDataPipe. |
| `torch.utils.data.datapipes.map.Shuffler` | class | 否 | 否 | `torch/utils/data/datapipes/map/combinatorics.py:L17` | Shuffle the input MapDataPipe via its indices (functional name: ``shuffle``). |
| `torch.utils.data.datapipes.map.Zipper` | class | 否 | 否 | `torch/utils/data/datapipes/map/combining.py:L67` | Aggregates elements into a tuple from each of the input DataPipes (functional name: ``zip``). |
| `torch.utils.data.datapipes.map.callable.default_fn` | function | 否 | 否 | `torch/utils/data/datapipes/map/callable.py:L19` |  |
| `torch.utils.data.datapipes.utils.common.StreamWrapper` | class | 是 | 否 | `torch/utils/data/datapipes/utils/common.py:L318` | StreamWrapper is introduced to wrap file handler generated by DataPipe operation like `FileOpener`. |
| `torch.utils.data.datapipes.utils.common.get_file_binaries_from_pathnames` | function | 否 | 否 | `torch/utils/data/datapipes/utils/common.py:L218` |  |
| `torch.utils.data.datapipes.utils.common.get_file_pathnames_from_root` | function | 否 | 否 | `torch/utils/data/datapipes/utils/common.py:L181` |  |
| `torch.utils.data.datapipes.utils.common.match_masks` | function | 否 | 否 | `torch/utils/data/datapipes/utils/common.py:L167` |  |
| `torch.utils.data.datapipes.utils.common.validate_input_col` | function | 是 | 否 | `torch/utils/data/datapipes/utils/common.py:L28` | Check that function used in a callable datapipe works with the input column. |
| `torch.utils.data.datapipes.utils.common.validate_pathname_binary_tuple` | function | 否 | 否 | `torch/utils/data/datapipes/utils/common.py:L237` |  |
| `torch.utils.data.datapipes.utils.decoder.Decoder` | class | 否 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L330` | Decode key/data sets using a list of handlers. |
| `torch.utils.data.datapipes.utils.decoder.ImageHandler` | class | 否 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L144` | Decode image data using the given `imagespec`. |
| `torch.utils.data.datapipes.utils.decoder.MatHandler` | class | 否 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L294` |  |
| `torch.utils.data.datapipes.utils.decoder.audiohandler` | function | 否 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L271` |  |
| `torch.utils.data.datapipes.utils.decoder.basichandlers` | function | 是 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L32` | Transforms raw data (byte stream) into python objects. |
| `torch.utils.data.datapipes.utils.decoder.extension_extract_fn` | function | 否 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L322` |  |
| `torch.utils.data.datapipes.utils.decoder.handle_extension` | function | 是 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L115` | Return a decoder handler function for the list of extensions. |
| `torch.utils.data.datapipes.utils.decoder.imagehandler` | function | 否 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L231` |  |
| `torch.utils.data.datapipes.utils.decoder.mathandler` | function | 否 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L314` |  |
| `torch.utils.data.datapipes.utils.decoder.videohandler` | function | 否 | 否 | `torch/utils/data/datapipes/utils/decoder.py:L238` |  |
| `torch.utils.data.dataset.random_split` | function | 是 | 否 | `torch/utils/data/dataset.py:L449` | Randomly split a dataset into non-overlapping new datasets of given lengths. |
| `torch.utils.data.default_collate` | constant | 是 | 否 | `torch/utils/data/dataloader.py:L71` |  |
| `torch.utils.data.default_convert` | constant | 是 | 否 | `torch/utils/data/dataloader.py:L72` |  |
| `torch.utils.data.distributed.DistributedSampler` | class | 是 | 否 | `torch/utils/data/distributed.py:L17` | Sampler that restricts data loading to a subset of the dataset. |
| `torch.utils.data.functional_datapipe` | class | 否 | 否 | `torch/utils/data/datapipes/_decorator.py:L14` |  |
| `torch.utils.data.get_worker_info` | constant | 是 | 否 | `torch/utils/data/dataloader.py:L74` |  |
| `torch.utils.data.graph.traverse` | function | 是 | 否 | `torch/utils/data/graph.py:L109` | Traverse the DataPipes and their attributes to extract the DataPipe graph. |
| `torch.utils.data.graph.traverse_dps` | function | 是 | 否 | `torch/utils/data/graph.py:L91` | Traverse the DataPipes and their attributes to extract the DataPipe graph. |
| `torch.utils.data.graph_settings.apply_random_seed` | function | 否 | 否 | `torch/utils/data/graph_settings.py:L144` | Traverse the graph of ``DataPipes`` to find random ``DataPipe`` with an API of ``set_seed``. |
| `torch.utils.data.graph_settings.apply_sharding` | function | 否 | 否 | `torch/utils/data/graph_settings.py:L48` | Apply dynamic sharding over the ``sharding_filter`` DataPipe that has a method ``apply_sharding``. |
| `torch.utils.data.graph_settings.apply_shuffle_seed` | function | 否 | 否 | `torch/utils/data/graph_settings.py:L136` |  |
| `torch.utils.data.graph_settings.apply_shuffle_settings` | function | 否 | 否 | `torch/utils/data/graph_settings.py:L97` | Traverse the graph of ``DataPipes`` to find and set shuffle attribute. |
| `torch.utils.data.graph_settings.get_all_graph_pipes` | function | 否 | 否 | `torch/utils/data/graph_settings.py:L24` |  |
| `torch.utils.data.guaranteed_datapipes_determinism` | class | 否 | 否 | `torch/utils/data/datapipes/_decorator.py:L59` |  |
| `torch.utils.data.non_deterministic` | class | 否 | 否 | `torch/utils/data/datapipes/_decorator.py:L75` |  |
| `torch.utils.data.runtime_validation` | function | 否 | 否 | `torch/utils/data/datapipes/_decorator.py:L191` |  |
| `torch.utils.data.runtime_validation_disabled` | class | 否 | 否 | `torch/utils/data/datapipes/_decorator.py:L173` |  |

#### `torch.utils.debug_log` （共 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.debug_log.debug_grad_log` | function | 否 | 否 | `torch/utils/debug_log.py:L42` | Log gradient norms of multiple tensors during backward. |

#### `torch.utils.dlpack` （共 4 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.dlpack.DLDeviceType` | enum | 否 | 否 | `torch/utils/dlpack.py:L15` |  |
| `torch.utils.dlpack.ReadOnlyTensorWrapper` | class | 是 | 否 | `torch/utils/dlpack.py:L34` | A zero-copy, read-only view of a tensor for DLPack interop only. |
| `torch.utils.dlpack.from_dlpack` | function | 是 | 否 | `torch/utils/dlpack.py:L124` | from_dlpack(ext_tensor) -> Tensor |
| `torch.utils.dlpack.to_dlpack` | function | 是 | 否 | `torch/utils/dlpack.py:L1` |  |

#### `torch.utils.file_baton` （共 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.file_baton.FileBaton` | class | 否 | 否 | `torch/utils/file_baton.py:L7` | A primitive, file-based synchronization utility. |

#### `torch.utils.flop_counter` （共 12 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.flop_counter.FlopCounterMode` | class | 是 | 否 | `torch/utils/flop_counter.py:L950` | Count theoretical FLOPs for operators that run inside the context. |
| `torch.utils.flop_counter.baddbmm_flop` | function | 是 | 否 | `torch/utils/flop_counter.py:L243` | Count flops for the baddbmm operation. |
| `torch.utils.flop_counter.bmm_flop` | function | 是 | 否 | `torch/utils/flop_counter.py:L228` | Count flops for the bmm operation. |
| `torch.utils.flop_counter.conv_backward_flop` | function | 是 | 否 | `torch/utils/flop_counter.py:L316` |  |
| `torch.utils.flop_counter.conv_flop` | function | 是 | 否 | `torch/utils/flop_counter.py:L309` | Count flops for convolution. |
| `torch.utils.flop_counter.conv_flop_count` | function | 是 | 否 | `torch/utils/flop_counter.py:L266` | Count flops for convolution. |
| `torch.utils.flop_counter.register_flop_formula` | function | 是 | 否 | `torch/utils/flop_counter.py:L133` | Register a FLOP counting formula for custom operations. |
| `torch.utils.flop_counter.sdpa_backward_flop` | function | 是 | 否 | `torch/utils/flop_counter.py:L694` | Count flops for self-attention backward. |
| `torch.utils.flop_counter.sdpa_backward_flop_count` | function | 是 | 否 | `torch/utils/flop_counter.py:L653` |  |
| `torch.utils.flop_counter.sdpa_flop` | function | 是 | 否 | `torch/utils/flop_counter.py:L452` | Count flops for self-attention. |
| `torch.utils.flop_counter.sdpa_flop_count` | function | 是 | 否 | `torch/utils/flop_counter.py:L420` | Count flops for self-attention. |
| `torch.utils.flop_counter.shape_wrapper` | function | 是 | 否 | `torch/utils/flop_counter.py:L126` |  |

#### `torch.utils.hipify` （共 94 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.hipify.constants.API_BLAS` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L53` |  |
| `torch.utils.hipify.constants.API_C10` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L65` |  |
| `torch.utils.hipify.constants.API_CAFFE2` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L64` |  |
| `torch.utils.hipify.constants.API_DRIVER` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L51` |  |
| `torch.utils.hipify.constants.API_FFT` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L57` |  |
| `torch.utils.hipify.constants.API_LAST` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L56` |  |
| `torch.utils.hipify.constants.API_PYTORCH` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L63` |  |
| `torch.utils.hipify.constants.API_PYT_EXT` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L60` |  |
| `torch.utils.hipify.constants.API_RAND` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L55` |  |
| `torch.utils.hipify.constants.API_ROCMSMI` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L66` |  |
| `torch.utils.hipify.constants.API_ROCTX` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L59` |  |
| `torch.utils.hipify.constants.API_RTC` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L58` |  |
| `torch.utils.hipify.constants.API_RUNTIME` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L52` |  |
| `torch.utils.hipify.constants.API_SPECIAL` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L54` |  |
| `torch.utils.hipify.constants.CONV_CACHE` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L28` |  |
| `torch.utils.hipify.constants.CONV_CONTEXT` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L25` |  |
| `torch.utils.hipify.constants.CONV_COORD_FUNC` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L18` |  |
| `torch.utils.hipify.constants.CONV_D3D10` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L38` |  |
| `torch.utils.hipify.constants.CONV_D3D11` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L39` |  |
| `torch.utils.hipify.constants.CONV_D3D9` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L37` |  |
| `torch.utils.hipify.constants.CONV_DEF` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L31` |  |
| `torch.utils.hipify.constants.CONV_DEVICE` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L15` |  |
| `torch.utils.hipify.constants.CONV_DEVICE_FUNC` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L20` |  |
| `torch.utils.hipify.constants.CONV_EGL` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L41` |  |
| `torch.utils.hipify.constants.CONV_ERROR` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L30` |  |
| `torch.utils.hipify.constants.CONV_EVENT` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L23` |  |
| `torch.utils.hipify.constants.CONV_EXEC` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L29` |  |
| `torch.utils.hipify.constants.CONV_GL` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L33` |  |
| `torch.utils.hipify.constants.CONV_GRAPHICS` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L34` |  |
| `torch.utils.hipify.constants.CONV_INCLUDE` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L44` |  |
| `torch.utils.hipify.constants.CONV_INCLUDE_CUDA_MAIN_H` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L45` |  |
| `torch.utils.hipify.constants.CONV_INIT` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L14` |  |
| `torch.utils.hipify.constants.CONV_JIT` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L36` |  |
| `torch.utils.hipify.constants.CONV_KERN` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L17` |  |
| `torch.utils.hipify.constants.CONV_LAST` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L49` |  |
| `torch.utils.hipify.constants.CONV_LITERAL` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L47` |  |
| `torch.utils.hipify.constants.CONV_MATH_FUNC` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L19` |  |
| `torch.utils.hipify.constants.CONV_MEM` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L16` |  |
| `torch.utils.hipify.constants.CONV_MODULE` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L27` |  |
| `torch.utils.hipify.constants.CONV_NUMERIC_LITERAL` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L48` |  |
| `torch.utils.hipify.constants.CONV_OCCUPANCY` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L24` |  |
| `torch.utils.hipify.constants.CONV_OTHER` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L43` |  |
| `torch.utils.hipify.constants.CONV_PEER` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L26` |  |
| `torch.utils.hipify.constants.CONV_SPECIAL_FUNC` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L21` |  |
| `torch.utils.hipify.constants.CONV_STREAM` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L22` |  |
| `torch.utils.hipify.constants.CONV_SURFACE` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L35` |  |
| `torch.utils.hipify.constants.CONV_TEX` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L32` |  |
| `torch.utils.hipify.constants.CONV_THREAD` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L42` |  |
| `torch.utils.hipify.constants.CONV_TYPE` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L46` |  |
| `torch.utils.hipify.constants.CONV_VDPAU` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L40` |  |
| `torch.utils.hipify.constants.CONV_VERSION` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L13` |  |
| `torch.utils.hipify.constants.HIP_UNSUPPORTED` | constant | 否 | 否 | `torch/utils/hipify/constants.py:L62` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.C10_MAPPINGS` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L3458` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.CAFFE2_PATH_MAPPINGS` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L3515` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.CAFFE2_SPECIFIC_MAPPINGS` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L3491` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.CUDA_IDENTIFIER_MAP` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L357` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.CUDA_INCLUDE_MAP` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L291` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.CUDA_SPECIAL_MAP` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L2755` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.CUDA_TO_HIP_MAPPINGS` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L3527` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.CUDA_TYPE_NAME_MAP` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L27` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.MATH_TRANSPILATIONS` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L15` |  |
| `torch.utils.hipify.cuda_to_hip_mappings.PYTORCH_SPECIFIC_MAPPINGS` | constant | 否 | 否 | `torch/utils/hipify/cuda_to_hip_mappings.py:L3410` |  |
| `torch.utils.hipify.hipify_python.CurrentState` | enum | 否 | 否 | `torch/utils/hipify/hipify_python.py:L48` |  |
| `torch.utils.hipify.hipify_python.GeneratedFileCleaner` | class | 否 | 否 | `torch/utils/hipify/hipify_python.py:L113` | Context Manager to clean up generated files |
| `torch.utils.hipify.hipify_python.HipifyResult` | class | 否 | 否 | `torch/utils/hipify/hipify_python.py:L52` |  |
| `torch.utils.hipify.hipify_python.InputError` | exception | 否 | 否 | `torch/utils/hipify/hipify_python.py:L78` |  |
| `torch.utils.hipify.hipify_python.Trie` | class | 否 | 否 | `torch/utils/hipify/hipify_python.py:L695` | Creates a Trie out of a list of words. The trie can be exported to a Regex pattern. |
| `torch.utils.hipify.hipify_python.add_dim3` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L235` | adds dim3() to the second and third arguments in the kernel launch |
| `torch.utils.hipify.hipify_python.bcolors` | class | 否 | 否 | `torch/utils/hipify/hipify_python.py:L94` |  |
| `torch.utils.hipify.hipify_python.compute_stats` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L222` |  |
| `torch.utils.hipify.hipify_python.extract_arguments` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L1037` | Return the list of arguments in the upcoming function parameter closure. |
| `torch.utils.hipify.hipify_python.file_add_header` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L1017` |  |
| `torch.utils.hipify.hipify_python.file_specific_replacement` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L1005` |  |
| `torch.utils.hipify.hipify_python.find_bracket_group` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L465` | Finds the first balanced parentheses. |
| `torch.utils.hipify.hipify_python.find_closure_group` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L427` | Generalization for finding a balancing closure group |
| `torch.utils.hipify.hipify_python.find_parentheses_group` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L470` | Finds the first balanced bracket. |
| `torch.utils.hipify.hipify_python.fix_static_global_kernels` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L1028` | Static global kernels in HIP results in a compilation error. |
| `torch.utils.hipify.hipify_python.get_hip_file_path` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L546` | Returns the new name of the hipified file |
| `torch.utils.hipify.hipify_python.hip_header_magic` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L497` | If the file makes kernel builtin calls and does not include the cuda_runtime.h header, |
| `torch.utils.hipify.hipify_python.hipify` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L1092` |  |
| `torch.utils.hipify.hipify_python.is_caffe2_gpu_file` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L674` |  |
| `torch.utils.hipify.hipify_python.is_cusparse_file` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L655` |  |
| `torch.utils.hipify.hipify_python.is_out_of_place` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L619` |  |
| `torch.utils.hipify.hipify_python.is_pytorch_file` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L632` |  |
| `torch.utils.hipify.hipify_python.is_special_file` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L662` |  |
| `torch.utils.hipify.hipify_python.match_extensions` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L150` | Helper method to see if filename ends with certain extension |
| `torch.utils.hipify.hipify_python.matched_files_iter` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L159` |  |
| `torch.utils.hipify.hipify_python.openf` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L89` |  |
| `torch.utils.hipify.hipify_python.preprocess_file_and_save_result` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L197` |  |
| `torch.utils.hipify.hipify_python.preprocessor` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L817` | Executes the CUDA -> HIP conversion on the specified file. |
| `torch.utils.hipify.hipify_python.processKernelLaunches` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L273` | Replace the CUDA style Kernel launches with the HIP style kernel launches. |
| `torch.utils.hipify.hipify_python.replace_extern_shared` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L529` | Match 'extern __shared__ type foo[];' syntax and use HIP_DYNAMIC_SHARED() MACRO instead. |
| `torch.utils.hipify.hipify_python.replace_math_functions` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L478` | FIXME: Temporarily replace std:: invocations of math functions |
| `torch.utils.hipify.hipify_python.str2bool` | function | 是 | 否 | `torch/utils/hipify/hipify_python.py:L1081` | ArgumentParser doesn't support type=bool. Thus, this helper method will convert |

#### `torch.utils.hooks` （共 4 个，机制协同 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.hooks.BackwardHook` | class | 否 | 否 | `torch/utils/hooks.py:L93` | A wrapper class to implement nn.Module backward hooks. |
| `torch.utils.hooks.RemovableHandle` | class | 否 | L4-机制协同 | `torch/utils/hooks.py:L10` | A handle which provides the capability to remove a hook. |
| `torch.utils.hooks.unserializable_hook` | function | 是 | 否 | `torch/utils/hooks.py:L72` | Mark a function as an unserializable hook with this decorator. |
| `torch.utils.hooks.warn_if_has_hooks` | function | 否 | 否 | `torch/utils/hooks.py:L83` |  |

#### `torch.utils.jit` （共 10 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.jit.log_extract.extract_ir` | function | 否 | 否 | `torch/utils/jit/log_extract.py:L9` |  |
| `torch.utils.jit.log_extract.load_graph_and_inputs` | function | 否 | 否 | `torch/utils/jit/log_extract.py:L45` |  |
| `torch.utils.jit.log_extract.make_tensor_from_type` | function | 否 | 否 | `torch/utils/jit/log_extract.py:L30` |  |
| `torch.utils.jit.log_extract.no_fuser` | context_manager | 否 | 否 | `torch/utils/jit/log_extract.py:L95` |  |
| `torch.utils.jit.log_extract.run_baseline_no_fusion` | function | 是 | 否 | `torch/utils/jit/log_extract.py:L102` |  |
| `torch.utils.jit.log_extract.run_nnc` | function | 是 | 否 | `torch/utils/jit/log_extract.py:L107` |  |
| `torch.utils.jit.log_extract.run_nvfuser` | function | 是 | 否 | `torch/utils/jit/log_extract.py:L116` |  |
| `torch.utils.jit.log_extract.run_test` | function | 是 | 否 | `torch/utils/jit/log_extract.py:L78` |  |
| `torch.utils.jit.log_extract.time_cpu` | function | 否 | 否 | `torch/utils/jit/log_extract.py:L71` |  |
| `torch.utils.jit.log_extract.time_cuda` | function | 否 | 否 | `torch/utils/jit/log_extract.py:L66` |  |

#### `torch.utils.mkldnn` （共 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.mkldnn.to_mkldnn` | function | 否 | 否 | `torch/utils/mkldnn.py:L231` |  |

#### `torch.utils.mobile_optimizer` （共 3 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.mobile_optimizer.LintCode` | enum | 否 | 否 | `torch/utils/mobile_optimizer.py:L9` |  |
| `torch.utils.mobile_optimizer.generate_mobile_module_lints` | function | 是 | 否 | `torch/utils/mobile_optimizer.py:L76` | Generate a list of lints for a given torch script module. |
| `torch.utils.mobile_optimizer.optimize_for_mobile` | function | 是 | 否 | `torch/utils/mobile_optimizer.py:L15` | Optimize a torch script module for mobile deployment. |

#### `torch.utils.model_dump` （共 6 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.model_dump.burn_in_info` | function | 否 | 否 | `torch/utils/model_dump/__init__.py:L408` | Burn model info into the HTML skeleton. |
| `torch.utils.model_dump.get_info_and_burn_skeleton` | function | 否 | 否 | `torch/utils/model_dump/__init__.py:L424` |  |
| `torch.utils.model_dump.get_inline_skeleton` | function | 是 | 否 | `torch/utils/model_dump/__init__.py:L386` | Get a fully-inlined skeleton of the frontend. |
| `torch.utils.model_dump.get_model_info` | function | 是 | 否 | `torch/utils/model_dump/__init__.py:L213` | Get JSON-friendly information about a model. |
| `torch.utils.model_dump.get_storage_info` | function | 否 | 否 | `torch/utils/model_dump/__init__.py:L89` |  |
| `torch.utils.model_dump.hierarchical_pickle` | function | 否 | 否 | `torch/utils/model_dump/__init__.py:L119` |  |

#### `torch.utils.module_tracker` （共 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.module_tracker.ModuleTracker` | class | 是 | 否 | `torch/utils/module_tracker.py:L25` | ``ModuleTracker`` is a context manager that tracks the nn.Module hierarchy during execution |

#### `torch.utils.serialization` （共 2 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.serialization.config.load` | class | 否 | 否 | `torch/utils/serialization/config.py:L11` |  |
| `torch.utils.serialization.config.save` | class | 否 | 否 | `torch/utils/serialization/config.py:L19` |  |

#### `torch.utils.show_pickle` （共 4 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.show_pickle.DumpUnpickler` | class | 否 | 否 | `torch/utils/show_pickle.py:L63` |  |
| `torch.utils.show_pickle.FakeClass` | class | 否 | 否 | `torch/utils/show_pickle.py:L47` |  |
| `torch.utils.show_pickle.FakeObject` | class | 否 | 否 | `torch/utils/show_pickle.py:L13` |  |
| `torch.utils.show_pickle.main` | function | 否 | 否 | `torch/utils/show_pickle.py:L107` |  |

#### `torch.utils.tensorboard` （共 23 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.tensorboard.FileWriter` | class | 否 | 否 | `torch/utils/tensorboard/writer.py:L44` | Writes protocol buffers to event files to be consumed by TensorBoard. |
| `torch.utils.tensorboard.summary.audio` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L692` |  |
| `torch.utils.tensorboard.summary.compute_curve` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L830` |  |
| `torch.utils.tensorboard.summary.custom_scalars` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L724` |  |
| `torch.utils.tensorboard.summary.draw_boxes` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L599` |  |
| `torch.utils.tensorboard.summary.half_to_int` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L54` | Casts a half-precision float value into an integer. |
| `torch.utils.tensorboard.summary.histogram` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L467` | Output a `Summary` protocol buffer with a histogram. |
| `torch.utils.tensorboard.summary.histogram_raw` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L434` | Output a `Summary` protocol buffer with a histogram. |
| `torch.utils.tensorboard.summary.hparams` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L165` | Output three `Summary` protocol buffers needed by hparams plugin. |
| `torch.utils.tensorboard.summary.image` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L545` | Output a `Summary` protocol buffer with images. |
| `torch.utils.tensorboard.summary.image_boxes` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L582` | Output a `Summary` protocol buffer with images. |
| `torch.utils.tensorboard.summary.int_to_half` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L67` | Casts an integer value to a half-precision float. |
| `torch.utils.tensorboard.summary.make_histogram` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L489` | Convert values into a histogram proto using logic from histogram.cc. |
| `torch.utils.tensorboard.summary.make_image` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L616` | Convert a numpy representation of an image to Image protobuf. |
| `torch.utils.tensorboard.summary.make_video` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L653` |  |
| `torch.utils.tensorboard.summary.mesh` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L935` | Output a merged `Summary` protocol buffer with a mesh/point cloud. |
| `torch.utils.tensorboard.summary.pr_curve` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L803` |  |
| `torch.utils.tensorboard.summary.pr_curve_raw` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L777` |  |
| `torch.utils.tensorboard.summary.scalar` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L354` | Output a `Summary` protocol buffer containing a single scalar value. |
| `torch.utils.tensorboard.summary.tensor_proto` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L397` | Outputs a `Summary` protocol buffer containing the full tensor. |
| `torch.utils.tensorboard.summary.text` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L762` |  |
| `torch.utils.tensorboard.summary.video` | function | 否 | 否 | `torch/utils/tensorboard/summary.py:L642` |  |
| `torch.utils.tensorboard.writer.SummaryWriter` | class | 是 | 否 | `torch/utils/tensorboard/writer.py:L173` | Writes entries directly to event files in the log_dir to be consumed by TensorBoard. |

#### `torch.utils.throughput_benchmark` （共 2 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.throughput_benchmark.ExecutionStats` | class | 否 | 否 | `torch/utils/throughput_benchmark.py:L29` |  |
| `torch.utils.throughput_benchmark.format_time` | function | 是 | 否 | `torch/utils/throughput_benchmark.py:L6` | Define time formatting. |

#### `torch.utils.weak` （共 4 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.utils.weak.TensorWeakRef` | class | 是 | 否 | `torch/utils/weak.py:L349` | Wrapper around a weak ref of a Tensor that handles the _fix_weakref() call required when unwrapping a Tensor weakref. |
| `torch.utils.weak.WeakIdKeyDictionary` | class | 否 | 否 | `torch/utils/weak.py:L153` |  |
| `torch.utils.weak.WeakIdRef` | class | 否 | 否 | `torch/utils/weak.py:L75` |  |
| `torch.utils.weak.WeakTensorKeyDictionary` | constant | 否 | 否 | `torch/utils/weak.py:L346` |  |

### 4.3 关键半公开 / 实验 `_` 子模块 API（共 64 个）

> 以下 `_` 开头子模块虽非稳定公开 API，但被 FSDP2 / DTensor / TorchTitan / PTA 频繁引用或用于 DTensor 底层/调试，单独列出以便检索。

#### `torch.utils._debug_mode` （共 3 个，含 DTensor 相关 3 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.utils._debug_mode.DebugMode` | class | L3-显式适配 | `torch/utils/_debug_mode/_mode.py:L206` | DebugMode 源码显式检测 DTensor/DTensorSpec/LocalTensor 并记录 redistribute（torch/utils/_debug_mode/_mode.py:L206） |
| `torch.utils._debug_mode.get_active_debug_mode` | function | L3-显式适配 | `torch/utils/_debug_mode/_mode.py:L1112` | DebugMode 源码显式检测 DTensor/DTensorSpec/LocalTensor 并记录 redistribute（torch/utils/_debug_mode/_mode.py:L1112） |
| `torch.utils._debug_mode.hash_tensor_fn` | function | L3-显式适配 | `torch/utils/_debug_mode/_utils.py:L152` | wrapper over torch.hash_tensor |

#### `torch.utils._device` （共 4 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.utils._device.CURRENT_DEVICE` | constant | 否 | `torch/utils/_device.py:L10` |  |
| `torch.utils._device.DeviceContext` | class | 否 | `torch/utils/_device.py:L68` |  |
| `torch.utils._device.device_decorator` | function | 否 | `torch/utils/_device.py:L126` |  |
| `torch.utils._device.set_device` | function | 否 | `torch/utils/_device.py:L130` | Set the default device inside of the wrapped function by decorating it with this function. |

#### `torch.utils._foreach_utils` （共 2 个，含 DTensor 相关 2 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.utils._foreach_utils._foreach_supported_types` | constant | L3-显式适配 | `torch/utils/_foreach_utils.py:L28` | `torch.distributed.tensor` 导入时将 DTensor 显式注册至 `_foreach_supported_types`（torch/distributed/tensor/__init__.py:L81） |
| `torch.utils._foreach_utils._group_tensors_by_device_and_dtype` | function | L3-显式适配 | `torch/utils/_foreach_utils.py:L43` | `torch.distributed.tensor` 导入时将 DTensor 显式注册至 `_foreach_supported_types`（torch/distributed/tensor/__init__.py:L81） |

#### `torch.utils._python_dispatch` （共 15 个，机制协同 3 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.utils._python_dispatch.AliasInfo` | class | 否 | `torch/utils/_python_dispatch.py:L698` |  |
| `torch.utils._python_dispatch.BaseTorchDispatchMode` | class | 否 | `torch/utils/_python_dispatch.py:L447` |  |
| `torch.utils._python_dispatch.SchemaInfo` | class | 否 | `torch/utils/_python_dispatch.py:L705` |  |
| `torch.utils._python_dispatch.TensorWithFlatten` | constant | 否 | `torch/utils/_python_dispatch.py:L541` |  |
| `torch.utils._python_dispatch.TorchDispatchMode` | class | L4-机制协同 | `torch/utils/_python_dispatch.py:L72` | A ``TorchDispatchMode`` allows you to override the meaning of all |
| `torch.utils._python_dispatch.TraceableWrapperSubclass` | class | 否 | `torch/utils/_python_dispatch.py:L457` | Canonical protocol for wrapper tensor subclasses that PT2 can trace through. |
| `torch.utils._python_dispatch.any_torch_dispatch_mode_on_stack` | function | 否 | `torch/utils/_python_dispatch.py:L55` |  |
| `torch.utils._python_dispatch.autograd_would_have_decomposed` | function | 否 | `torch/utils/_python_dispatch.py:L822` | Suppose that an operator has CompositeImplicitAutograd decomp registered. |
| `torch.utils._python_dispatch.get_alias_info` | function | 否 | `torch/utils/_python_dispatch.py:L724` |  |
| `torch.utils._python_dispatch.is_in_any_mode_without_ignore_compile_internals` | function | 否 | `torch/utils/_python_dispatch.py:L51` |  |
| `torch.utils._python_dispatch.is_in_torch_dispatch_mode` | function | 否 | `torch/utils/_python_dispatch.py:L43` |  |
| `torch.utils._python_dispatch.is_traceable_wrapper_subclass` | function | L4-机制协同 | `torch/utils/_python_dispatch.py:L548` | Returns whether ``t`` is a tensor subclass that matches the |
| `torch.utils._python_dispatch.is_traceable_wrapper_subclass_type` | function | 否 | `torch/utils/_python_dispatch.py:L563` | Same as above, but takes a type argument instead of an instance. |
| `torch.utils._python_dispatch.return_and_correct_aliasing` | function | L4-机制协同 | `torch/utils/_python_dispatch.py:L880` | This function should be used by wrapper tensor ``__torch_dispatch__`` subclasses |
| `torch.utils._python_dispatch.transform_subclass` | function | 否 | `torch/utils/_python_dispatch.py:L574` | Given a traceable, wrapper tensor subclass ``t`` that implements |

#### `torch.utils._pytree` （共 39 个，机制协同 5 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.utils._pytree.Context` | constant | 否 | `torch/utils/_pytree.py:L132` |  |
| `torch.utils._pytree.DumpableContext` | constant | 否 | `torch/utils/_pytree.py:L136` |  |
| `torch.utils._pytree.FlattenFn` | constant | 否 | `torch/utils/_pytree.py:L134` |  |
| `torch.utils._pytree.FromDumpableContextFn` | constant | 否 | `torch/utils/_pytree.py:L138` |  |
| `torch.utils._pytree.LeafSpec` | class | 否 | `torch/utils/_pytree.py:L1386` |  |
| `torch.utils._pytree.PyTree` | constant | 否 | `torch/utils/_pytree.py:L133` |  |
| `torch.utils._pytree.PyTreeSpec` | constant | 否 | `torch/utils/_pytree.py:L1373` |  |
| `torch.utils._pytree.ToDumpableContextFn` | constant | 否 | `torch/utils/_pytree.py:L137` |  |
| `torch.utils._pytree.TreeSpec` | class | 否 | `torch/utils/_pytree.py:L1144` | Representing the structure of the pytree. |
| `torch.utils._pytree.UnflattenFn` | constant | 否 | `torch/utils/_pytree.py:L135` |  |
| `torch.utils._pytree.is_namedtuple` | function | 否 | `torch/utils/_pytree.py:L727` | Return whether the object is an instance of namedtuple or a subclass of namedtuple. |
| `torch.utils._pytree.is_namedtuple_class` | function | 否 | `torch/utils/_pytree.py:L734` | Return whether the class is a subclass of namedtuple. |
| `torch.utils._pytree.is_namedtuple_instance` | function | 否 | `torch/utils/_pytree.py:L747` | Return whether the object is an instance of namedtuple. |
| `torch.utils._pytree.is_structseq` | function | 否 | `torch/utils/_pytree.py:L779` | Return whether the object is an instance of PyStructSequence or a class of PyStructSequence. |
| `torch.utils._pytree.is_structseq_class` | function | 否 | `torch/utils/_pytree.py:L790` | Return whether the class is a class of PyStructSequence. |
| `torch.utils._pytree.is_structseq_instance` | function | 否 | `torch/utils/_pytree.py:L806` | Return whether the object is an instance of PyStructSequence. |
| `torch.utils._pytree.key_get` | function | 否 | `torch/utils/_pytree.py:L2292` | Given an object and a key path, return the value at the key path. |
| `torch.utils._pytree.keystr` | function | 否 | `torch/utils/_pytree.py:L2287` | Given a key path, return a pretty-printed representation. |
| `torch.utils._pytree.register_pytree_node` | function | L4-机制协同 | `torch/utils/_pytree.py:L212` | Register a container-like type as pytree node. |
| `torch.utils._pytree.tree_all` | function | 否 | `torch/utils/_pytree.py:L1839` |  |
| `torch.utils._pytree.tree_all_only` | function | 否 | `torch/utils/_pytree.py:L1887` |  |
| `torch.utils._pytree.tree_any` | function | 否 | `torch/utils/_pytree.py:L1848` |  |
| `torch.utils._pytree.tree_any_only` | function | 否 | `torch/utils/_pytree.py:L1928` |  |
| `torch.utils._pytree.tree_flatten` | function | L4-机制协同 | `torch/utils/_pytree.py:L1485` | Flattens a pytree into a list of values and a TreeSpec that can be used |
| `torch.utils._pytree.tree_flatten_with_path` | function | 否 | `torch/utils/_pytree.py:L2178` | Flattens a pytree like :func:`tree_flatten`, but also returns each leaf's key path. |
| `torch.utils._pytree.tree_is_leaf` | function | 否 | `torch/utils/_pytree.py:L1102` | Check if a pytree is a leaf. |
| `torch.utils._pytree.tree_iter` | function | 否 | `torch/utils/_pytree.py:L1526` | Get an iterator over the leaves of a pytree. |
| `torch.utils._pytree.tree_leaves` | function | 否 | `torch/utils/_pytree.py:L1543` | Get a list of leaves of a pytree. |
| `torch.utils._pytree.tree_leaves_with_path` | function | 否 | `torch/utils/_pytree.py:L2202` | Gets the leaves of a pytree like ``tree_leaves`` and returns each leaf's key path. |
| `torch.utils._pytree.tree_map` | function | L4-机制协同 | `torch/utils/_pytree.py:L1559` | Map a multi-input function over pytree args to produce a new pytree. |
| `torch.utils._pytree.tree_map_` | function | 否 | `torch/utils/_pytree.py:L1603` | Like :func:`tree_map`, but do an inplace call on each leaf and return the original tree. |
| `torch.utils._pytree.tree_map_only` | function | L4-机制协同 | `torch/utils/_pytree.py:L1769` | 机制协同：DTensor `_decompositions.py`/DCP `state_dict.py`/FSDP2 `_optim_utils.py` 高频调用 |
| `torch.utils._pytree.tree_map_only_` | function | 否 | `torch/utils/_pytree.py:L1829` |  |
| `torch.utils._pytree.tree_map_with_path` | function | 否 | `torch/utils/_pytree.py:L2252` | Like :func:`tree_map`, but the provided callable takes an additional key path argument. |
| `torch.utils._pytree.tree_structure` | function | 否 | `torch/utils/_pytree.py:L1551` | Get the TreeSpec for a pytree. |
| `torch.utils._pytree.tree_unflatten` | function | L4-机制协同 | `torch/utils/_pytree.py:L1511` | Given a list of values and a TreeSpec, builds a pytree. |
| `torch.utils._pytree.treespec_dumps` | function | 否 | `torch/utils/_pytree.py:L2098` |  |
| `torch.utils._pytree.treespec_loads` | function | 否 | `torch/utils/_pytree.py:L2117` |  |
| `torch.utils._pytree.treespec_pprint` | function | 否 | `torch/utils/_pytree.py:L2142` |  |

#### `torch.utils.data` （共 1 个）

| API | 类型 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|---|---|---|
| `torch.utils.data._utils.collate.collate` | function | 否 | `torch/utils/data/_utils/collate.py:L118` | General collate function that handles collection type of element within each batch. |


---

## 5. 工具类全量 API 清单：torch.autograd（`torch.autograd.*`）

### 5.1 公开 API 子模块概览（共 70 个公开 API）

| 子模块 | API 数 | 官方文档收录 | 涉及 DTensor (L1-L3) | 机制协同 (L4) |
|---|---:|---:|---:|---:|
| `torch.autograd` | 8 | 5 | 0 | 3 |
| `torch.autograd.forward_ad` | 6 | 6 | 0 | 0 |
| `torch.autograd.function` | 6 | 6 | 0 | 0 |
| `torch.autograd.functional` | 6 | 6 | 0 | 0 |
| `torch.autograd.grad_mode` | 4 | 4 | 0 | 0 |
| `torch.autograd.gradcheck` | 6 | 6 | 0 | 0 |
| `torch.autograd.graph` | 14 | 13 | 0 | 2 |
| `torch.autograd.profiler` | 8 | 8 | 0 | 0 |
| `torch.autograd.profiler_legacy` | 1 | 0 | 0 | 0 |
| `torch.autograd.profiler_util` | 9 | 8 | 0 | 0 |
| `torch.autograd.variable` | 2 | 2 | 0 | 0 |

### 5.2 公开 API 完整明细

#### `torch.autograd` （共 8 个，机制协同 3 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.Function` | class | 是 | L4-机制协同 | `torch/autograd/function.py:L646` | Base class to create custom `autograd.Function`. |
| `torch.autograd.backward` | function | 是 | L4-机制协同 | `torch/autograd/__init__.py:L255` | Compute the sum of gradients of given tensors with respect to graph leaves. |
| `torch.autograd.detect_anomaly` | class | 是 | 否 | `torch/autograd/anomaly_mode.py:L12` | Context-manager that enables anomaly detection for the autograd engine. |
| `torch.autograd.enable_grad` | class | 否 | 否 | `torch/autograd/grad_mode.py:L89` | Context-manager that enables gradient calculation. |
| `torch.autograd.grad` | function | 是 | L4-机制协同 | `torch/autograd/__init__.py:L434` | Compute and return the sum of gradients of outputs with respect to the inputs. |
| `torch.autograd.no_grad` | class | 否 | 否 | `torch/autograd/grad_mode.py:L22` | Context-manager that disables gradient calculation. |
| `torch.autograd.set_detect_anomaly` | class | 是 | 否 | `torch/autograd/anomaly_mode.py:L97` | Context-manager that sets the anomaly detection for the autograd engine on or off. |
| `torch.autograd.variable` | function | 否 | 否 | `torch/autograd/__init__.py:L641` |  |

#### `torch.autograd.forward_ad` （共 6 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.forward_ad.UnpackedDualTensor` | class | 是 | 否 | `torch/autograd/forward_ad.py:L141` | Namedtuple returned by :func:`unpack_dual` containing the primal and tangent components of the dual tensor. |
| `torch.autograd.forward_ad.dual_level` | class | 是 | 否 | `torch/autograd/forward_ad.py:L185` | Context-manager for forward AD, where all forward AD computation must occur within the ``dual_level`` context. |
| `torch.autograd.forward_ad.enter_dual_level` | function | 是 | 否 | `torch/autograd/forward_ad.py:L23` | Enter a new forward grad level. |
| `torch.autograd.forward_ad.exit_dual_level` | function | 是 | 否 | `torch/autograd/forward_ad.py:L47` | Exit a forward grad level. |
| `torch.autograd.forward_ad.make_dual` | function | 是 | 否 | `torch/autograd/forward_ad.py:L77` | Associate a tensor value with its tangent to create a "dual tensor" for forward AD gradient computation. |
| `torch.autograd.forward_ad.unpack_dual` | function | 是 | 否 | `torch/autograd/forward_ad.py:L151` | Unpack a "dual tensor" to get both its Tensor value and its forward AD gradient. |

#### `torch.autograd.function` （共 6 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.function.BackwardCFunction` | class | 是 | 否 | `torch/autograd/function.py:L424` | This class is used for internal autograd work. Do not use. |
| `torch.autograd.function.FunctionCtx` | class | 是 | 否 | `torch/autograd/function.py:L38` |  |
| `torch.autograd.function.FunctionMeta` | class | 是 | 否 | `torch/autograd/function.py:L473` | Function metaclass. |
| `torch.autograd.function.InplaceFunction` | class | 是 | 否 | `torch/autograd/function.py:L820` | This class is here only for backward compatibility reasons. |
| `torch.autograd.function.NestedIOFunction` | class | 是 | 否 | `torch/autograd/function.py:L940` | This class is here only for backward compatibility reasons. |
| `torch.autograd.function.once_differentiable` | function | 是 | 否 | `torch/autograd/function.py:L769` |  |

#### `torch.autograd.functional` （共 6 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.functional.hessian` | function | 是 | 否 | `torch/autograd/functional.py:L856` | Compute the Hessian of a given scalar function. |
| `torch.autograd.functional.hvp` | function | 是 | 否 | `torch/autograd/functional.py:L1098` | Compute the dot product between the scalar function's Hessian and a vector ``v`` at a specified point. |
| `torch.autograd.functional.jacobian` | function | 是 | 否 | `torch/autograd/functional.py:L587` | Compute the Jacobian of a given function. |
| `torch.autograd.functional.jvp` | function | 是 | 否 | `torch/autograd/functional.py:L366` | Compute the dot product between the Jacobian of the given function at the point given by the inputs and a vector ``v``. |
| `torch.autograd.functional.vhp` | function | 是 | 否 | `torch/autograd/functional.py:L997` | Compute the dot product between vector ``v`` and Hessian of a given scalar function at a specified point. |
| `torch.autograd.functional.vjp` | function | 是 | 否 | `torch/autograd/functional.py:L271` | Compute the dot product between a vector ``v`` and the Jacobian of the given function at the point given by the inputs. |

#### `torch.autograd.grad_mode` （共 4 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.grad_mode.enforce_grad_layout_policy` | class | 是 | 否 | `torch/autograd/grad_mode.py:L356` | Context-manager that controls the gradient layout policy enforcement. |
| `torch.autograd.grad_mode.inference_mode` | class | 是 | 否 | `torch/autograd/grad_mode.py:L213` | Context manager that enables or disables inference mode. |
| `torch.autograd.grad_mode.set_grad_enabled` | class | 是 | 否 | `torch/autograd/grad_mode.py:L144` | Context-manager that sets gradient calculation on or off. |
| `torch.autograd.grad_mode.set_multithreading_enabled` | class | 是 | 否 | `torch/autograd/grad_mode.py:L314` | Context-manager that enables or disables multithreaded backward. |

#### `torch.autograd.gradcheck` （共 6 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.gradcheck.GradcheckError` | exception | 是 | 否 | `torch/autograd/gradcheck.py:L31` | Error raised by :func:`gradcheck` and :func:`gradgradcheck`. |
| `torch.autograd.gradcheck.get_analytical_jacobian` | function | 是 | 否 | `torch/autograd/gradcheck.py:L854` |  |
| `torch.autograd.gradcheck.get_numerical_jacobian` | function | 是 | 否 | `torch/autograd/gradcheck.py:L322` | Compute the numerical Jacobian for a given fn and its inputs. |
| `torch.autograd.gradcheck.get_numerical_jacobian_wrt_specific_input` | function | 是 | 否 | `torch/autograd/gradcheck.py:L481` |  |
| `torch.autograd.gradcheck.gradcheck` | function | 是 | 否 | `torch/autograd/gradcheck.py:L2014` | Check gradients computed via small finite differences against analytical |
| `torch.autograd.gradcheck.gradgradcheck` | function | 是 | 否 | `torch/autograd/gradcheck.py:L2182` | Check gradients of gradients computed via small finite differences |

#### `torch.autograd.graph` （共 14 个，机制协同 2 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.graph.GradientEdge` | class | 是 | 否 | `torch/autograd/graph.py:L211` | Object representing a given gradient edge within the autograd graph. |
| `torch.autograd.graph.Node` | class | 否 | 否 | `torch/autograd/graph.py:L59` |  |
| `torch.autograd.graph.allow_mutation_on_saved_tensors` | context_manager | 是 | 否 | `torch/autograd/graph.py:L1003` | Context manager under which mutating tensors saved for backward is allowed. |
| `torch.autograd.graph.disable_saved_tensors_hooks` | context_manager | 是 | 否 | `torch/autograd/graph.py:L464` | Context-manager that disables the saved tensors default hooks feature. |
| `torch.autograd.graph.get_gradient_edge` | function | 是 | 否 | `torch/autograd/graph.py:L225` | Get the gradient edge for computing the gradient of the given Tensor. |
| `torch.autograd.graph.increment_version` | function | 是 | 否 | `torch/autograd/graph.py:L253` | Update autograd metadata tracking whether the given Tensor was modified in place. |
| `torch.autograd.graph.node_creation_hook` | class | 是 | 否 | `torch/autograd/graph.py:L499` | Context-manager that registers a hook called on each autograd Node created within it. |
| `torch.autograd.graph.queue_callback` | function | 是 | 否 | `torch/autograd/graph.py:L274` | Queue a callback to run after the current backward pass completes. |
| `torch.autograd.graph.region_activation_memory_budget` | function | 是 | 否 | `torch/autograd/graph.py:L574` | Set the activation memory budget for the region of a compiled forward |
| `torch.autograd.graph.register_multi_grad_hook` | function | 是 | L4-机制协同 | `torch/autograd/graph.py:L712` | Register a multi-grad backward hook. |
| `torch.autograd.graph.save_on_cpu` | class | 是 | 否 | `torch/autograd/graph.py:L390` | Context manager under which tensors saved by the forward pass will be stored on cpu, then retrieved for backward. |
| `torch.autograd.graph.saved_tensors_hooks` | class | 是 | L4-机制协同 | `torch/autograd/graph.py:L297` | Context-manager that sets a pair of pack / unpack hooks for saved tensors. |
| `torch.autograd.graph.set_override_stale_capture_stream` | function | 是 | 否 | `torch/autograd/graph.py:L654` | Control behavior when autograd detects a stale non-capturing stream during |
| `torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch` | function | 是 | 否 | `torch/autograd/graph.py:L647` | Whether to warn when the AccumulateGrad node's stream does not match the stream |

#### `torch.autograd.profiler` （共 8 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.profiler.EnforceUnique` | class | 是 | 否 | `torch/autograd/profiler.py:L1253` | Raises an error if a key is seen more than once. |
| `torch.autograd.profiler.KinetoStepTracker` | class | 是 | 否 | `torch/autograd/profiler.py:L1343` | Provides an abstraction for incrementing the step count globally. |
| `torch.autograd.profiler.emit_itt` | class | 是 | 否 | `torch/autograd/profiler.py:L1024` | Context manager that makes every autograd operation emit an ITT range. |
| `torch.autograd.profiler.emit_nvtx` | class | 是 | 否 | `torch/autograd/profiler.py:L1095` | Context manager that makes every autograd operation emit an NVTX range. |
| `torch.autograd.profiler.load_nvprof` | function | 是 | 否 | `torch/autograd/profiler.py:L1221` | Open an nvprof trace file and parse autograd annotations. |
| `torch.autograd.profiler.parse_nvprof_trace` | function | 是 | 否 | `torch/autograd/profiler.py:L1266` | Parse autograd annotations from an nvprof trace file. |
| `torch.autograd.profiler.profile` | class | 是 | 否 | `torch/autograd/profiler.py:L114` | Context manager that manages autograd profiler state and holds a summary of results. |
| `torch.autograd.profiler.record_function` | class | 是 | 否 | `torch/autograd/profiler.py:L888` | Context manager/function decorator that adds a label to a code block/function when running autograd profiler. |

#### `torch.autograd.profiler_legacy` （共 1 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.profiler_legacy.profile` | class | 否 | 否 | `torch/autograd/profiler_legacy.py:L33` | DEPRECATED: use torch.profiler instead. |

#### `torch.autograd.profiler_util` （共 9 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.profiler_util.EventList` | class | 是 | 否 | `torch/autograd/profiler_util.py:L29` | A list of profiling events with helper methods for analysis and visualization. |
| `torch.autograd.profiler_util.EventMetadata` | class | 否 | 否 | `torch/autograd/profiler_util.py:L566` |  |
| `torch.autograd.profiler_util.FormattedTimesMixin` | class | 是 | 否 | `torch/autograd/profiler_util.py:L521` | Helpers for FunctionEvent and FunctionEventAvg. |
| `torch.autograd.profiler_util.FunctionEvent` | class | 是 | 否 | `torch/autograd/profiler_util.py:L671` | Profiling information about a single function. |
| `torch.autograd.profiler_util.FunctionEventAvg` | class | 是 | 否 | `torch/autograd/profiler_util.py:L1015` | Averaged profiling statistics over multiple FunctionEvent objects. |
| `torch.autograd.profiler_util.Interval` | class | 是 | 否 | `torch/autograd/profiler_util.py:L551` |  |
| `torch.autograd.profiler_util.Kernel` | class | 是 | 否 | `torch/autograd/profiler_util.py:L563` |  |
| `torch.autograd.profiler_util.MemRecordsAcc` | class | 是 | 否 | `torch/autograd/profiler_util.py:L1155` | Acceleration structure for accessing mem_records in interval. |
| `torch.autograd.profiler_util.StringTable` | class | 是 | 否 | `torch/autograd/profiler_util.py:L1146` |  |

#### `torch.autograd.variable` （共 2 个）

| API | 类型 | 官方文档 | DTensor 相关性 | 源码位置 | 简要说明 |
|---|---|:---:|---|---|---|
| `torch.autograd.variable.Variable` | class | 是 | 否 | `torch/autograd/variable.py:L14` |  |
| `torch.autograd.variable.VariableMeta` | class | 是 | 否 | `torch/autograd/variable.py:L9` |  |
