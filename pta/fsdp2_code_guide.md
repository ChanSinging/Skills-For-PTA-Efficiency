# PyTorch FSDP2 代码导读

> 上游部分基于工作区 `main@1859e8b4716`，重点分析 `torch/distributed/fsdp/_fully_shard/` 下的 FSDP2 实现；第 13 节单独分析 PTA `v2.7.1@a65ceaf9d` 对 PyTorch 2.7.1 FSDP2 的 NPU patch。两个版本的内部函数签名存在差异，不应直接混用。

## 1. 一句话理解 FSDP2

FSDP2 是一种以“原始参数 + DTensor”为中心、通过 Module hooks 驱动的全分片实现：

- 静止时，参数、梯度和优化器状态以分片 DTensor 形式存在。
- 计算前，对一个参数组执行一次 `all_gather`，恢复完整参数。
- 计算后，释放完整参数，恢复分片参数。
- 反向后，将完整梯度打包后执行 `reduce_scatter`。
- HSDP 模式还会沿复制维执行一次 `all_reduce`。

核心入口是 `torch/distributed/fsdp/_fully_shard/_fully_shard.py` 中的 `fully_shard()`。

```text
持久态：Sharded DTensor 参数
        │
        │ pre-forward: all_gather
        ▼
计算态：完整原始参数
        │
        │ post-forward: reshard/free（可选）
        ▼
反向前：必要时再次 all_gather
        │
        │ autograd 计算完整梯度
        ▼
post-backward:
    FSDP  → reduce_scatter
    HSDP  → reduce_scatter → all_reduce
        │
        ▼
分片 DTensor 梯度 → optimizer.step()
```

## 2. FSDP2 文件职责

FSDP2 的核心实现集中在 `torch/distributed/fsdp/_fully_shard/`：

| 文件 | 主要职责 |
|---|---|
| `__init__.py` | 导出 `fully_shard`、`FSDPModule`、混合精度和 offload 策略 |
| `_fully_shard.py` | 用户入口、动态修改 Module MRO、`FSDPModule` 控制接口 |
| `_fsdp_api.py` | `MixedPrecisionPolicy`、`CPUOffloadPolicy`、可插拔通信接口 |
| `_fsdp_common.py` | Mesh 描述、训练状态、分片 placement 公共结构 |
| `_fsdp_init.py` | 校验 DeviceMesh、发现被管理参数、构造参数组 |
| `_fsdp_param.py` | 单个参数的分片、padding、DTensor、参数切换和 CPU offload |
| `_fsdp_param_group.py` | 核心调度器：hooks、通信、prefetch、stream 同步 |
| `_fsdp_collectives.py` | 参数打包、all-gather、梯度打包、reduce-scatter/all-reduce |
| `_fsdp_state.py` | 根状态、前后向 hooks、lazy init、异常恢复 |

推荐阅读顺序：

```text
_fully_shard.py
  → _fsdp_init.py
  → _fsdp_state.py
  → _fsdp_param_group.py
  → _fsdp_collectives.py
  → _fsdp_param.py
  → _fsdp_api.py / _fsdp_common.py
```

顶层 `torch/distributed/fsdp/__init__.py` 同时导出 FSDP1 和 FSDP2 API。`torch/distributed/_composable/fsdp/` 主要是兼容性重导出；checkpoint、memory tracker、pipeline 和 `replicate_with_fsdp` 等外围模块会复用 FSDP2 状态或参数组。

## 3. 初始化主线

调用 `fully_shard(module, ...)` 时依次完成以下工作。

### 3.1 解析 DeviceMesh

- 1D mesh：普通 FSDP。
- 2D mesh：默认 `(replicate, shard)`，即 HSDP。
- `DataParallelMeshDims`：从完整 SPMD mesh 中按名称提取或 flatten DP 维。
- 没有显式 mesh 时，基于默认 ProcessGroup 初始化一维 mesh。

对应入口是 `_fsdp_init.py::_get_mesh_info()`。

### 3.2 发现被管理参数

FSDP2 推荐从叶子模块向根模块 bottom-up 调用 `fully_shard`。已经被子 FSDP 管理的参数不会被父 FSDP 重复纳入。

调用 `fully_shard(module)` 会把当前 module 子树中尚未被更内层 FSDP 管理的参数组成一个通信组。只在顶层模型调用一次虽然可用，但会降低峰值显存节省和通信计算重叠能力。

### 3.3 构造 FSDPParam

每个原始参数会：

1. 根据 shard mesh 和 placement 切分；
2. 为不均匀的 dim-0 分片补齐；
3. 包装为分片 DTensor；
4. 记录完整、分片以及 post-forward 分片的 shape/stride；
5. 将分片 Parameter 注册回原 Module。

FSDP2 不会像 FSDP1 那样把所有参数永久表示为一个 `FlatParameter`。参数仍保留原始粒度，但通信前会临时打包。

### 3.4 构造 FSDPParamGroup

同一个参数组中的参数：

- 一次性打包；
- 用一次 all-gather 恢复；
- 用一次 reduce-scatter 归约。

`shard_placement_fn` 可以让不同参数使用不同 mesh/ProcessGroup。例如普通参数走 DP mesh，MoE expert 参数走 EP mesh。FSDP2 会按 shard ProcessGroup 和 replicate ProcessGroup 对参数分组。

### 3.5 动态修改 Module 类型

FSDP2 原地修改 Module 的类继承关系：

```text
FSDPLinear → FSDPModule → Linear
```

它不再使用一个外层 wrapper 包住原模型，因此原模型的方法和参数名称通常保持自然。

## 4. 参数状态机

`_fsdp_param.py::ShardedState` 定义三种状态。

### `SHARDED`

正常持久态。Module 上注册的是分片 DTensor，它也是 optimizer 直接看到的 Parameter。

### `UNSHARDED`

计算态。Module 上临时注册完整参数；原分片 Parameter 仍被 FSDP 保存，稍后重新注册。

### `SHARDED_POST_FORWARD`

当 `reshard_after_forward` 为整数时使用。前向后不恢复到原始 shard world size，而是分片到一个较小 mesh，用额外参数内存换取反向阶段规模更小的 all-gather。

状态切换不是简单修改枚举，而是通过 `setattr` 将 Module 上注册的 Parameter 对象切换为相应表示，并管理 all-gather 输出 storage 的分配与释放。

## 5. 一次训练迭代

### 5.1 前向前

`FSDPState._pre_forward()` 和 `FSDPParamGroup.pre_forward()` 完成：

1. 根模块 lazy init，确定完整 FSDP 嵌套结构。
2. 等待 optimizer stream 或用户提供的 post-optimizer event。
3. 将输入搬到目标设备。
4. 根据 `MixedPrecisionPolicy` 转换输入。
5. 调用 `FSDPParamGroup.unshard()`：
   - CPU offload 时执行 H2D；
   - 转换为 `param_dtype`；
   - 将同组参数打包到连续 buffer；
   - 执行 `all_gather_single`；
   - 拆包并注册完整参数。
6. 显式或隐式 prefetch 后续参数组。

### 5.2 前向后

`FSDPParamGroup.post_forward()` 根据 `reshard_after_forward` 决定参数状态：

- `True`：释放完整参数，恢复分片参数；反向前需要再次 all-gather。
- `False`：保留完整参数，省去反向前的第二次 all-gather。
- 整数：重分片到较小 mesh，反向前在较小 group 上 all-gather。
- `None`：非根模块等同于 `True`；根模块 lazy init 后自动改为 `False`。

根模块通常在 backward 开始时立即使用，因此默认保留完整参数更高效。

### 5.3 反向前

FSDP 在输出 Tensor 上注册 pre-backward hook。进入 `FSDPState._pre_backward()` 后：

- 必要时重新 all-gather 参数；
- 按前向执行顺序的逆序 prefetch 前一个参数组；
- 与 activation checkpoint 的重计算路径配合。

### 5.4 反向后

自定义 autograd Function 触发 `FSDPParamGroup.post_backward()`：

1. 收集本组完整参数梯度。
2. 可先将完整参数 reshard，尽早释放内存。
3. 按 rank 对梯度切块并拼到连续 reduce-scatter 输入 buffer。
4. 执行 reduce-scatter。
5. HSDP 再沿复制维执行 all-reduce。
6. 将通信输出切回各个参数的分片梯度。
7. 将梯度包装成 DTensor，写入 `sharded_param.grad`。
8. CPU offload 时将分片梯度 D2H，条件允许时使用异步 pinned-memory copy。

## 6. 必备通信算子

### 6.1 `all_gather_single`

默认实现位于 `_fsdp_collectives.py::DefaultAllGather`。

分类：**单算子**。

```text
FSDPParamGroup.unshard
  → foreach_all_gather
    → AllGather.__call__
      → dist.all_gather_single
        → ProcessGroup backend
          → NCCL AllGather / HCCL AllGather
```

用途：

- 前向计算前恢复完整参数。
- 如果前向后已经 reshard，则反向计算前再次恢复完整参数。
- 同一参数组打包成一个 collective，而不是每个参数单独通信。

### 6.2 `reduce_scatter_single`

默认实现位于 `_fsdp_collectives.py::DefaultReduceScatter`。

分类：**单算子**。

```text
FSDPParamGroup.post_backward
  → foreach_reduce
    → ReduceScatter.__call__
      → dist.reduce_scatter_single
        → NCCL ReduceScatter / HCCL ReduceScatter
```

用途：

- 对完整梯度进行数据并行归约；
- 每个 rank 只保留自己负责的梯度分片；
- 对纯 FSDP 来说，这是反向阶段的核心通信。

默认对 FP32/BF16 使用 `ReduceOp.AVG`；FP16 等具有更高溢出风险的 dtype，或启用强制 SUM 时，会在 collective 前后执行本地缩放。

### 6.3 `all_reduce`

调用位于 `_fsdp_collectives.py::foreach_reduce()`。

单独看 `dist.all_reduce` 是**单算子**；完整 HSDP 梯度同步则是组合流程：

```text
HSDP 梯度同步：组合算子
  ├─ shard 维：reduce_scatter_single
  └─ replicate 维：all_reduce
```

HSDP 的参数 placement 通常是：

```text
(Replicate(), Shard(0))
```

因此先在 shard group 中 reduce-scatter，再在 replicate group 中 all-reduce。

### 6.4 非训练主路径通信

#### `barrier`

启用 symmetric memory 时，`SymmMemAllocMixin` 使用一次 `dist.barrier` 强制初始化 communicator/rendezvous。它不是每轮训练的必备 collective。

#### DTensor `redistribute`

TP、EP 或完整 SPMD 模式下，如果梯度 placement 与 FSDP 期望不一致，`FSDPParam._get_grad_inner_tensor()` 会先执行 DTensor redistribution。实际原语依赖源/目标 placement，可能包含 all-gather、reduce-scatter、all-to-all 或 all-reduce，因此不能静态归类为固定单一原语。

### 6.5 最小通信集合

| 模式 | 必需 collective |
|---|---|
| 纯 FSDP | `all_gather_single` + `reduce_scatter_single` |
| HSDP | `all_gather_single` + `reduce_scatter_single` + `all_reduce` |
| 不 reshard 的根模块 | 前向一次 all-gather，通常省掉反向前的第二次 all-gather |
| `world_size=1` | collective 被本地 copy 替代 |
| SPMD/TP/EP 组合 | 可能额外产生 DTensor redistribution collective |

## 7. 通信打包与 stream 重叠

### 7.1 All-gather

`foreach_all_gather()` 的关键步骤：

1. 获取各参数的 all-gather 输入。
2. 混合精度时转换为 `param_dtype`。
3. 如果本组参数通信 dtype 不一致，将它们统一视为 `uint8` 字节流。
4. 把本 rank 的所有参数分片 copy 到 all-gather 输出 buffer 中属于本 rank 的区域。
5. 对整个连续 buffer 发起一次 `all_gather_single`。
6. 使用 `split_with_sizes_copy` 拆到各参数的完整输出 storage。

FSDP2 使用独立的：

- `all_gather_copy_in_stream`；
- `all_gather_stream`；
- 当前 compute stream。

这样可以让下一层的参数 copy-in、当前层 all-gather 和前向计算形成流水。

### 7.2 Reduce-scatter

`foreach_reduce()` 的关键步骤：

1. `chunk_cat` 把完整参数梯度按 rank 排列到连续输入 buffer。
2. 必要时转换为 `reduce_dtype`。
3. 执行 pre-divide。
4. 在 `reduce_scatter_stream` 上执行一次 `reduce_scatter_single`。
5. HSDP 在 `all_reduce_stream` 上继续执行 all-reduce。
6. 执行 post-divide 和 dtype 恢复。
7. 为各参数创建输出 view 并包装为分片 DTensor 梯度。

`set_reduce_scatter_max_input_buffers(K)` 控制最多保留多少个在途 reduce-scatter 输入 buffer：较大的 K 可以减少通信暴露造成的 compute stall，但会提高峰值显存。

默认 all-gather 和 reduce-scatter 虽然使用不同 CUDA stream，却共用同一个 ProcessGroup/NCCL communicator，网络执行仍可能串行。`set_separate_reduce_scatter_group(True)` 会建立独立 communicator，使反向 all-gather 与 reduce-scatter 有机会真正并行。

## 8. FSDP2 主要特性

### 参数与组合能力

- 原始参数语义：持久分片参数以 DTensor 暴露。
- 1D FSDP 和 2D HSDP。
- 通过命名 mesh 维支持多维 SPMD、TP、EP 组合。
- `shard_placement_fn` 支持非 dim-0 分片和 per-parameter mesh。
- layer-by-layer 参数组，实现通信计算重叠。
- `fully_shard([module_a, module_b])` 将多个模块放入同一通信组，适合 tied weights、chunked loss 等场景。

### 精度与内存

- `param_dtype`：完整参数和 all-gather 的 dtype。
- `reduce_dtype`：梯度 reduce-scatter/all-reduce 的 dtype。
- `output_dtype`：模块输出 dtype。
- `cast_forward_inputs`：模块边界输入转换。
- 参数、梯度和 optimizer state 的 CPU offload。
- pinned memory 与异步 H2D/D2H。
- `reshard_after_forward` 支持内存与通信次数之间的权衡。

### 梯度控制

- `set_requires_gradient_sync(False)`：FSDP2 版 `no_sync`。
- HSDP 可只执行 reduce-scatter、暂不 all-reduce，用于梯度累积。
- 可关闭 backward unshard，适合明确知道参数不参与反向计算的场景。
- 可为 unused parameter 构造零梯度，避免不同 rank collective 顺序不一致。
- 支持自定义 gradient divide factor 和仅使用 SUM collective。

### 通信扩展

- 显式和隐式 forward/backward prefetch。
- 自定义 `AllGather`、`ReduceScatter` 实现。
- 自定义 all-reduce hook。
- ProcessGroup allocator，用于后端优化的通信 buffer 分配。
- symmetric memory 和 NCCL zero-copy 优化路径。
- reduce-scatter 独立 ProcessGroup。
- Pipeline Parallel 多个 FSDP root 共享通信 context。

### 运行时能力

- 手动 `unshard(async_op=True)` 和 `reshard()`。
- 注册自定义非 `forward` 方法作为 FSDP forward 方法。
- 与 activation checkpoint hooks 协作。
- grouped modules 和 partial forward 支持。
- 某轮训练异常后通过 root module 的 `reset_iter_state()` 恢复内部状态。

## 9. FSDP1 与 FSDP2 对比

| FSDP1 | FSDP2 |
|---|---|
| `FullyShardedDataParallel(module)` wrapper | `fully_shard(module)` 原地组合 |
| 以 `FlatParameter`/handle 为核心 | 以原始参数、DTensor、参数组为核心 |
| 大量运行状态集中在 wrapper | `FSDPState`、`FSDPParamGroup`、`FSDPParam` 分层 |
| 使用 `FULL_SHARD/HYBRID_SHARD` 等策略枚举 | 由 DeviceMesh 和 placement 表达 |
| `no_sync()` context | `set_requires_gradient_sync(False)` |
| 与 TP 等并行方式组合复杂 | DTensor/SPMD 是核心设计的一部分 |
| 通信扩展能力较固定 | AllGather/ReduceScatter 是显式可插拔接口 |

## 10. 重要控制接口

| API | 用途 |
|---|---|
| `reshard()` | 释放完整参数并恢复分片 Parameter |
| `unshard(async_op=False)` | 手工恢复完整参数，可返回异步 handle |
| `reset_iter_state()` | forward/backward 异常后的状态恢复 |
| `set_requires_gradient_sync()` | 开关完整梯度同步 |
| `set_requires_all_reduce()` | HSDP 中只开关复制维 all-reduce |
| `set_reshard_after_forward()` | 运行时切换前向后是否 reshard |
| `set_reshard_after_backward()` | 梯度累积时以内存换下一轮 all-gather |
| `set_modules_to_forward_prefetch()` | 显式前向参数预取 |
| `set_modules_to_backward_prefetch()` | 显式反向参数预取 |
| `set_custom_all_gather()` | 替换 all-gather 通信及内存策略 |
| `set_custom_reduce_scatter()` | 替换 reduce-scatter 通信及内存策略 |
| `set_all_reduce_hook()` | 在 reduce-scatter 或 HSDP all-reduce 后执行自定义通信 |
| `set_separate_reduce_scatter_group()` | 为 RS 建独立 communicator |
| `set_reduce_scatter_max_input_buffers()` | 调整 RS 重叠和显存之间的权衡 |
| `set_allocate_memory_from_process_group_for_comm()` | 使用后端提供的通信 buffer allocator |
| `set_symm_mem_for_comm()` | 启用 symmetric memory 通信路径 |
| `register_fsdp_forward_method()` | 为非 `forward` 方法补齐 FSDP hooks |
| `share_comm_ctx()` | 多个 FSDP root 共享通信 streams |

## 11. 当前实现限制

- 不支持标量参数。
- 参数必须 contiguous。
- 非 dim-0 分片目前要求均匀切分。
- DTensor 参数暂不支持 `reshard_after_forward=<int>` 的较小 mesh 重分片。
- 完整 SPMD mesh 配合 `dp_mesh_dims` 时，也不支持整数形式的 `reshard_after_forward`。
- 多 param-group 模式暂不支持统一设置自定义 all-gather、reduce-scatter 或 all-reduce hook。
- 不支持 `deepcopy`，应通过 state dict 序列化。
- FSDP2 包装模块如果返回 view，随后对 view 做原地修改，可能使 pre-backward hook 丢失，应改用 out-of-place 操作或先 `clone()`。
- forward/backward 中途抛异常后，必须在 root `FSDPModule` 上调用 `reset_iter_state()`；失败迭代的梯度和 partial-reduce 累积状态会被丢弃。
- `fully_shard([a, b, ...])` 的每次独立 partial/chunk 调用都会注册各自的 post-backward 节点，可能产生多次 reduce-scatter。

## 12. 阅读源码时最重要的几个结论

1. **DTensor 负责持久分片语义，FSDPParamGroup 负责训练时通信。** 不要把 FSDP2 理解成简单调用 DTensor `redistribute` 完成全部工作。
2. **通信批次的边界由 `fully_shard()` 调用位置决定。** 每次调用形成一个参数组，所以通常应 bottom-up、按层包裹。
3. **`reshard_after_forward` 决定反向前是否需要第二次 all-gather。** 它是最重要的显存/通信权衡之一。
4. **纯 FSDP 的核心原语只有 all-gather 和 reduce-scatter。** all-reduce 是 HSDP 复制维同步所需。
5. **不同 CUDA stream 不等于不同 communicator。** 要让 backward all-gather 与 reduce-scatter 在网络上并发，需要独立 ProcessGroup。
6. **optimizer 直接操作分片 DTensor Parameter。** 完整参数只是前后向计算期间的临时注册对象。
7. **HSDP 是组合通信。** 其梯度路径必须递归拆成 shard 维 reduce-scatter 和 replicate 维 all-reduce 两个叶子原语。

## 13. PTA 2.7.1 的 NPU FSDP2 patch

本节对应以下代码：

```text
D:/Dataall/dev/open-source/pta/v2.7.1/
├─ torch_npu/distributed/fsdp/
│  ├─ __init__.py
│  ├─ _fsdp_collectives.py
│  └─ _add_fsdp_patch.py
└─ torch_npu/_init/patches/distributed_patches.py
```

### 13.1 总体定位

PTA 2.7.1 没有重新实现一套 FSDP2。它复用 PyTorch 2.7.1 的 `torch.distributed.fsdp.fully_shard`，通过 PrivateUse1 kernel 注册和 Python monkey patch 完成 NPU 适配与性能增强：

```text
PyTorch 2.7.1 FSDP2
  ├─ 参数、状态机、hooks、DTensor：继续使用上游实现
  ├─ 本地 pack/unpack kernel：注册 PrivateUse1/NPU 实现
  ├─ 设备兼容：patch root pre-forward/finalize-backward
  ├─ 通信路径：替换 foreach_all_gather/foreach_reduce
  └─ 后端 collective：ProcessGroupHCCL → HCCL
```

这套 patch 与 PyTorch 2.7.1 的私有 FSDP2 接口强绑定。例如 2.7.1 的 `all_gather_copy_in` schema 包含 `world_size`、`dtype` 和 `device`，与当前 PyTorch main 的 schema 已经不同。

### 13.2 三个 FSDP patch 文件

| 文件 | 作用 |
|---|---|
| `torch_npu/distributed/fsdp/__init__.py` | 注册 NPU collective kernels，导出 PTA 包装后的 `fully_shard` |
| `_fsdp_collectives.py` | 为上游 `torch.library` 的 FSDP pack/unpack 算子注册 `PrivateUse1` 实现 |
| `_add_fsdp_patch.py` | 必需设备适配、通信 buffer cache、collective 替换和重计算优化 |

此外，`torch_npu/_init/patches/distributed_patches.py` 负责在 `torch.distributed.fsdp` 已导入或将要导入时触发必需 patch，同时把上游 `ShardedGradScaler` 替换成 NPU 实现。

### 13.3 Patch 的生效时机

PTA 将 patch 分为两层。

#### 导入时必需 patch

导入 `torch_npu` 后，`_install_fsdp_patch_trigger()` 通过 post-import finder 监听 `torch.distributed.fsdp`。如果上游 FSDP 已经导入，则立即调用 `_apply_fsdp_patches()`；否则在它完成导入后调用。

最终 `_apply_fsdp_patch()` 固定替换三个点：

| 上游对象 | PTA 替换 | 目的 |
|---|---|---|
| `FSDPParamGroup.finalize_backward` | `_patched_finalize_backward` | 使用 `torch.npu.current_stream()` 等待遗留 all-gather event |
| `_fsdp_collectives._get_param_all_gather_inputs` | NPU 版本 | 同设备 foreach copy 使用 `non_blocking=True` |
| `FSDPState._root_pre_forward` | `_patched_root_pre_forward` | 将 `npu` 纳入设备分支，自动把 forward 输入搬到 NPU |

这一层是 NPU 正常运行所需的兼容 patch，不要求用户改用 PTA 的 `fully_shard` 包装函数。

#### 首次调用时增强 patch

推荐从 PTA namespace 导入：

```python
from torch_npu.distributed.fsdp import fully_shard

fully_shard(model, mesh=mesh)
```

这个包装函数在每次调用前进入 `_apply_fsdp_enhance_patch()`；全局标志 `_FSDP_ENHANCE_PATCH_APPLIED` 保证实际替换只发生一次，然后继续调用上游 `torch_fully_shard()`。

如果只调用 `torch.distributed.fsdp.fully_shard`，导入时必需 patch 仍然生效，但 `_apply_fsdp_enhance_patch()` 中的内存 cache、collective 替换和 post-forward 优化不会自动启用。

### 13.4 PrivateUse1 本地算子

`_fsdp_collectives.py` 注册三个 NPU 实现。它们都是本地内存整理算子，不是 HCCL 通信原语。

#### `fsdp::chunk_cat`

```text
完整梯度列表
  → contiguous
  → torch._chunk_cat
  → reduce-scatter 连续输入 buffer
```

它先保证输入和输出连续，再按 rank 分块并拼接，服务于 reduce-scatter copy-in。

#### `fsdp::all_gather_copy_in`

1. 分配 `world_size × local_input_numel` 的 all-gather 输出。
2. 取当前 rank 对应的 narrow view 作为本地输入。
3. 将本参数组各参数分片复制到该 view。
4. 同设备复制使用 `torch._foreach_copy_(..., non_blocking=True)`。

#### `fsdp::split_with_sizes_copy`

all-gather 完成后调用 `torch.split_with_sizes_copy`，把连续输出拆回每个参数的完整 storage。

因此 NPU all-gather 数据路径是：

```text
分片参数
  → PrivateUse1 all_gather_copy_in       本地打包
  → HcclAllGather                        跨 rank 通信
  → PrivateUse1 split_with_sizes_copy    本地拆包
  → 完整参数
```

### 13.5 NPU 通信内存 cache

`FSDPMemCache` 按 dtype 保存 buffer 列表，并用 `used` 标志管理复用。它覆盖两类临时大 buffer：

- all-gather 输出/输入 staging buffer；
- reduce-scatter 输入 staging buffer。

该能力默认关闭，通过 Module 的私有属性启用：

```python
model._use_mem_cache = True
from torch_npu.distributed.fsdp import fully_shard
fully_shard(model, mesh=mesh)
```

`FSDPParamGroup.__init__` 的 wrapper 会读取第一个 module 的 `_use_mem_cache`，再写入该组每个 `FSDPParam`。这是 PTA 2.7.1 的私有开关，不属于上游稳定 API。

复用时序由 event/stream 关系保证：

- all-gather 输出在 copy-out event 已建立依赖后标记为空闲；
- 隐式 forward prefetch 时，上一层延迟持有的输出在下一层等待相应 event 后释放；
- reduce-scatter 输入在 collective 提交后标记为可复用；上游 2.7.1 仍通过 `comm_ctx.reduce_scatter_state` 持有输入和完成 event，并在下一组梯度 copy-in 前让当前 stream 等待该 event，从而避免提前覆盖在途 buffer。

这项优化的目标不是减少通信量，而是降低反复申请大块通信 buffer 带来的 allocator 开销和内存碎片。

### 13.6 Patched all-gather

增强 patch 同时替换：

```text
torch.distributed.fsdp._fully_shard._fsdp_collectives.foreach_all_gather
torch.distributed.fsdp._fully_shard._fsdp_param_group.foreach_all_gather
```

必须同时替换两处，是因为 `_fsdp_param_group` 在模块导入时已经把函数绑定到自己的全局名称。

主流程为：

```text
_patched_foreach_all_gather
  ├─ _get_param_all_gather_inputs
  ├─ 普通路径：torch.ops.fsdp.all_gather_copy_in
  ├─ cache 路径：_custom_all_gather_copy_in
  └─ dist.all_gather_into_tensor
       └─ ProcessGroupHCCL::_allgather_base
            └─ hcclAllGather
```

与当前 PyTorch main 文档中的 `all_gather_single` 不同，PTA 2.7.1 对应的上游 API 名为 `all_gather_into_tensor`；两者在这里表达的是同一个等大小 base all-gather 语义。

分类：**单算子，底层原语为 `HcclAllGather`**。本地打包、dtype 转换、buffer cache 和 event 记录不增加通信原语数量。

### 13.7 Patched reduce-scatter 与 HSDP

增强 patch 同样替换 `_fsdp_collectives` 和 `_fsdp_param_group` 中持有的 `foreach_reduce`。

纯 FSDP 路径：

```text
_patched_foreach_reduce
  ├─ PrivateUse1 chunk_cat                本地梯度打包
  ├─ 可选 pre-divide                      本地计算
  ├─ dist.reduce_scatter_tensor
  │    └─ ProcessGroupHCCL::_reduce_scatter_base
  │         └─ hcclReduceScatter
  ├─ 可选 post-divide/dtype cast          本地计算
  └─ 切分并写回 DTensor 分片梯度
```

分类：**单算子，底层原语为 `HcclReduceScatter`**。

HSDP 路径：

```text
_patched_foreach_reduce
  ├─ shard group：dist.reduce_scatter_tensor
  │    └─ HcclReduceScatter
  └─ replicate group：dist.all_reduce
       └─ HcclAllReduce
```

分类：**组合算子，由 `HcclReduceScatter` + `HcclAllReduce` 两个叶子原语组成**。

如果 `all_reduce_grads=False`，本轮只执行 reduce-scatter，并把 partial reduce output 留给后续反向累积；恢复 all-reduce 时再合并并同步。

### 13.8 Post-forward/重计算优化

PTA 用三个 wrapper 调整 forward 与 backward 生命周期：

- `FSDPParamGroup.post_forward`：第一次执行上游逻辑后设置 `_skip_post_forward=True`；在对应 post-backward 之前的后续调用直接返回。
- `FSDPParamGroup.post_backward`：进入上游 post-backward 前将 `_skip_post_forward` 重置为 `False`。
- `FSDPState._post_forward`：备份和恢复 `_states_to_forward_prefetch`，避免 activation checkpoint 重计算期间错误消费或重复执行 forward-prefetch 状态。

这套逻辑用于避免 backward 重计算期间重复执行参数组 post-forward/reshard 生命周期及冗余通信。若 module 存在 `skip_custom_post_forward` 属性，PTA 会绕过 state 层的自定义逻辑并调用上游实现。

### 13.9 PTA 2.7.1 最终通信集合

| 场景 | Python collective | ProcessGroupHCCL | HCCL 叶子原语 |
|---|---|---|---|
| 参数恢复 | `all_gather_into_tensor` | `_allgather_base` | `hcclAllGather` |
| 纯 FSDP 梯度同步 | `reduce_scatter_tensor` | `_reduce_scatter_base` | `hcclReduceScatter` |
| HSDP shard 维 | `reduce_scatter_tensor` | `_reduce_scatter_base` | `hcclReduceScatter` |
| HSDP replicate 维 | `all_reduce` | `allreduce` | `hcclAllReduce` |

NPU patch 没有把 FSDP2 的核心通信改成 send/recv、all-to-all 或 broadcast。它改变的是设备适配、本地 pack/unpack、buffer 生命周期和重计算时序；核心通信拓扑仍然是：

```text
FSDP：AllGather + ReduceScatter
HSDP：AllGather + ReduceScatter + AllReduce
```
