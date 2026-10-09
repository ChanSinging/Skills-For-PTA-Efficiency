# TorchTitan Qwen3-30B-A3B 分布式训练卡死问题分析总结

> 已完成根因路径验证，规避补丁有效

## 结论摘要

- **触发根因**：PyTorch 2.12 引入循环拒绝采样版 `trunc_normal_`；在 Ascend NPU + FSDP2 CPU Offload 场景下，DTensor 随机数状态推进异常，拒绝采样无法收敛，部分 rank 卡在参数初始化，其他 rank 等待超时（表现为 DCP/Gloo 超时）。
- **影响范围**：PyTorch 2.12 / 2.13 + FSDP2 CPU Offload + DTensor 参数 `trunc_normal_` 初始化；2.11 正常，2.12 叠加规避补丁后正常。
- **规避措施**：将 DTensor 参数的 `trunc_normal_` 初始化改为在本地 Tensor 上执行，已在完整 TorchTitan 训练中验证有效。
- **后续动作**：跟进上游修复 PR #196072、#199209；为 PTA 沉淀 DTensor 初始化专项回归用例；底层具体缺陷仍需算子级打点确认。

## 1. 问题背景

在 Ascend NPU 环境运行 TorchTitan Qwen3-30B-A3B 的 FSDP2 + TP + EP + PP-1F1B 分布式训练，加载已有 checkpoint 时出现卡死。

版本表现：

| 版本 | 结果 |
| --- | --- |
| PyTorch + PTA 2.11 | 正常 |
| PyTorch + PTA 2.12 | 卡死，最终 Gloo 超时 |
| PyTorch + PTA 2.13 | 出现同类超时现象 |
| 2.12 + 本次 DTensor 初始化规避补丁 | 正常运行 |

其中 4 卡配置为 DP Shard=2、TP=1、EP=2、PP=2，world size=4。开启了 FSDP2 CPU Offload，并在启动训练前执行 checkpoint 加载。

## 2. 完整定位过程

### 第一阶段：定位 DCP 超时位置

最初的 Python Traceback 为：

```text
Trainer.train()
  → checkpointer.load()
    → torch.distributed.checkpoint.load()
      → distW.reduce_scatter("plan", ...)
        → gather_object()
          → torch_npu._gather_object()
            → all_gather(object_size_list, local_size)
              → Gloo timeout 300000ms
```

初步怀疑 PyTorch 2.12 DCP 或 torch_npu 的 Gloo ProcessGroup 适配出现问题。

### 第二阶段：采集全部 rank 的调用栈

通过 `faulthandler.dump_traceback_later()` 每 45 秒抓取四个 rank 的 Python 栈。

发现四个 rank 并没有执行到同一个位置：

| Rank | 实际执行位置 |
| --- | --- |
| rank0、rank1 | 已进入 DCP `gather_object()` |
| rank2、rank3 | 仍在 `Trainer.__init__` → `init_weights()` |

由此确认：**DCP 不是最先出现阻塞的位置。** rank0/1 正在等待尚未进入 DCP 的 rank2/3。

### 第三阶段：定位模型初始化操作

rank2/3 的完整调用栈：

```text
Trainer.__init__()
  → Qwen3Model.init_weights()
    → Module.init_states()
      → Module._init_self_parameters()
        → Module._init_param()
          → torch.nn.init.trunc_normal_()
            → torch.nn.init._no_grad_trunc_normal_()
              → DTensor._dispatch_get_local_results_slow_path()
                → torch._ops.OpOverload.__call__()
```

阻塞发生在 `torch.nn.init.trunc_normal_()` 执行 DTensor 随机初始化的路径中。

这将排查范围从分布式通信收敛到了 DTensor 参数初始化。

### 第四阶段：比较 PyTorch 2.11 和 2.12 源码

查看上游社区相关 Issue 和 PR：

| 编号 | 作用 | 当前状态 |
| --- | --- | --- |
| Issue #182116 | 报告 `trunc_normal_` 在 2.12 的初始化性能回退 | 2026-05-18 关闭 |
| PR #174997 | 引入新的拒绝采样算法，解决低精度初始化数值问题 | 已进入上游代码，并非本次死锁的修复 |
| PR #196072 | 修复 CPU Offload 下 DTensor RNG 设备不匹配 | Open，尚未合入 |
| PR #199209 | 为 CPU 本地张量维护正确的随机数状态和分片偏移 | Open，尚未合入 |

查看 PyTorch 2.11 `init.py` 和 PyTorch 2.12 `init.py`，发现 `trunc_normal_` 的采样算法发生了重要变化。

涉及 PR：https://github.com/pytorch/pytorch/pull/174997

**2.11：逆 CDF 采样**

```python
tensor.uniform_(...)
tensor.erfinv_()
tensor.mul_(...)
tensor.add_(...)
tensor.clamp_(...)
```

**2.12：引入新的拒绝采样算法**

```python
result = tensor.normal_(mean, std)
while True:
    mask = (result < lo) | (result > hi)
    if not mask.any():
        break
    result = torch.where(
        mask,
        torch.empty_like(result).normal_(mean, std),
        result,
    )
```

新算法增加了循环、条件判断、额外 Tensor 分配和重复随机数生成，触发了更多 DTensor dispatch 操作。

### 第五阶段：独立复现与 A/B 验证

将 TorchTitan 中的问题提取为不依赖模型、数据集和 checkpoint 的 FSDP2 + CPUOffload + DTensor 独立测试。

| 用例 | 结果 |
| --- | --- |
| 2.12 + `trunc_normal_(DTensor)` | 卡住 |
| 2.12 + `normal_(DTensor)` | 通过 |
| 2.12 + `trunc_normal_(local_tensor)` | 通过 |

这证明异常与 `trunc_normal_` 和 DTensor 的组合有关，而不是本地 Tensor 的截断正态初始化普遍无法执行。

### 第六阶段：在完整 TorchTitan 中验证规避补丁

每次 clone TorchTitan 后自动修改 `torchtitan/protocols/module.py`，让使用 `trunc_normal_` 的 DTensor 参数改为初始化其本地 Tensor。

## 3. 根因分析

### 已确认的触发根因

PyTorch 2.12 对 `torch.nn.init.trunc_normal_()` 的算法修改，引入了与当前 Ascend NPU + FSDP2 CPU Offload 下的 DTensor 初始化路径不兼容或性能异常的行为。

具体来说：

- 2.11 使用逆 CDF 初始化，无循环拒绝采样。
- 2.12 使用 `normal_` → `mask.any` → `where` → `normal_` 的循环。
- 当操作对象是 DTensor 时，循环涉及 DTensor 分发、分片归约、随机数状态管理等额外路径。
- 当操作本地 Tensor 时，绕过了这些分布式逻辑，因此可以完成初始化。

在当前 Qwen3 模型中，输出层权重全局形状为 (151936, 2048)，约 3.11 亿个元素。2.12 的拒绝采样可能需要多轮执行，进一步放大额外开销。

### 尚未完全确定的底层机制

需要区分两种可能：

1. DTensor 的 `normal_()`、RNG Tracker、`mask.any()` 或 `where()` 在循环内存在极端性能问题。
2. DTensor 的分布式随机数控制或归约路径存在同步、控制流或后端兼容性问题。

当前调用栈和 A/B 测试尚不能证明具体是哪一个底层操作发生了永久死锁。

因此，工程上已经锁定触发根因，但底层具体缺陷仍需通过算子级打点确认。

相关源码：

- PyTorch #174997：`trunc_normal_` low precision fix
- DTensor `_dispatch.py`
- DTensor RNG Tracker

## 4. 修复方案

### 短期：使用已验证的 workaround

当前已验证有效的核心修改：

```python
from functools import partial
from torch.nn import init as nn_init
from torch.distributed.tensor import DTensor

init_fn = self._param_init[name]
is_trunc = isinstance(init_fn, partial) and init_fn.func is nn_init.trunc_normal_
if is_trunc and isinstance(param, DTensor):
    init_fn(param.to_local())
else:
    init_fn(param)
```

该方案保留 `trunc_normal_` 算法，但绕过 DTensor 的随机算子分发。

需要注意：`to_local()` 可能改变跨 rank 的 RNG 语义，特别是存在 Replicate 布局时。它适合作为当前验证场景的临时规避方案；正式修复需要验证初始化的随机数一致性，以及 checkpoint 是否完整覆盖模型参数。

### 长期：修复 DTensor 与新初始化算法的组合问题

推荐在 PyTorch `torch/nn/init.py` 与 `torch/distributed/tensor/` 两个模块之间联合排查。官方社区已经提出 PR 修改，待合入。

#### 方案 A：PR #196072 —— 跳过设备不匹配的 RNG Tracker

修改 `torch/distributed/tensor/_dispatch.py`。

修复思路很直接：只有本地 Tensor 所在设备与 RNG Tracker 管理的设备一致，才进入 Tracker 管理路径。

在 PyTorch 2.12 中，可以参考上游 PR，增加一个判断：

```python
if (
    random._rng_tracker
    and not first_local_arg.is_meta
    and random._rng_tracker.distribute_region_enabled
    and first_local_arg.device.type == random._rng_tracker._device.type # 新增判断
):
    # 原有的 RNG Tracker 逻辑
    ...
else:
    if maybe_user_generator is not None: # 新增判断
        op_info.local_kwargs["generator"] = maybe_user_generator
    local_results = op_call(*local_tensor_args, **op_info.local_kwargs)
```

对 NPU CPU Offload 场景：

```text
first_local_arg.device.type = cpu
random._rng_tracker._device.type = npu
```

条件不满足，直接执行本地 CPU 随机算子。

**优点**：修改很小，对当前死循环问题是最直接的兼容处理。

#### 方案 B：PR #199209 —— 修复 CPU 本地 Tensor 的 RNG 状态推进

修改 `torch/distributed/tensor/_random.py`。

这条 PR 更深入地解决 DTensor CPU Offload 的随机数语义问题。

核心代码在 `_distribute_region()` 的 `fork_rng` 上下文内部增加：

```python
torch.default_generator.manual_seed(
    int(state.seed.item()) ^ int(state.offset.item())
)
```

利用 DTensor RNG Tracker 已经计算出的 seed 和分片 offset，为 CPU 随机数生成器设置初始时的对应状态。

预期实现：

- 不同 shard 使用不同随机数序列。
- 相同 shard 的副本保持一致。
- 连续随机操作产生不同的数值。
- 退出 `fork_rng` 后，外部 CPU RNG 状态仍被恢复。
- NPU 设备自身的随机数流不应受到影响。

**优点**：不只是让 `trunc_normal_` 不再死循环，还试图保证 DTensor 的分布式随机数正确性。

如果最终确认是 RNG Tracker 路径，应针对 CPU Offload 的 DTensor 随机算子制定正确的 RNG 管理策略，而不是直接永久绕过它。

## 5. 最终结论

这次 TorchTitan 2.12 分布式训练异常，表面上是 DCP/Gloo `all_gather` 超时，实际触发点是模型参数初始化阶段的 DTensor + `trunc_normal_`。

2.12 相比 2.11 改动了截断正态初始化算法，在当前 FSDP2 CPU Offload 场景中触发异常耗时或阻塞，使部分 rank 无法及时进入 DCP，最终造成其他 rank 等待超时。

通过 faulthandler 多 rank 调用栈、独立 A/B 实验、local Tensor 对照，以及完整 TorchTitan 自动补丁验证，已经确认绕过 DTensor 的截断正态初始化分发路径可以恢复训练执行。

后续最值得投入的工作，是将这个最小复现纳入 PTA 的 PyTorch 版本跟随回归测试，并进一步定位 DTensor RNG/归约路径的具体缺陷，而不是把 Gloo timeout 当作根因处理。
