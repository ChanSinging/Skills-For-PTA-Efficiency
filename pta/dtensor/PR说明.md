# DTensor RNG：FSDP2 CPU Offload 场景下随机数状态无法正确推进，导致 trunc_normal_ 拒绝采样死循环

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

## 2. 根因分析

### 已确认的触发根因

完整调用链
```shell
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
阻塞发生在 torch.nn.init.trunc_normal_() 执行 DTensor 随机初始化的路径中。

对比源码发现：PyTorch 2.12 对 `torch.nn.init.trunc_normal_()` 的算法修改，引入了与当前 Ascend NPU + FSDP2 CPU Offload 下的 DTensor 初始化路径不兼容或性能异常的行为。

具体来说：

- 2.11 使用逆 CDF 初始化，无循环拒绝采样。
- 2.12 使用 `normal_` → `mask.any` → `where` → `normal_` 的循环。
- 当操作对象是 DTensor 时，循环涉及 DTensor 分发、分片归约、随机数状态管理等额外路径。
- 当操作本地 Tensor 时，绕过了这些分布式逻辑，因此可以完成初始化。这也是本地补丁方案

当前的 Qwen3 模型中，输出层权重全局形状为 (151936, 2048)，约 3.11 亿个元素。2.12 的拒绝采样可能需要多轮执行，进一步放大额外开销。


## 4. 关联的PR分析

PyTorch 上游已经定位出与 TorchTitan 问题几乎完全相同的根因，也提出了针对性修复 PR，但截至 2026 年 10 月 8 日，两条主要修复 PR 仍处于 Open 状态，不能认为已经正式合入。

Issue #182116 报告 `trunc_normal_` 在 2.12 的初始化性能回退，并且已提出 PR 修复。其中 PR #196072 —— 跳过设备不匹配的 RNG Tracker 和 PR #199209 —— 修复 CPU 本地 Tensor 的 RNG 状态推进是最为关键。

其中 TorchTitan #4511 描述了与你相同的现象：模型在 `trunc_normal_` 初始化过程中卡死，因为随机数状态被反复恢复，拒绝采样无法收敛。

有两条关键的 PR：

### 方案 A：PR #196072 —— 跳过设备不匹配的 RNG Tracker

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

### 方案 B：PR #199209 —— 修复 CPU 本地 Tensor 的 RNG 状态推进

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

## 4. 迁移和适配 PTA


## 3. 根因结论

实际触发点是模型参数初始化阶段的 DTensor + `trunc_normal_`。

2.12 相比 2.11 改动了截断正态初始化算法，在当前 FSDP2 CPU Offload 场景中触发异常耗时或阻塞，使部分 rank 无法及时进入 DCP，最终造成其他 rank 等待超时。

当前的 Qwen3 模型中，输出层权重全局形状为 (151936, 2048)，约 3.11 亿个元素。2.12 的拒绝采样可能需要多轮执行，进一步放大额外开销。
