# Llama3-8B 昇腾 NPU 训练测试用例报告

| 项 | 内容 |
|---|---|
| 被测对象 | TorchTitan v0.3.0（commit `086bf6c16`）Llama 3.1-8B 训练 |
| 测试平台 A | 8 x Ascend 910B2（A2），容器镜像 CANN 9.1.0-beta.1 |
| 测试平台 B | Ascend 950DT（A5），CANN 9.2.0 |
| 测试时间 | 2026-10-12 ~ 2026-10-13（A2）；A5 验证完成 |
| 测试脚本 | `run_llama3_npu_pp_1f1b.sh`、`run_llama3_npu_pp_dp_1f1b.sh`、`run_llama3_npu_pp_tp_gipe.sh`、`run_llama3_npu_pp_looped_1f1b.sh`、`run_llama3_npu_dp_tp.sh` |
| 日志目录 | `outputs_ascend/` |

## 0. 结论速览

1. **A2（910B2）上 5 个并行配置、共 6 个用例全部通过**：PP=2 1F1B、DP_shard2 x PP2 1F1B、TP2 x PP2 GPipe、PP=4 Interleaved1F1B、3D（DP2 x TP2 x PP2）+ checkpoint 保存/续训。100 步 loss 均从 ~12.25 收敛到 ~6.7~6.98，无 NaN、无报错。
2. **A2 需要 6 个 NPU 适配 patch**（`torchtitan/_npu_workarounds.py`），其中最关键的两个是 `create_block_mask` 退回 eager、`flex_attention` 回退到原生 SDPA。A2 上**无法使用 inductor 模式**。
3. **A5（950DT + CANN 9.2.0）上不需要上述两个 patch**：inductor 模式可用、`_compiled_create_block_mask` 生效、`flex_attention` 原生可用，完整训练跑通，loss 下降趋势与 A2 一致。
4. 共定位 **13 项缺陷**（D-01 ~ D-13）与 **1 类环境干扰**（E-01 / E-02）。缺陷按性质分四类：平台后端限制 4 项（D-06 ~ D-09）、配置与脚本口径 5 项（D-01 ~ D-05）、显存与检查点 3 项（D-10 ~ D-12）、数据加载 1 项（D-13）。环境干扰不是代码缺陷，但它的表象（PP 握手 EOFError）与代码 bug 高度相似，已在测试方法中固化为启动门禁。

## 1. 测试目标与范围

- 验证 TorchTitan v0.3.0 的 Llama 3.1-8B 训练在昇腾 NPU 上的功能可用性与数值正确性；
- 覆盖流水线并行（1F1B / GPipe / Interleaved1F1B）与数据并行、张量并行的组合；
- 验证分布式 checkpoint 的保存与续训（DCP load/save）；
- 梳理 A2 平台的能力边界，并给出 A5 平台的能力对照。

不在本次范围内：性能调优（MFU 优化）、精度量化、长步数收敛性验证。

## 2. 测试环境

### 2.1 硬件

| 项 | A2 平台 | A5 平台 |
|---|---|---|
| 芯片 | Ascend 910B2 x 8 | Ascend 950DT |
| 单卡 HBM | 65536 MB（torch 报 60.96 GiB） | - |
| 空闲基线占用 | ~3.4 GB/卡 | - |
| 机器属性 | 共享机器，多容器共存 | - |

### 2.2 软件栈

| 项 | A2 平台 | A5 平台 |
|---|---|---|
| CANN | 9.1.0-beta.1（容器镜像 `cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12`） | 9.2.0 |
| torch | 2.14.1+cpu | - |
| torch_npu | 2.14.1+git5973106 | - |
| Python | 3.11.16（conda env `/root/miniconda3/envs/torch214`） | - |
| torch.compile / inductor | **不可用**（NPU 侧无 Ascend triton 驱动） | **原生可用** |
| flex_attention | 无 eager 实现，需回退 SDPA | **原生可用** |
| `_compiled_create_block_mask` | 需退回 eager | **生效** |

> inductor和inductor，安装triton3.5.0和triton-ascend3.2.2


### 2.3 模型与数据

- 模型：Llama 3.1-8B，`8,030,261,248` 参数，资产位于 `assets/hf/Llama-3.1-8B`。
- 数据集：`c4_local`（本地 C4 分片，`/home/datasets/c4/en/`，1024 个 `c4-train.*.json.gz`，约 306 GB）。

### 2.4 公共训练参数

```
seq_len                 = 2048
local_batch_size        = 8       （每 dp rank 每步序列数）
pipeline mb_size        = 1       （pp_microbatches = local_batch / mb_size = 8）
expert_parallel_degree  = 1
--debug.seed            = 42      （未开启 --debug.deterministic）
metrics.log_freq        = 1
profiler                = 关闭
```

### 2.5 判读口径

- PP > 1 时 loss 只在最后一个 pipeline stage 计算，其余 stage 打印占位值（2 卡 PP=2 时为 `-1.0`，4 卡 PP=2 时为 `-2.0`）。因此各脚本用 `LOG_RANK` 指定真正计算 loss 的 rank（PP=2 两卡 → `0,1`；4 卡 PP=2 → `2`；4 卡 PP=4 → `3`；8 卡 3D → `4`）。

## 3. 测试用例清单

| 用例 | 并行配置 | 卡数 | 步数 | 配置函数 | 脚本 |
|---|---|---|---|---|---|
| TC-01 | PP=2, 1F1B | 2 | 100 | `llama3_8b_pp2_1f1b` | `run_llama3_npu_pp_1f1b.sh` |
| TC-02 | DP_shard=2 x PP=2, 1F1B | 4 | 100 | `llama3_8b_fsdp2_pp2_1f1b` | `run_llama3_npu_pp_dp_1f1b.sh` |
| TC-03 | TP=2 x PP=2, GPipe | 4 | 100 | `llama3_8b_tp2_pp2_gpipe` | `run_llama3_npu_pp_tp_gipe.sh` |
| TC-04 | PP=4, Interleaved1F1B | 4 | 100 | `llama3_8b_pp4_interleaved_1f1b` | `run_llama3_npu_pp_looped_1f1b.sh` |
| TC-05 | DP_shard=2 x TP=2 x PP=2, 1F1B, checkpoint phase 1 | 8 | 10 | `llama3_8b_fsdp2_tp2_pp2` | `run_llama3_npu_dp_tp.sh` |
| TC-06 | 同 TC-05，resume 续训（step 10 -> 20） | 8 | 10 | `llama3_8b_fsdp2_tp2_pp2` | `run_llama3_npu_dp_tp.sh resume` |

## 4. 测试结果

### 4.1 结果汇总

| 用例 | 全局 batch | 起始 loss | 结束 loss | 峰值显存/卡 | 末步 tps | 耗时 | 结果 |
|---|---|---|---|---|---|---|---|
| TC-01 | 8 | 12.22224 | 6.89915 | 59.81 GiB (98.12%) | 603 | 22m19s（100 步） | 通过 |
| TC-02 | 16 | 12.25352 | 6.69698 | 58.15 GiB (95.40%) | 566 | 24m15s（100 步） | 通过 |
| TC-03 | 8 | 12.25556 | 6.86253 | 33.83 GiB (55.50%) | 508 | 11m48s（100 步） | 通过 |
| TC-04 | 8 | 12.24934 | 6.97811 | 39.24 GiB (64.37%) | 764 | 8m20s（100 步） | 通过 |
| TC-05 | 16 | 12.25347 | 8.72928 | 33.30 GiB (54.64%) | 529 | 1m11s（10 步） | 通过 |
| TC-06 | 16 | 9.32052（step 11） | 8.09640（step 20） | 33.35 GiB (54.71%) | 523 | 1m11s（10 步） | 通过 |

> 峰值显存取该用例**所有 rank 中的最大值**（各 rank 的实测值见 4.2）。`末步 tps` 取最后一个训练 step 的 tps，各 rank 打印值一致。

> 各用例全局 batch 不同（PP 只在首 stage 喂数据，PP 纯并行时 global batch = local batch），因此 loss 曲线之间不构成严格对照。

### 4.2 用例详情

#### TC-01 PP=2, 1F1B（2 卡）

- 配置：`pp=2, dp_shard=1, tp=1`，`training.dtype=bfloat16`，`disable_cuda_graphs=True`。
- 结果：100/100 步完成，`Training completed`，退出码 0。
- loss：step 1 `12.22224` -> step 100 `6.89915`；grad_norm 由 `4.3438` 降至 `2.4531`。
- 显存：step 1 各 rank `45.61~47.14 GiB`，step 2 起稳定在 `59.27~59.81 GiB`；峰值 `59.81 GiB (98.12%)`（rank 0）—— 已贴近单卡上限（60.96 GiB）。
- 说明：本用例的峰值就是 A2 平台需要独占整卡的直接原因，见 5.4。

#### TC-02 DP_shard=2 x PP=2, 1F1B（4 卡）

- 配置：`pp=2, dp_shard=2, tp=1`，沿用上游 fp32 配方（`training.dtype` 未覆盖；`mixed_precision_param=bfloat16` 在 `dp_shard>1` 时经 `fully_shard` 生效）。
- 结果：100/100 步完成，退出码 0。
- loss：step 1 `12.25352` -> step 100 `6.69698`；grad_norm `3.9638` -> `2.0973`。
- 显存：step 1 各 rank `45.15~47.30 GiB`，step 2 起稳定在 `57.50~58.15 GiB`；峰值 `58.15 GiB (95.40%)`（rank 2）。
- 说明：**dp_shard=2 并没有换到可观的显存余量**（58.15 GiB vs TC-01 的 59.81 GiB）。原因是 2 路切分把 fp32 master weight / grad / Adam moments 减半，但 fp32 本身是 bf16 的两倍，两个效应相互抵消。若要靠切分换余量，需要配合 bf16 或切得更宽。
- 一致性：同一 DP 组的两个 rank（rank2 / rank3）loss 与 grad_norm 逐位一致。

#### TC-03 TP=2 x PP=2, GPipe（4 卡）

- 配置：`pp=2, tp=2, dp_shard=1`，`training.dtype=bfloat16`。
- 结果：100/100 步完成。
- loss：step 1 `12.25556` -> step 100 `6.86253`；grad_norm `4.2812` -> `3.0312`。
- 显存：step 1 各 rank `25.20~26.40 GiB`，step 2 起稳定在 `32.91~33.83 GiB`；峰值 `33.83 GiB (55.50%)`（rank 0）。
- 说明：TP 把参数与激活同时切开，是本轮显存最宽裕的 PP 配置之一。

#### TC-04 PP=4, Interleaved1F1B（4 卡）

- 配置：`pp=4, dp_shard=1, tp=1`。
- 结果：100/100 步完成。
- loss：step 1 `12.24934` -> step 100 `6.97811`；grad_norm `4.9688` -> `2.0625`。
- 显存：峰值 `39.24 GiB (64.37%)`（rank 0）。PP=4 各 stage 的驻留参数不同（stage 0 持 `tok_embeddings`，stage 3 持 `norm` + `lm_head`），因此各 rank 峰值差异明显：rank 0 `39.24 GiB`、rank 1 `32.43 GiB`、rank 2 `29.99 GiB`、rank 3 `38.10 GiB`。
- 性能：`764 tps`，为本轮 4 卡配置中吞吐最高（PP=4 把模型切成 4 段，单卡计算量最小、流水填充代价被摊薄）。
- 说明：v0.3.0 的 looped 调度走 `PipelineScheduleSingle` / `_PipelineScheduleRuntime`，与 1F1B 不同；测试期间未观察到显存随步数增长（无 P2P 缓冲泄漏）。

#### TC-05 / TC-06 3D DP_shard=2 x TP=2 x PP=2, 1F1B + checkpoint（8 卡）

- 配置：`pp=2, dp_shard=2, tp=2`，`checkpoint.enable=True`，`checkpoint.interval=50`。
- 脚本为两阶段设计：phase 1 跑到 `SAVE_STEPS=10` 并存 checkpoint；phase 2（`resume`）从该 checkpoint 续训到 `RESUME_STEPS=20`。20 步对齐上游 `torchtitan_recipes/tests/features.py` 中 `llama3_debugmodel_fsdp2_tp2_pp2_load` 的集成测试口径。
- TC-05（phase 1）实际运行了两次：
  - 第一次（06:58 启动）：10/10 步，loss `12.25347` -> `8.73552`，峰值 `33.30 GiB (54.64%)`，`529~530 tps`；末步落盘的是 **model only** 产物（日志：`Saving a model only checkpoint in torch.float32 at last step, step 10.`），耗时 `9.15s` —— 即 D-11 的触发现场。
  - 第二次（07:29 启动，加 `--checkpoint.no-last_save_model_only`）：同样 10 步，loss `12.25347` -> `8.72928`，峰值 `33.30 GiB (54.64%)`，`529 tps`；末步落盘完整 checkpoint（日志：`Saving a full checkpoint at last step, step 10.`），耗时 `36.82s`。
- TC-06（resume）：从第二次运行的 step-10 产物加载，加载耗时 `10.24s`；step 11 起续训，loss `9.32052` -> `8.09640`，显存自 step 11 起恒为 `33.35 GiB (54.71%)`，末步 `523 tps`；末步保存完整 checkpoint（step 20），耗时 `33.03s`；运行日志中 `Traceback|EOFError|RuntimeError|HCCL_E` 匹配数为 0。
- 说明 1：step 11 的 tps 只有 `124`（mfu 1.92%）是 resume 后首个 step 的 warmup 效应，从 step 12 起回到 `494~527 tps`。
- 说明 2（复现性）：两次 phase 1 的 **step 1 逐位一致**（loss `12.25347`、grad_norm `3.8909`），**step 2 起即分叉**（loss `11.47967` vs `11.47977`，grad_norm `9.6103` vs `9.6107`），到 step 10 已相差 `6.2e-3`。两次运行的脚本、配置、8 张卡、seed 完全相同，唯一差异是第二次多了 `--checkpoint.no-last_save_model_only`（只影响末步落盘，不影响训练数学）。因此这不是配置差异造成的，而是**未开启 `--debug.deterministic` 时的运行间不确定性**：`--debug.seed` 只固定初始权重与数据顺序，不保证 kernel / 集合通信的逐位可复现。见第 8 节后续建议第 4 条。

## 6. A2 平台能力边界

在 910B2 + CANN 9.1.0-beta.1 上，以下能力**不可用**，必须依赖 `torchtitan/_npu_workarounds.py` 的绕行实现：

| 能力 | A2 状态 | 绕行方式 | 限制 |
|---|---|---|---|
| `torch.compile` / inductor | 不可用（无 Ascend triton 驱动） | 无 | 整个训练无法走编译路径 |
| `create_block_mask` 编译版 | 不可用（`make_reduction` 签名不兼容） | 退回 eager | 每次构建 mask 不走编译 |
| `flex_attention` | 无 eager NPU kernel | 回退到原生 SDPA + `mask_mod` 显式建 mask | 不支持 `score_mod` / `lse`；假定 TP=1；额外 `O(B*L*S)` bool mask |
| **ComplexRoPE（complex64）** | 不支持索引与运算 | real/imag 拆成 float 张量 | 假定 TP=1 |
| dynamo 追踪 `copy` 用户对象 | 崩溃 | 恢复 `object.__new__` | 无 |
| OOM 报错信息 | 缺 capacity/allocated/reserved | excepthook 补打 | 无 |
| `torch.distributed.set_timeout` | 老版本缺失 | shim（当前 torch 2.14.1 已自带，实为 no-op） | 无 |

> 这些 patch 全部由 `_device_type() == "npu"` 守卫，在 CUDA / ROCm 机器上是 no-op；每个 patch 在日志中打印 `[NPU_WORKAROUND] Patch applied: <name>` 或 `Patch FAILED: ...`，可从运行日志确认实际生效项。

## 7. A5 平台验证

在 **Ascend 950DT + CANN 9.2.0** 上，A2 上缺失的三项能力全部可用，**无需 5.2 中的 D-06 / D-07 两个绕行 patch**：

| 能力 | A2（910B2 + CANN 9.1.0-beta.1） | A5（950DT + CANN 9.2.0） |
|---|---|---|
| inductor 模式（`torch.compile`） | 不可用 | **可用** |
| `_compiled_create_block_mask` | 需退回 eager（Patch 1） | **生效**，无需 patch |
| `flex_attention` | 需回退 SDPA（Patch 2） | **原生可用**，无需 patch |

验证方式与结论：

- 已在 A5 上完成完整训练验证，**训练可正常跑通**；
- 训练进度（loss 下降趋势）与 A2 类似，与 A2 的收敛表现一致；
\
对代码的影响：`_npu_workarounds.py` 中 Patch 1 / Patch 2 的适用性存在平台差异，建议在 A5 上运行时按需关闭这两个 patch，以真正走通编译路径与原生 flex attention。当前 patch 是按设备类型（`npu`）而非按芯片型号/能力判断的，A5 上会被一并应用 —— 这是后续需要处理的适配点。

## 8. 结论与后续建议

**结论**

1. TorchTitan v0.3.0 的 Llama 3.1-8B 训练在昇腾 NPU 上功能可用：PP（1F1B / GPipe / Interleaved1F1B）、DP_shard、TP 及其 3D 组合均能在 A2 上完成 100 步训练，loss 收敛正常。
2. 分布式 checkpoint 的保存与续训在 A2 上打通（完整 checkpoint 90 GB，加载 ~10s，保存 ~33-37s）。
3. A2 平台的能力短板集中在编译路径与 attention 后端，已由 6 个 patch 绕行；这些绕行在 A5 上不再需要。
4. 共享机器抢卡是本轮测试中**最耗调试成本**的干扰项，其表现形式（PP 握手 EOFError）与代码缺陷高度相似，已通过显存门禁 + signature 自动识别固化下来。

**后续建议**

1. **按平台能力而非仅按设备类型应用 patch**：A5 上应跳过 Patch 1 / Patch 2，以启用 inductor 与原生 flex_attention。这是当前最直接的适配缺口。
2. 清理 5.3 中的 4 项代码遗留（注释与代码不一致、不可用配置、过期注释、参数未透传）。
3. 补充 A5 的量化验证数据（loss / tps / 显存），使两个平台的对照具备数值依据。
4. 若需逐位复现性，必须开启 `--debug.deterministic`。本轮只设了 `--debug.seed 42`，因此不构成逐位复现承诺 —— 这一点有直接证据：TC-05 的两次 phase 1 运行（同脚本、同配置、同 8 卡、同 seed，仅 checkpoint 落盘选项不同）step 1 逐位一致，step 2 起即分叉，step 10 相差 `6.2e-3`。
5. 精确数值比对建议改用 `scripts/loss_compare.py` 读取 TensorBoard 结果（stdout 只打印 5 位有效数字）。

## 附录 A 日志与产物索引

```
outputs_ascend/
├── llama3_8b_pp_1f1b/            TC-01  日志/结构化日志/TensorBoard/comm trace
├── llama3_8b_pp_dp_1f1b/         TC-02
├── llama3_8b_pp_tp_gpipe/        TC-03
├── llama3_8b_pp_looped_1f1b/     TC-04
├── llama3_8b_3d_ckpt/            TC-05 / TC-06（含 checkpoint/step-10、step-20）
├── dp_tp_run.log                 TC-05 控制台输出（phase 1）
├── dp_tp_run2.log                TC-05 重跑（加 --checkpoint.no-last_save_model_only）
├── dp_tp_resume.log              TC-06 首次失败：Missing key
├── dp_tp_resume2.log             TC-06 失败：EOFError
├── dp_tp_resume3.log             TC-06 成功：step 10 -> 20
├── wait_dp_tp.log                抢卡等待器（按进程判定）
├── wait_resume.log               抢卡等待器（按显存判定，>= 40000 MB）
└── chip_monitor.log              每 60s 的逐卡占用快照（AICore% / HBM / PID）
```

单卡日志：`<用例目录>/torchrun_logs/<run-id>/attempt_0/<rank>/{stdout,stderr}.log`
结构化日志：`<用例目录>/structured_logs/training.global_rank_<0-7>.<时间戳>.jsonl`
TensorBoard：`<用例目录>/tb/<时间戳>/`

> **注意：checkpoint 张量分片已被清理。** `llama3_8b_3d_ckpt/checkpoint/{step-10,step-20}` 与 `modelonly-backup-step10/` 目前只剩 `.metadata`（目录 mtime 为 2026-10-13 09:38，在所有测试运行结束之后，推测是为释放磁盘空间而人工清理）。因此本报告中的 checkpoint 体积为推算/当时实测值，**这些产物已无法再用于复现加载**。若要重跑 TC-06，需先重跑 TC-05 phase 1 生成新的 step-10。

## 附录 B 复现命令

```bash
cd /home/cxy/titan/llama3
source /root/miniconda3/etc/profile.d/conda.sh && conda activate torch214

bash run_llama3_npu_pp_1f1b.sh        # TC-01
bash run_llama3_npu_pp_dp_1f1b.sh     # TC-02
bash run_llama3_npu_pp_tp_gipe.sh     # TC-03
bash run_llama3_npu_pp_looped_1f1b.sh # TC-04
bash run_llama3_npu_dp_tp.sh          # TC-05（phase 1，跑到 step 10 并保存）
bash run_llama3_npu_dp_tp.sh resume   # TC-06（phase 2，续训到 step 20）

# 共享机器上启动前先等干净窗口（每卡 free >= 40000 MB 连续 3 次采样）
bash wait_and_resume.sh
```

## 附录 C 本次涉及的文件改动

| 文件 | 改动 |
|---|---|
| `torchtitan/_npu_workarounds.py` | 新增，6 个 NPU 适配 patch |
| `torchtitan/train.py` | 新增 `import torchtitan._npu_workarounds`（在其他 torchtitan 导入之前） |
| `torchtitan/models/llama3/config_registry.py` | 新增 `llama3_8b_c4_local` 及 5 个并行配置 |
| `torchtitan/hf_datasets/text_datasets.py` | 新增 `_load_c4_local_dataset` 与 `c4_local` 数据集 |
| `torchtitan/components/metrics.py` | 日志增加 `max_active memory` 输出 |
| `.gitignore` | 忽略 `outputs_ascend/` |
| `run_llama3_npu_*.sh` | 新增 5 个测试脚本 |
| `wait_and_run_dp_tp.sh`、`wait_and_resume.sh`、`monitor_chips.sh` | 新增抢卡门禁与逐卡监控脚本 |
