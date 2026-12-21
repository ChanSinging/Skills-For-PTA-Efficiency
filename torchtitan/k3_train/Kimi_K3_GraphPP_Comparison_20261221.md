# Kimi K3 GraphPP（Eager PP vs GraphPP vs Graph FSDP+EP）对比实验报告

实验日期：2026-12-17 至 2026-12-21。服务器：`177.45.25.1`；容器：`cxy_pta`；环境：`pt215`。

本报告汇总 Kimi K3 7B 模型接入社区 **GraphPP**（迁移自 `pytorch/torchtitan#6689`）后的全套 Ascend NPU 实验结果，包含两大主线：
1. **50 步正式验收对照**：8 卡 `Eager PP` vs 8 卡 `GraphPP`（`PP2 Interleaved1F1B + FSDP4 + EP4 + MC2`），验证长程精度对齐、稳态吞吐与显存收益；
2. **五组 Step-7 Profiling 全维对照**：在同机、同本地 C4 数据集、同 `seq_len=2048`、同 `full` 编译配置下，横向拆解 `8卡 Eager PP`、`8卡 GraphPP`、**`8卡 Graph FSDP8+EP8+MC2 + GA4`（严格同 8 卡、同全局 65,536 tok/步）**、`4卡 Graph FSDP4+EP4+MC2 + GA4` 与 `4卡 Graph FSDP4+EP4+MC2 (1-mb)` 的时间线、显存构成、算子分布、Triton 融合与 HCCL 通信，严格定量区分 **“入图（Graph）收益”** 与 **“流水线切分（PP2）得失”**。

---

## 1. 核心结论

### 1.1 都要开 PP2 时：GraphPP vs Eager PP（同 8 卡、同 65,536 tok/步）

- **稳态吞吐提升 `+11.6%`（50 步验收）**：Step 6–50 均值由 `5,585.3 tok/s/卡`（`28.11% MFU`）提升至 **`6,233.0 tok/s/卡`**（**`31.37% MFU`，`+3.26 pct`**）；8 步 Profiling 跑非采集稳态均值由 `5,452.0` 提升至 `6,411.6 tok/s/卡`（`+17.6%`）。
- **显存显著下降**：8 卡最大预留显存从 `41.84 GiB` 降至 **`36.42 GiB`**（**`-5.42 GiB / -13.0%`**）；Step-7 Profiling `rank0` 峰值活跃显存从 `33.81 GiB` 降至 `31.00 GiB`，动态激活峰值增量（`Peak Active - Min Active`）从 `30.03 GiB` 降至 **`19.03 GiB`（`-11.00 GiB / -36.6%`）**。
- **50 步精度完全对齐**：Step 50 loss `7.73124` vs `7.73258`（差 `+0.00134`）；50 步平均绝对 loss 差 `0.001384`、中位数 `0.001060`、最大 `0.005310`（Step 36）；`grad_norm` 逐位完全一致 **39/50 步**（最大差 `0.125`）。
- **加速根因**：整图静态捕获与编译大幅压低主机下发和碎片通信——`rank0` CPU Op 减少 **`-62.8%`**（`133,805 → 49,773`），CANN API 减少 **`-30.5%`**（`172,892 → 120,233`），FSDP `allGather` 合桶（`56 → 8` 次），Inductor 融合生成 `239` 类 Triton Kernel（`4,979` 次 / `179.8 ms`），`rank0` 未掩盖通信从 `489.2 ms` 降至 **`78.6 ms`**，前反向墙钟从 `1,733.2 ms` 降至 **`1,107.5 ms`（`-36.1%`）**。

### 1.2 都开 Graph 且严格同 8 卡：纯 PP2 的真实得失（8卡 `FSDP8+EP8+GA4` vs 8卡 `GraphPP`）

在**严格控制 8 卡、同 `seq_len=2048`、同全局 `65,536 tok/步`（单卡 `8,192 tok/卡/步`）**后，单机 8 卡上开 PP2 与不开 PP2 的真实权衡彻底清晰：

- **单机 8 卡吞吐代价：无 PP 明显更快（`36.42%` vs `32.23% MFU`，开 PP2 低 `-4.19 pct / -11.5%`）**
  - **8卡 `FSDP8+EP8+MC2 + GA4`（无 PP）**：稳态 **`7,236.4 tok/s/卡` / `36.42% MFU`**（全局 **`57,891 tok/s`**）；
  - **8卡 `GraphPP (PP2+FSDP4+EP4+MC2)`**：稳态 **`6,403.7 tok/s/卡` / `32.23% MFU`**（全局 **`51,230 tok/s`**）；
  - **原因拆解**：同为 8 卡时，双方单卡参数分片均为 `1/8`，`DistMuon + AdamW` 优化器耗时基本持平（`209.0 ms` vs `rank0 190.2 ms / rank4 208.9 ms`）；因此 PP2 在前反向多出的 **`+148.4 ms`**（`959.1 → 1,107.5 ms`，含 Bubble + P2P + 7层/6层负载不均）直接暴露为端到端步时增加（`1,174.4 → 1,314.8 ms`，`+12.0%`）。
- **单机 8 卡显存收益：PP2 独有且不可替代（`-21.39 GiB / -40.8%` 活跃显存，`-20.07 GiB / -35.6%` 预留显存）**
  - 即使同为 8 卡，`FSDP8+EP8+GA4` 仍需 `52.39 GiB` 峰值活跃显存 / `56.42 GiB` 预留显存（8 卡最大 `56.48 GiB`）；而 `GraphPP` 瓶颈卡 `rank0` 仅需 **`31.00 GiB` 活跃 / `36.35 GiB` 预留**（`rank4` 仅 `22.51 / 24.66 GiB`）；
  - **深度归因（按 `operator_memory.csv` 张量存活时长拆解）**：同总 token 下，**纯动态激活（存活 `<=500 ms`）反而是 `GraphPP rank0` 略高**（`15.21` vs `11.04 GiB`，因 `Interleaved1F1B` 存在多个在途微批）；真正省下的 **`-25.56 GiB`** 全来自 **“按层数算、且在多微批梯度累加期间必须全量保活的参数与未分片梯度”**——`FSDP8+EP8+GA4` 在 `first_microbatch` unshard + `last_microbatch` reduce-scatter 策略下，需整步捂住全部 13 层的跨步常驻缓冲（`22.40 GiB`）与步内长驻 Unsharded 权重/未分片梯度（存活 `>500 ms`，`18.95 GiB`，合计 `41.35 GiB`）；而 `PP=2` 将单卡层数砍半为 7/6 层，不增加 FSDP 通信次数即可将两项合计压降至 `15.79 GiB`（`11.97 + 3.82 GiB`），净省 **`-21.39 GiB`**（`-10.43 - 15.13 + 4.17`）。
- **定位结论**：单机 8 卡 7B 显存充裕时，纯 `Graph FSDP8+EP8` 本就是吞吐上限；**GraphPP 的核心价值在于多机大规模训练（将重通信 FSDP/EP 锁在机内、机间仅传轻量 P2P 激活）以及超大模型/多微批梯度累加（在不放大 FSDP 通信的前提下削减整层 unsharded 参数与未分片梯度显存）场景下，让必须开 PP 的训练任务也能完整吃到整图编译红利（相对 Eager PP 提速 `+11.6%`、省 `13%` 显存）**。

### 1.3 4 卡对照组与弱扩展闭环（4卡 1-mb / 4卡 GA4 / 8卡 GraphPP）

- **4 卡 1-mb（`16.91% MFU`）→ 4 卡 GA4（`32.50% MFU`）**：单卡仅 2,048 tok/步时 `DistMuon` 耗时占比高达 `55.9%`（`347.6 / 621.4 ms`）；开启 GA4 将单卡工作量拉齐至 8,192 tok/步后 MFU 立即回升至 `32.50%`。
- **4 卡 GA4（`32.50%`）→ 8 卡 GraphPP（`32.23%`）**：反映 4 卡通过 PP=2 扩容到 8 卡的**弱扩展效率高达 `99.2%`**（全局吞吐 `25,835 → 51,230 tok/s`，`1.98×`），但必须指出：该对照中 `DistMuon` 从 `361.2 ms` 降至 `190.2 ms` 的收益来源于**总卡数翻倍（参数分片由 `1/4 → 1/8`）**，同 8 卡下的 `FSDP8` 同样享有此优化器加速。

### 1.4 Profiling 定位到的共性与后续优化方向

1. **Stage 切分均衡**：当前 `rank0`（Stage 0+2，7 层）与 `rank4`（Stage 1+3，6 层）不均衡导致 `rank4` 存在 `680.5 ms` P2P 等待，均衡 MoE 层分配可显著收窄与 `FSDP8+EP8` 的 MFU 差距；
2. **上游 `chunked_loss + grad_accumulation` 下 `lm_head` 未完全合桶**：`GraphPP rank4` 存在 `71` 次 `reduceScatter`（含 64 次 27 MB 分片），`4卡 GA4` 与 **`8卡 FSDP8+EP8+GA4`** 均同样多出 `47 - 23 = 24` 次 `lm_head` 分片 `reduceScatter`（3 个非末 microbatch × 8 chunks），证实属于上游梯度累加与 `chunked_loss` 的共性问题，而非 GraphPP 引入的回归；
3. **继续增大 `num_tokens_per_train_step`（更多 microbatches）**：可同步摊薄 PP Bubble 与 `DistMuon` 占比。

---

## 2. 环境与源码基线

| 项目 | 受测值 |
| --- | --- |
| 硬件 | 单机 `8 × Ascend 950DT`（每卡 HBM 约 `91.75 GiB`） |
| 服务器 / 容器 | `177.45.25.1` / `cxy_pta` |
| Python | `/home/qsc/miniconda3/envs/pt215/bin/python`（Python `3.12.16`） |
| PyTorch / torch_npu | `2.15.0+cpu` / `2.15.0+git1a25e6b` |
| Triton / CANN | `triton-ascend 3.6.0` / `CANN 9.2.0` |
| TorchTitan | `v0.4.0`（`/home/cxy/titan/torchtitan`） |
| TorchTitan-Ascend | `/home/cxy/titan/torchtitan-ascend-graphpp`（基于 `5ba189c`，本地开发分支 `feat/kimi-k3-graph-pp`） |
| 数据集与确定性 | 本地 C4 `/data/datasets/c4`，`ConcatThenSplitPacking`，`max_context_length=2048`，`max_num_documents=16`，`seed=42`，`deterministic=True`，`shuffle=False` |

**`feat/kimi-k3-graph-pp` 核心改动（16/16 CPU 单元测试通过）**：
- `torchtitan_ascend/experiments/graph_trainer/graph_pp.py`：Ascend GraphPP Pass 调度、FSDP 分桶作用域、`compile_lock` 与 `split_with_sizes_copy` fallback；
- `torchtitan_ascend/patches/distributed/graph_pp_contiguous.py`：复用上游 `pytorch/torchtitan#6689` 思路的 v0.4.0 补丁 + HCCL P2P 张量连续性保障；
- `torchtitan_ascend/experiments/graph_trainer/models/kimi_k3.py`：GraphPP 场景 `attn_res_cache` 与 K3 跨 Stage 支持；
- `torchtitan_ascend_recipes/graph_trainer/kimi_k3.py`：新增 `kimi_k3_7b_reference_pp2_fsdp4_ep4_mc2` 与 `graph_trainer_kimi_k3_7b_pp2_fsdp4_ep4_mc2_full` 配方。

---

## 3. 实验矩阵与测量口径

模型统一为 **Kimi K3 7B** 纯文本参考配置（13 层、32 专家、top-k=2、BF16、varlen attention、`DistMuon + AdamW`、`attn_res + rmsnorm + gated_rmsnorm + mc2_routed_experts` NPU override，关闭 CUDA/ACL Graph）。

| 实验代号 | 配方函数 | 卡数 | 并行策略 | 全局 tok/步 | Microbatches | 单卡 tok/步 | 编译模式 | 步数 / Profiling |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| `eager_pp_50step` | `local_c4_recipes:eager_pp_7b_c4_50step` | 8 | PP2 (Interleaved1F1B) + FSDP4 + EP4 + MC2 | 65,536 | 8 | **8,192** | Eager | 50 步 / 无 |
| `graph_pp_50step` | `local_c4_recipes:graph_pp_7b_c4_50step` | 8 | PP2 (Interleaved1F1B) + FSDP4 + EP4 + MC2 | 65,536 | 8 | **8,192** | Graph `full` | 50 步 / 无 |
| `eager_pp_7b` | `prof_recipes:eager_pp_prof` | 8 | PP2 (Interleaved1F1B) + FSDP4 + EP4 + MC2 | 65,536 | 8 | **8,192** | Eager | 8 步 / Step 7 (`ranks=[0,4]`) |
| `graph_pp_7b` | `prof_recipes:graph_pp_prof` | 8 | PP2 (Interleaved1F1B) + FSDP4 + EP4 + MC2 | 65,536 | 8 | **8,192** | Graph `full` | 8 步 / Step 7 (`ranks=[0,4]`) |
| **`graph_fsdp8_ep8_ga4_7b`** | **`prof_recipes:graph_fsdp8_ep8_ga4_prof`** | **8** | **PP1 + FSDP8 + EP8 + MC2 + GA4** | **65,536** | **4** | **8,192** | **Graph `full`** | **8 步 / Step 7 (`ranks=[0]`)** |
| `graph_fsdp4_ep4_ga4_7b` | `prof_recipes:graph_fsdp4_ep4_ga4_prof` | 4 | PP1 + FSDP4 + EP4 + MC2 + GA4 | 32,768 | 4 | **8,192** | Graph `full` | 8 步 / Step 7 (`ranks=[0]`) |
| `graph_fsdp4_ep4_7b` | `prof_recipes:graph_fsdp4_ep4_prof` | 4 | PP1 + FSDP4 + EP4 + MC2（1-mb） | 8,192 | 1 | 2,048 | Graph `full` | 8 步 / Step 7 (`ranks=[0]`) |

**关键口径说明**：
- **GA4 配置机制**：TorchTitan 通过 `training.num_tokens_per_train_step` 自动推导梯度累加步数（8 卡下 `65,536 / (8 × 2,048) = 4`；4 卡下 `32,768 / (4 × 2,048) = 4`）。由于上游 `spmd_gradient_accumulation` 暂不直接接受自定义 `pass_pipeline="ascend"`，实验脚本 `prof_recipes.py` 中通过实验局部 hook 将相同的 Ascend passes、FSDP 分桶与 `split_with_sizes_copy_fallback` 注入 SPMD-GA 构图/编译路径（未修改主干仓库代码）。
- **Profiling 参数**：`npu_profiler(..., level="level1", aic_metrics_type="PipeUtilization", with_cpu=True, record_shapes=True, with_stack=False, profile_memory=True, analyse_flag=True)`，`profile_freq=7, warmup=2, active=1, repeat=1`（精确采集 Step 7）。
- **稳态吞吐口径**：50 步验收取 Step 6–50 均值；8 步 Profiling 跑取非采集步 Step 3, 4, 5, 6, 8（排除 Step 1 编译、Step 2 热身、Step 7 Profiling，以及采集 rank 在 Step 5/8 因 profiler 启停/落盘同步造成的单卡阻塞值）。

---

## 4. 实验一：50 步正式验收（Eager PP vs GraphPP）

### 4.1 吞吐与显存总览（Step 6–50 稳态均值）

| 指标 | Eager PP (`eager_pp_50step`) | GraphPP (`graph_pp_50step`) | GraphPP 相对 Eager PP |
| --- | ---: | ---: | ---: |
| 稳态单卡 TPS（Step 6–50 均值） | 5,585.3 tok/s | **6,233.0 tok/s** | **+647.7 tok/s (+11.6%)** |
| 稳态单卡 TFLOPS | 121.42 | **135.51** | **+14.09 (+11.6%)** |
| 稳态 MFU | 28.11% | **31.37%** | **+3.26 pct** |
| 8 卡全局最大预留显存（日志 `memory`） | 41.84 GiB | **36.42 GiB** | **-5.42 GiB (-13.0%)** |

### 4.2 50 步数值精度对齐

| 精度指标 | 实测结果 |
| --- | --- |
| Step 1 loss / grad_norm | Eager `8.03607 / 16.0000`；GraphPP `8.03577 / 16.0000` |
| Step 50 loss / grad_norm | Eager `7.73124 / 12.5625`；GraphPP `7.73258 / 12.5625`（差 `+0.00134`） |
| 50 步平均绝对 loss 差 | **`0.001384`** |
| 50 步绝对 loss 差中位数 | **`0.001060`** |
| 50 步最大绝对 loss 差 | `0.005310`（Step 36） |
| `grad_norm` 逐位完全一致 | **39 / 50 步**（最大差 `0.1250`） |

---

## 5. 实验二：五组 Step-7 Profiling 全维对照

### 5.1 吞吐与 Step-7 时间线拆解

| 指标 | 8卡 Eager PP (`r0` / `r4`) | **8卡 GraphPP (`r0` / `r4`)** | **8卡 FSDP8+EP8+GA4 (`r0`)** | 4卡 FSDP4+EP4+GA4 (`r0`) | 4卡 FSDP4+EP4 1-mb (`r0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 卡数 / 单卡层数 | 8卡 · 7层 / 6层 | **8卡 · 7层 / 6层** | **8卡 · 13层** | 4卡 · 13层 | 4卡 · 13层 |
| 全局 / 单卡 tok/步 | 65,536 / 8,192 | **65,536 / 8,192** | **65,536 / 8,192** | 32,768 / 8,192 | 8,192 / 2,048 |
| 稳态单卡 TPS（Step 3,4,5,6,8） | 5,452.0 | **6,403.7–6,411.6** | **7,236.4** | 6,458.8 | 3,359.2 |
| **稳态 MFU** | 27.44% | **32.23%** | **36.42%** | 32.50% | 16.91% |
| 全局吞吐（tok/s） | 43,616 | **51,230** | **57,891** | 25,835 | 13,437 |
| Step 7 步时（`step_trace`） | 1,939.3 / 1,944.0 ms | **1,314.8 / 1,316.8 ms** | **1,174.4 ms** | 1,333.9 ms | 625.7 ms |
| ├─ `Computing` | 1,076.7 / 821.8 ms | **1,128.8 / 882.4 ms** | **1,034.3 ms** | 1,175.0 ms | 569.1 ms |
| ├─ `Comm (Not Overlapped)` | 489.2 / 450.5 ms | **78.6 / 358.7 ms** | **42.1 ms** | 28.6 ms | 13.4 ms |
| ├─ `Comm (Overlapped)` | 306.2 / 259.5 ms | **141.8 / 586.3 ms** | **169.1 ms** | 123.9 ms | 89.8 ms |
| ├─ `Free` | 373.4 / 671.7 ms | **107.4 / 75.7 ms** | **98.0 ms** | 130.3 ms | 43.3 ms |
| └─ `Bubble`（P2P Recv 等待） | 695.1 / 592.3 ms | **89.9 / 680.5 ms** | **0 ms** | 0 ms | 0 ms |
| 墙钟拆分：`Fwd+Bwd+Comm` | 1,733.2 / 1,729.1 ms (90.2%) | **1,107.5 / 1,090.7 ms (85.3%)** | **959.1 ms (82.1%)** | 966.6 ms (72.8%) | 273.8 ms (44.1%) |
| 墙钟拆分：`DistMuon+AdamW` | 189.0 / 198.4 ms (9.8%) | **190.2 / 208.9 ms (14.7%)** | **209.0 ms (17.9%)** | 361.2 ms (27.2%) | 347.6 ms (55.9%) |

> **关键读数**：
> - **同 8 卡 `GraphPP` vs `Eager PP`**：优化器耗时持平（`190.2` vs `189.0 ms`），全部提速来自入图后 `Fwd+Bwd+Comm` 缩减 **`-625.7 ms`（`-36.1%`）**。
> - **同 8 卡 `GraphPP` vs `FSDP8+EP8+GA4`**：双方单卡均只更新 `1/8` 参数，优化器耗时几乎相等（`190.2/208.9` vs `209.0 ms`），PP2 前反向多付出的 **`+148.4 ms`**（`959.1 → 1,107.5 ms`，Bubble + P2P + 层不均）直接造成 `-4.19 pct MFU`（`-11.5%` 吞吐）。

### 5.2 显存构成深度拆解（`memory_record.csv` & `npu_module_mem.csv`）

| 显存指标 | 8卡 Eager PP (`r0` / `r4`) | **8卡 GraphPP (`r0` / `r4`)** | **8卡 FSDP8+EP8+GA4 (`r0`)** | 4卡 FSDP4+EP4+GA4 (`r0`) | 4卡 FSDP4+EP4 1-mb (`r0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 跨步常驻基线（Min Active） | 3.78 / 3.18 GiB | **11.97 / 8.92 GiB** | **22.40 GiB** | 26.89 GiB | 6.96 GiB |
| 步内总增量（Peak Active - Min） | 30.03 / 22.04 GiB | **19.03 / 13.59 GiB** | **29.99 GiB** | 31.32 GiB | 11.95 GiB |
| ├─ 步内长驻（存活 `>500 ms`，Unsharded 权重/未分片梯度） | — | **3.82 / 2.79 GiB** | **18.95 GiB** | 20.11 GiB | 0.00 GiB |
| └─ 真正动态激活（存活 `<=500 ms`，在途 microbatch 激活） | — | **15.21 / 10.79 GiB** | **11.04 GiB** | 11.21 GiB | 11.95 GiB |
| **峰值活跃显存（Peak Active）** | 33.81 / 25.22 GiB | **31.00 / 22.51 GiB** | **52.39 GiB** | 58.21 GiB | 18.91 GiB |
| **峰值预留显存（Peak Reserved）** | 41.19 / 30.31 GiB | **36.35 / 24.66 GiB** | **56.42 GiB** | 64.12 GiB | 26.89 GiB |
| 全部 Rank 日志最大预留显存 | 42.16 GiB | **36.42 GiB** | **56.48 GiB** | 64.46 GiB | 26.89 GiB |
| 分配器碎片（Reserved - Active） | 7.38 / 5.09 GiB | **5.35 / 2.15 GiB** | **4.03 GiB** | 5.90 GiB | 7.98 GiB |
| NPU 模块显存：`APP` | 42,182 / 31,036 MB | **37,220 / 25,250 MB** | **57,776 MB** | 65,654 MB | 27,534 MB |
| NPU 模块显存：`HCCL` | 2,534 / 2,534 MB | **3,355 / 3,355 MB** | **1,252 MB** | 1,252 MB | 1,252 MB |
| 显存分配事件数 / 累计分配量 | 29,357 / 438.6 GiB (`r0`) | **18,374 / 317.0 GiB (`r0`)** | **19,997 / 311.4 GiB** | 20,429 / 372.4 GiB | 11,660 / 221.5 GiB |

> **关键读数（基于 `operator_memory.csv` 张量存活时长精确拆解）**：
> - **同总 token 下，纯 PP2 省的不是动态激活**：`8卡 FSDP8+EP8+GA4` 每次串行跑 1 个微批（13 层），真正动态激活（`<=500 ms`）仅 **`11.04 GiB`**（与 1-mb 的 `11.95 GiB` 一致）；而 `GraphPP rank0` 因 `Interleaved1F1B` 存在多个在途微批（`PP:0F4/5/6 + PP:2F4/5 + PP:2B4`），动态激活反而是 **`15.21 GiB`（`+4.17 GiB`）**。
> - **PP2 省下的 `-25.56 GiB` 全部来自“全层数 × 多微批保活的参数与未分片梯度”**：在 `fsdp_param_unshard_mode='first_microbatch'`、`fsdp_grad_reduce_mode='last_microbatch'` 下，`FSDP8+EP8+GA4` 为避免 4 次重复 AllGather/ReduceScatter，在首微批（`PP:0FORWARD_BACKWARD_FIRST_WITH_UNSHARD0`）就拉齐全部 13 层 Unsharded 权重与未分片梯度累加缓冲并整步保活（`18.95 GiB` 存活 `710–870 ms`），加上跨步常驻 `22.40 GiB`，未计激活已占用 **`41.35 GiB`**（两微批谷底仅能回落到 `41.4 GiB`）；而 `PP=2` 将单卡层数切半（7/6 层），两项合计压降至 `15.79 GiB`（`11.97 + 3.82 GiB`），扣掉 `+4.17 GiB` 流水线在途激活后，净省 **`-21.39 GiB` 活跃显存（`-40.8%`）** 与 **`-20.07 GiB` 预留显存（`-35.6%`）**。

### 5.3 算子、Triton 融合与 HCCL 通信对比（Step 7）

| 指标 | 8卡 Eager PP (`r0` / `r4`) | **8卡 GraphPP (`r0` / `r4`)** | **8卡 FSDP8+EP8+GA4 (`r0`)** | 4卡 FSDP4+EP4+GA4 (`r0`) | 4卡 1-mb (`r0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| NPU Kernel 总数（FB / Opt） | 18,205 (14,777 / 3,428) (`r0`) | **15,766 (12,319 / 3,447) (`r0`)** | **17,938 (11,495 / 6,443)** | 18,281 (11,385 / 6,896) | 10,249 (3,272 / 6,977) |
| CPU Op / CANN API | 133,805 / 172,892 (`r0`) | **49,773 / 120,233 (`r0`)** | **58,408 / 129,419** | 58,755 / 131,926 | 39,693 / 74,914 |
| Cube 算子均 MAC 利用率 | 0.706 / 0.721 | **0.707 / 0.720** | **0.633** | 0.667 | 0.594 |
| `Triton_Fused`（类 / 次 / 耗时） | 2 / 312 / 15.8 ms (`r0`) | **239 / 4,979 / 179.8 ms (`r0`)**<br>216 / 4,469 / 170.7 ms (`r4`) | **344 / 4,613 / 142.8 ms** | 331 / 4,490 / 161.2 ms | 126 / 1,157 / 35.6 ms |
| `hcom_allGather`（次 / 耗时 / 流量） | `r0`: 56 / 20.2 ms / 2,764 MB<br>`r4`: 72 / 17.9 ms / 2,054 MB | `r0`: **8 / 9.8 ms / 2,764 MB**<br>`r4`: **7 / 6.4 ms / 1,838 MB** | **15 / 12.6 ms / 5,369 MB** | 15 / 13.8 ms / 4,601 MB | 29 / 46.4 ms / 9,175 MB |
| `hcom_reduceScatter`（次 / 耗时） | `r0`: 8 / 22.2 ms<br>`r4`: 16 / 16.5 ms | `r0`: **8 / 22.2 ms**<br>`r4`: **71 / 24.6 ms** | **47 / 55.0 ms** | 47 / 47.9 ms | 23 / 58.1 ms |
| `hcom_alltoallv`（次 / 耗时 / 流量） | `r0`: 8 / 6.6 ms / 696 MB<br>`r4`: 6 / 4.6 ms / 469 MB | `r0`: 56 / 15.0 ms / 696 MB<br>`r4`: 54 / 8.2 ms / 469 MB | **62 / 31.4 ms / 700 MB** | 62 / 16.8 ms / 1,163 MB | 26 / 13.7 ms / 1,163 MB |
| MC2 `A2A+GMM / GMM+A2A`（次 / 耗时） | `r0`: 96+96 / 27.3+36.0 ms | `r0`: 96+96 / 29.3+34.3 ms | **96+96 / 59.0+52.8 ms** | — | — |
| P2P `send` / `recv`（耗时） | `r0`: 21.7 / 695.1 ms<br>`r4`: 21.0 / 592.3 ms | `r0`: **29.2 / 89.9 ms**<br>`r4`: **188.5 / 680.5 ms** | **0 / 0 ms** | 0 / 0 ms | 0 / 0 ms |

---

## 6. 日志、Profiling 与缓存路径

### 6.1 远端服务器路径（`177.45.25.1`，容器 `cxy_pta`）

| 类型 | 容器内绝对路径 |
| --- | --- |
| 50 步验收配方脚本 | `/home/cxy/titan/outputs_ascend/k3_graphpp_final_50step/local_c4_recipes.py` |
| 50 步 Eager PP 日志 / TB | `/home/cxy/titan/outputs_ascend/k3_graphpp_final_50step/eager_pp_50step.log`<br>`/home/cxy/titan/outputs_ascend/k3_graphpp_final_50step/eager_pp_50step/tb` |
| 50 步 GraphPP 日志 / TB | `/home/cxy/titan/outputs_ascend/k3_graphpp_final_50step/graph_pp_50step.log`<br>`/home/cxy/titan/outputs_ascend/k3_graphpp_final_50step/graph_pp_50step/tb` |
| 5 组 Profiling 配方脚本 | `/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/prof_recipes.py` |
| Eager PP Profiling 日志 / Traces | `/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/eager_pp_7b.log`<br>`/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/eager_pp_7b/profiling/traces/` |
| GraphPP Profiling 日志 / Traces | `/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_pp_7b.log`<br>`/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_pp_7b/profiling/traces/` |
| **8卡 FSDP8+EP8+GA4 日志 / Traces** | `/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_fsdp8_ep8_ga4_7b.log`<br>`/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_fsdp8_ep8_ga4_7b/profiling/traces/` |
| 4卡 FSDP4+EP4+GA4 日志 / Traces | `/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_fsdp4_ep4_ga4_7b.log`<br>`/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_fsdp4_ep4_ga4_7b/profiling/traces/` |
| 4卡 FSDP4+EP4 1-mb 日志 / Traces | `/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_fsdp4_ep4_7b.log`<br>`/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_fsdp4_ep4_7b/profiling/traces/` |
| 共享 Triton 编译缓存 | `/tmp/torchinductor_k3_graphpp/triton/shared` |
| Inductor 缓存（各配置独立） | `/tmp/torchinductor_k3_graphpp/inductor_final_50step`（GraphPP）<br>`/tmp/torchinductor_k3_graphpp/inductor_eager_prof`（Eager PP）<br>`/tmp/torchinductor_k3_graphpp/inductor_fsdp8_ep8_ga4`（8卡 FSDP8+EP8+GA4）<br>`/tmp/torchinductor_k3_graphpp/inductor_fsdp4_ep4_ga4`（4卡 GA4）<br>`/tmp/torchinductor_k3_graphpp/inductor_fsdp4_ep4`（4卡 1-mb） |

### 6.2 本地已拉回 Profiling 目录（Windows，可直接导入 MindStudio Insight）

```text
D:\googleDownload\profiling\traces                                                                 # 8卡 Eager PP (rank0/rank4)
D:\googleDownload\pp_graph_profill\traces\rank0_2622499_20261218125907325_ascend_pt                # 8卡 GraphPP rank0
D:\googleDownload\pp_graph_profill\traces\rank4_2622503_20261218125907298_ascend_pt                # 8卡 GraphPP rank4
D:\googleDownload\graph_fsdp8_ep8_ga4_profill\traces\rank0_2371262_20261221181341701_ascend_pt     # 8卡 Graph FSDP8+EP8+GA4 rank0
D:\googleDownload\graph_fsdp4_ep4_ga4_profill\traces\rank0_3803784_20261221164633264_ascend_pt     # 4卡 Graph FSDP4+EP4+GA4 rank0
D:\googleDownload\graph_fsdp4_ep4_profill\traces\rank0_3781808_20261218185238737_ascend_pt         # 4卡 Graph FSDP4+EP4 1-mb rank0
```

---

## 7. 完整执行与复现命令

### 7.1 进入环境与公共环境变量

> 注意：必须先 `cd /home/cxy/titan/torchtitan`（用于解析相对路径 `./tests/assets/tokenizer`），且训练入口必须使用 **`-m torchtitan_ascend.train`**（以调用 `torchtitan_ascend.setup()` 注册全部 NPU / Inductor 运行时补丁）。

```bash
ssh root@177.45.25.1
docker exec -it cxy_pta bash

cd /home/cxy/titan/torchtitan
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export PATH=/home/qsc/miniconda3/envs/pt215/bin:$PATH
export TORCHTITAN_ASCEND_REPO=/home/cxy/titan/torchtitan-ascend-graphpp
export TRITON_CACHE_DIR=/tmp/torchinductor_k3_graphpp/triton/shared
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

### 7.2 实验一：50 步正式验收（Eager PP vs GraphPP）

```bash
EXP50=/home/cxy/titan/outputs_ascend/k3_graphpp_final_50step
export PYTHONPATH="${EXP50}:${TORCHTITAN_ASCEND_REPO}:/home/cxy/titan/torchtitan"

# 1) 8卡 Eager PP（50 步）
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_k3_graphpp/inductor_eager_prof \
torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=localhost:29601 \
  -m torchtitan_ascend.train \
  --module local_c4_recipes --config eager_pp_7b_c4_50step \
  --output-dir "${EXP50}/eager_pp_50step" \
  2>&1 | tee "${EXP50}/eager_pp_50step.log"

# 2) 8卡 GraphPP（50 步）
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_k3_graphpp/inductor_final_50step \
torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=localhost:29602 \
  -m torchtitan_ascend.train \
  --module local_c4_recipes --config graph_pp_7b_c4_50step \
  --output-dir "${EXP50}/graph_pp_50step" \
  2>&1 | tee "${EXP50}/graph_pp_50step.log"
```

### 7.3 实验二：五组 Step-7 Profiling 对照

```bash
PROF=/home/cxy/titan/outputs_ascend/k3_graphpp_profiling
export PYTHONPATH="${PROF}:${TORCHTITAN_ASCEND_REPO}:/home/cxy/titan/torchtitan"

# 1) 8卡 Eager PP Profiling
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_k3_graphpp/inductor_eager_prof \
torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=localhost:29611 \
  -m torchtitan_ascend.train \
  --module prof_recipes --config eager_pp_prof \
  --output-dir "${PROF}/eager_pp_7b" \
  2>&1 | tee "${PROF}/eager_pp_7b.log"

# 2) 8卡 GraphPP Profiling
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_k3_graphpp/inductor_final_50step \
torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=localhost:29612 \
  -m torchtitan_ascend.train \
  --module prof_recipes --config graph_pp_prof \
  --output-dir "${PROF}/graph_pp_7b" \
  2>&1 | tee "${PROF}/graph_pp_7b.log"

# 3) 8卡 Graph FSDP8+EP8+MC2 + GA4 Profiling（严格同 8 卡、65,536 全局 tok/步对照）
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_k3_graphpp/inductor_fsdp8_ep8_ga4 \
torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=localhost:29618 \
  -m torchtitan_ascend.train \
  --module prof_recipes --config graph_fsdp8_ep8_ga4_prof \
  --output-dir "${PROF}/graph_fsdp8_ep8_ga4_7b" \
  2>&1 | tee "${PROF}/graph_fsdp8_ep8_ga4_7b.log"

# 4) 4卡 Graph FSDP4+EP4+MC2 + GA4 Profiling（弱扩展对照 8,192 tok/卡/步）
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_k3_graphpp/inductor_fsdp4_ep4_ga4 \
torchrun --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint=localhost:29614 \
  -m torchtitan_ascend.train \
  --module prof_recipes --config graph_fsdp4_ep4_ga4_prof \
  --output-dir "${PROF}/graph_fsdp4_ep4_ga4_7b" \
  2>&1 | tee "${PROF}/graph_fsdp4_ep4_ga4_7b.log"

# 5) 4卡 Graph FSDP4+EP4+MC2 (1-mb) Profiling
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_k3_graphpp/inductor_fsdp4_ep4 \
torchrun --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint=localhost:29613 \
  -m torchtitan_ascend.train \
  --module prof_recipes --config graph_fsdp4_ep4_prof \
  --output-dir "${PROF}/graph_fsdp4_ep4_7b" \
  2>&1 | tee "${PROF}/graph_fsdp4_ep4_7b.log"
```

### 7.4 日志快速查看与 Profiling 流式拉回（Windows）

```bash
# 容器内快速查看各组步进指标
for f in eager_pp_7b graph_pp_7b graph_fsdp8_ep8_ga4_7b graph_fsdp4_ep4_ga4_7b graph_fsdp4_ep4_7b; do
  echo "=== $f ==="
  grep -a "step:" "/home/cxy/titan/outputs_ascend/k3_graphpp_profiling/${f}.log" | tail -n 16
done
```

```cmd
:: Windows CMD（跳过大型原始 PROF_* 目录，仅流式拉取已解析的 ASCEND_PROFILER_OUTPUT）
mkdir D:\googleDownload\graph_fsdp8_ep8_ga4_profill
ssh root@177.45.25.1 "tar -C /home/cxy/titan/outputs_ascend/k3_graphpp_profiling/graph_fsdp8_ep8_ga4_7b/profiling --exclude='PROF_*' -czf - traces" | tar -xzf - -C D:\googleDownload\graph_fsdp8_ep8_ga4_profill
```
