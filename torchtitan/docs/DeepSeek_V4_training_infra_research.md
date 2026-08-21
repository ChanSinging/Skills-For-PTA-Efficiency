# DeepSeek V4 训练 Infra 深度研究：并行、算子、框架及向 TorchTitan/Ascend 的迁移

> 研究日期：2026-08-21  
> 主资料：[DeepSeek-V4 Technical Report](https://arxiv.org/html/2606.19348v1)、[DeepSeek-V3 Technical Report](https://arxiv.org/html/2412.19437v1)、DeepSeek 官方模型/基础设施仓库、TorchTitan 当前 `deepseek_v3` 实现，以及 Ascend SuperPOD 上的独立复现实证 [SLAI T-Rex](https://arxiv.org/html/2607.20145v2)。

## 1. 结论先行

1. **DeepSeek V4 不是 V3 的简单扩容版**。V4 保留 DeepSeekMoE 和一层 MTP，但以 CSA/HCA 混合压缩注意力替换 MLA，以 mHC 替换普通 residual，并将大多数参数的优化器从 AdamW 换成 Muon。对 TorchTitan 来说，V3 可复用的是 MoE/MTP、训练入口、分片与 checkpoint 脚手架；attention、residual、CP、optimizer 都需要实质性重写。
2. **V4 的 PP 第一难点不是切 43/61 层，而是 mHC 的 stage state**。mHC 将 residual stream 从 `[B,S,H]` 扩展为 `[B,S,4,H]`。这个 4 路状态必须完整跨 PP 边界传播，理论 payload 是普通 residual 的 4 倍；它也显著增加 in-flight activation 与重计算压力。
3. **DeepSeek 官方的训练路线仍建立在 V3 的 DualPipe 基础上**。V3 明确使用 `PP16 + EP64 + ZeRO-1 DP + TP1`；V4 报告没有再次披露生产并行度，但明确说继承 V3 scalable framework，并调整 DualPipe 的 overlapped 1F1B 以容纳 mHC。不能把 V3 的并行 degree 当成 V4 已确认配置。
4. **Ascend 上已有一条更接近可复现的工程路线**。独立的 SLAI T-Rex 在 CloudMatrix384/Ascend 910C 上对 V4-Pro 做全参数后训练，公开采用 `PP=8 + VPP`、attention `TP=2`、MoE `ETP=1`、异步 AllToAllV、双缓冲 optimizer swap 和 AscendC 融合，报告 MFU 从 11.67% 提升到 34.22%。这不是 DeepSeek 原厂 pretraining recipe，但对 TorchTitan-NPU 比 CUDA MegaMoE 更直接。
5. **当前没有开源完整 DeepSeek V4 预训练框架**。官方 Hugging Face 仓库给出权重、config 和推理参考；Transformers 已有 V4 架构；DeepGEMM 开源 CUDA MegaMoE；DualPipe、DeepEP、3FS 等分别开源。但 HAI-LLM trainer、V4 tensor-level checkpoint、Muon hybrid ZeRO、生产 sparse-attention training kernel 和 Ascend MegaMoE 并未作为一套可运行工程公开。
6. **TorchTitan 当前没有原生 `deepseek_v4` 目录**。最佳基线是 `torchtitan/models/deepseek_v3`，不是 Kimi K2.7。TorchTitan 已有 MTP、MoE/EP、FSDP、TP/SP、Interleaved1F1B、`ScheduleDualPipeV` 与 generic PP；要新增 mHC state protocol、CSA/HCA、Hash routing、V4 router/stability 逻辑、两阶段 CP 与 Muon 参数分组。
7. **建议先做 V4-Flash tiny/debug 的 BF16 PP 正确性版**：`CP=EP=TP=1`、标准 AdamW、无 MTP、无稀疏 top-k kernel、短序列。先验证 `[B,S,4,H]` 的 forward/backward/P2P/AC，再逐层加入 EP、CSA、TP、CP、Muon 与低精度；一开始追求 V4-Pro、1M context 或 MegaMoE，调试面会失控。

## 2. 资料边界与可信度

### 2.1 一手资料

- V4 论文：https://arxiv.org/html/2606.19348v1
- V4 PDF：https://arxiv.org/pdf/2606.19348
- V4 模型集合：https://huggingface.co/collections/deepseek-ai/deepseek-v4
- V4-Pro：https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
- V4-Flash：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash
- 官方 Flash 推理参考：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py
- V3 论文：https://arxiv.org/html/2412.19437v1
- DeepSeek 基础设施索引：https://github.com/deepseek-ai/open-infra-index

### 2.2 独立但高度相关的 Ascend 资料

- SLAI T-Rex 论文：https://arxiv.org/html/2607.20145v2
- 配套代码：https://github.com/SLAI-AITP/SLAI-T-Rex

SLAI T-Rex 是 Ascend 上的 V4 **全参数后训练**，并非 DeepSeek 官方预训练实现。它的 PP/TP/ETP 选择、MFU 和 kernel profile 可作为硬件迁移实证，不能反推 DeepSeek 原厂使用了同样配置。

### 2.3 论文未披露的内容

V4 报告未明确给出预训练集群规模、PP/EP/DP/CP 的实际 degree、microbatch 数、拓扑映射、峰值显存、训练 MFU、每阶段 layer split、HAI-LLM 源码和完整配置。本文将结论分为：

- **论文明确披露**：架构、训练框架机制、通信算法、精度与稳定性设计；
- **公开代码可验证**：HF tensor schema/参考实现、TorchTitan V3 支持边界、DeepGEMM/DualPipe/DeepEP；
- **独立 Ascend 实证**：SLAI T-Rex 的 VPP/ETP、通信与 AscendC 优化；
- **工程推导**：针对 TorchTitan/torch_npu 的实现建议，不等同于任何内部生产代码。

## 3. V3、V4-Flash 与 V4-Pro：模型层面对比

| 维度 | DeepSeek-V3/V3.2 | V4-Flash | V4-Pro | 对训练 infra 的影响 |
|---|---:|---:|---:|---|
| 总参数 / 激活参数 | 671B / 37B | 284B / 13B | 1.6T / 49B | Flash 更适合先做功能验证；Pro 的模型状态/optimizer 压力最大 |
| Transformer 层数 | 61 | 43 | 61 | Pro 可沿用 V3 的层级框架，但层内成本完全不同 |
| Hidden size | 7168 | 4096 | 7168 | Pro 与 V3 PP tensor 宽度表面相同，但 mHC 令边界宽度变为 4H |
| Attention | MLA | 前 2 层纯 SWA；之后 CSA/HCA 交错 | 前 2 层 HCA；之后 CSA/HCA 交错 | 新增压缩、indexer、per-query top-k、SWA 与 grouped output projection |
| Context | 128K（V3）/更长的 V3.2 | 1M | 1M | 需要压缩注意力专用 CP，而非直接套 ring attention |
| Residual | 普通 residual | mHC，扩展因子 4 | mHC，扩展因子 4 | PP payload、activation lifetime 与 AC 都显著变化 |
| MoE block | 前 3 层 dense，之后 MoE | 所有层 MoE；前 3 个 MoE 用 Hash routing | 同 Flash | stage 0 需保留 token-id 路由；不能照搬 V3 的 dense prefix |
| Routed experts | 256 | 256 | 384 | Pro 的 expert 参数量更大 |
| Top-k | 8 | 6 | 6 | 每 token dispatch fanout 下降，但所有层都进入 MoE |
| Shared experts | 1 | 1 | 1 | shared path 可用于遮蔽 EP 同步空档 |
| Expert intermediate | 2048 | 2048 | 3072 | grouped GEMM shape 不同 |
| MTP | depth 1 | depth 1 | depth 1 | TorchTitan V3 MTP skeleton 可复用 |
| Router affinity | sigmoid | `sqrt(softplus)` | `sqrt(softplus)` | router 数学、checkpoint parity 与 load balance 需更新 |
| Optimizer | AdamW | Muon 为主 + 部分 AdamW | 同 Flash | 不能只换 optimizer class；需要 matrix-preserving hybrid ZeRO |
| 预训练 tokens | 14.8T | 32T | 33T | curriculum 和调度跨度大幅增加 |

### 3.1 V4-Flash 的核心配置

- 43 层、hidden 4096；前两层纯 128-token sliding-window attention。
- 之后 CSA/HCA 交错。
- CSA：压缩率 `m=4`，64 个 indexer heads，indexer head dim 128，top-k 512。
- HCA：压缩率 `m'=128`。
- CSA/HCA：64 query heads，head dim 512，query compression dim 1024，8 个 output groups，每组中间 dim 1024。
- 每层均为 MoE；前 3 个 MoE layer 使用 Hash routing。
- 256 routed experts + 1 shared expert，top-6，expert intermediate 2048。
- mHC expansion 4，Sinkhorn-Knopp 20 次，MTP depth 1。

### 3.2 V4-Pro 的核心配置

- 61 层、hidden 7168；前两层 HCA，之后 CSA/HCA 交错。
- CSA：`m=4`，64 个 indexer heads、dim 128、top-k 1024。
- HCA：`m'=128`。
- CSA/HCA：128 query heads，head dim 512，query compression dim 1536，16 个 output groups，每组中间 dim 1024。
- 384 routed experts + 1 shared expert，top-6，expert intermediate 3072。
- mHC expansion 4，Sinkhorn-Knopp 20 次，MTP depth 1。

## 4. CSA/HCA：V4 最重的模型与算子改造

### 4.1 CSA：Compressed Sparse Attention

CSA 先沿 sequence 轴把 KV 以 `m=4` 压缩。其压缩窗口有重叠：每个压缩块由当前与前一个原始 block 的两组候选 KV/权重共同形成，因此实现时不能简单用无重叠 reshape+reduce 替代。

Lightning Indexer 为每个 query 产生低维 query，与 compressed index keys 做 weighted ReLU MQA 打分：

\[
I_{t,s}=\sum_h w^I_{t,h}\,\mathrm{ReLU}(q^I_{t,h}\cdot K^{IComp}_s)
\]

随后为每个 query 选择可见 compressed KV 的 top-k，交给 shared-KV MQA。输出不是把所有大 head 直接拼接后做一次巨型投影，而是先分组投影到较窄的中间表示，再做最终 projection。

训练实现的关键约束：

- top-k 是 **per-query**，必须保留 `[B,S,k]` 的选择语义；不能把所有 query 的 selected KV 平铺后对每个 query 全部可见。
- top-k 之前必须施加 query-dependent causal visible range，只允许先前的 compressed blocks。
- 当前 block 内的局部因果信息由额外 128-token uncompressed SWA branch 补足。
- Q 与 compressed KV 在每 head 上做 RMSNorm。
- Q/KV 的最后 64 维使用 RoPE；attention output 的最后 64 维再做位置 `-i` 的逆向旋转，以恢复相对位置语义。
- 每 head 有可学习 attention sink logit。
- 论文的低精度路径为 RoPE dims BF16、其余 KV FP8；post-training 的 indexer QK path 使用 MXFP4，index score 降为 BF16。

Hugging Face Transformers 曾出现 CSA eager path 对 `S>1` 的 per-query top-k mask 问题，后由 PR #45892 修复。这说明推理代码很适合做 tensor schema 参考，但训练前仍必须以手写 reference 做多 token causal/top-k parity test：

- 问题：https://github.com/huggingface/transformers/issues/45758
- 修复：https://github.com/huggingface/transformers/pull/45892

### 4.2 HCA：Heavily Compressed Attention

HCA 使用不重叠的 `m'=128` 重压缩，但不做 sparse top-k；所有可见 compressed entries 进入 shared-KV MQA。它仍保留与 CSA 相同的 grouped output projection、partial RoPE、head RMSNorm、attention sink 和 SWA branch。

工程意义：

- HCA 计算更规则，适合作为第一版压缩 attention 的实现起点。
- CSA 增加 indexer、top-k 和 irregular sparse attention，forward/backward 都更难高效。
- PP layer split 不能只按层数均分；CSA 与 HCA 的实际成本随 sequence length、top-k、kernel 质量变化，应以 profile 加权分割。

## 5. mHC：为什么它是 V4 PP 的核心

mHC 将普通 residual stream 从 `d` 扩展为 `n_hc × d`，V4 取 `n_hc=4`。设第 `l` 层之前的 residual state 为 `X_l ∈ R^{4×d}`：

\[
X_{l+1}=B_lX_l+C_l\mathcal{F}_l(A_lX_l)
\]

- `A_l ∈ R^{1×4}`：把 4 路 state 映射成层输入；
- `B_l ∈ R^{4×4}`：对 residual state 做动态 mixing；
- `C_l ∈ R^{4×1}`：把层输出写回 4 路 state；
- `B_l` 经 Sinkhorn-Knopp 约束为 doubly stochastic matrix，位于 Birkhoff polytope；
- `A_l/C_l` 通过 sigmoid 约束为非负且有界；
- `A/B/C` 均包含 input-dependent 动态分量与静态分量。

### 5.1 PP 边界协议

传统 decoder stage：

```text
stage_i -> hidden[B,S,H] -> stage_i+1
```

V4 stage：

```text
stage_i -> mhc_state[B,S,4,H] -> stage_i+1
```

第一版 TorchTitan 实现不需要额外 residual bank；mHC 自身的 4 路 state 就是完整 stage state。前 3 层 Hash routing 需要 token ids，但只要将这 3 层都放在第一个物理/虚拟 stage 内，`input_ids` 无需继续跨 stage 传输。

### 5.2 内存、通信与重计算

V4 报告明确指出 mHC 同时增加 activation memory 和 PP communication。其生产优化包括：

- fused mHC forward/backward kernel；
- 重计算多数 layer 间 hidden states 和全部 normalized layer inputs；
- 避免重计算高成本 attention/MoE；
- 调整 DualPipe overlapped 1F1B，使部分 mHC 操作与其他工作并行。

组合后，论文报告 mHC 的 wall-time overhead 被限制在 overlapped 1F1B stage 的 6.7%。这是端到端联合优化后的数值，不能视为 eager PyTorch mHC 的天然开销。

### 5.3 与 Kimi K3 AttnRes 的 PP 差异

| 项目 | DeepSeek V4 mHC | Kimi K3 AttnRes |
|---|---|---|
| residual state | 每层固定 4 路、`[B,S,4,H]` | 随 block 增长的 residual anchor bank |
| 边界 shape | 静态、简单，但是普通 hidden 的 4 倍 | bank 大小随深度变化；可做增量 anchor cache |
| stage 切点 | 不受 block 边界硬约束 | 应贴近 AttnRes block 边界 |
| 通信优化 | 融合/重计算/调度重叠 | microbatch-keyed 增量 bank 缓存 |
| 调试风险 | buffer 大、P2P/AC 生命周期复杂 | global layer index、bank 一致性复杂 |

所以 V4 PP 的状态协议比 K3 更规整，却未必更省通信。

## 6. DeepSeek V4 的训练并行与框架

### 6.1 V3 基线：明确披露的生产并行栈

DeepSeek-V3 在 2048 张 H800 上使用：

- 16-way Pipeline Parallelism；
- 64-way Expert Parallelism，跨 8 个节点；
- ZeRO-1 Data Parallelism；
- 不使用 Tensor Parallelism；
- DualPipe 双向 pipeline；
- 定制跨节点 dispatch/combine kernel，重叠 attention、EP dispatch、MLP、EP combine、PP P2P；
- forward/backward combine 使用 BF16，dispatch/up-projection 路径使用 FP8。

DualPipe 把 backward 进一步拆为 input-gradient 与 weight-gradient，并让两端同时注入 microbatches。它的代价是每设备两份 model chunks；在大 EP 下单 rank 参数较少，这个代价对 V3 可接受。

### 6.2 V4 PP：官方披露到什么程度

V4 报告只确认：

- training framework 建立在 V3 scalable infrastructure 上；
- 调整 DualPipe 的 1F1B overlap 以容纳更大的 mHC P2P 与 mHC compute；
- 用 selective tensor-level recomputation 控制 mHC memory；
- 并未给出实际 PP degree、microbatch 数、virtual-stage 数或 layer split。

因此最稳妥的理解是：**V4 延续 DualPipe 思想，但不能把 V3 的 PP16 直接写成 V4 生产配置。**

### 6.3 EP：MegaMoE 单 mega-kernel 与 wave pipeline

V4 每个 MoE layer 被分为 `Dispatch -> Linear-1 -> Linear-2 -> Combine`。MegaMoE 将 experts 进一步切成 waves：

- 当前 wave 做 expert compute；
- 下一个 wave 传 token；
- 已完成 wave 发送 combine 结果；
- 三者在 steady state 并发。

dispatch 采用 pull-based remote read，避免细粒度 push notification latency。论文在 NVIDIA GPU 与 Huawei Ascend NPU 上验证了该思路：一般工作负载提升 1.50–1.73 倍，RL rollout/低延迟 serving 最高 1.96 倍。公开的是 DeepGEMM 中的 **CUDA MegaMoE**，Ascend 版本未随 DeepSeek 官方仓库公开。

对 V4-Pro，每个 token-expert 约 `6hd` FLOPs，而通信为 `3h` bytes（FP8 dispatch + BF16 combine）。论文给出的完全遮蔽条件为：

\[
C/B \le 2d = 6144\;\text{FLOPs/Byte}
\]

代码：https://github.com/deepseek-ai/DeepGEMM/pull/304

### 6.4 Compressed attention 的两阶段 Context Parallelism

普通 CP 把每 rank 的序列切成连续 `s` tokens，但 V4 压缩窗口可能跨 rank 边界，且每个 packed sample 的压缩长度不同。V4 的方案：

1. rank `i` 把最后 `m` 个未压缩 KV 发给 rank `i+1`；后者与本地 tokens 一起压缩，固定产生 `s/m + 1` 个含 padding 的 entries；
2. CP group 对本地 compressed KV 做 all-gather；
3. fused select-and-pad 重排为固定长度 `cp_size × s/m`；
4. HCA/indexer 的 visible range 由规则预计算；CSA sparse core 由 top-k indices 显式指定。

映射到 HCCL：第一阶段是 neighbor `send/recv`，第二阶段是 `all_gather`。这比直接把 full KV 做 ring all-gather 更适合压缩 attention。

### 6.5 Muon + hybrid ZeRO

Muon 需要每个逻辑参数矩阵的完整 gradient matrix 做 Newton-Schulz，不能像 AdamW 一样随意把一个矩阵切碎后各 rank 独立更新。V4 的 hybrid ZeRO：

- dense params：限制 ZeRO degree；用 knapsack 把完整矩阵分配给 ranks；bucket pad 到同一大小，论文称通常小于 10% overhead；多余 DP groups 冗余计算 Muon update；
- MoE params：每 expert 独立优化；先 flatten 所有 down matrices，再 up matrices，再 gate matrices；padding 确保逻辑矩阵不被切断；不限制 ZeRO degree；
- 相同 shape 的连续参数合并，batch 执行 Newton-Schulz；
- MoE gradients 用 stochastic rounding 量化为 BF16 做 DP 同步；
- 为避免低精度累加误差，以 `all_to_all + local FP32 sum` 替代 ring/tree reduce-scatter。

Muon 参数：momentum 0.95、weight decay 0.1、update RMS rescale 0.18；Hybrid Newton-Schulz 共 10 次，前 8 次系数 `(3.4445,-4.7750,2.0315)`，后 2 次 `(2,-1.5,0.5)`。

AdamW 仍用于 embedding、prediction head、RMSNorm，以及 mHC 的静态 bias/gating factor。

### 6.6 TorchFX tensor-level activation checkpoint

V4 不是只在 module/block 级做 checkpoint。开发者标注单个 tensors，框架通过 TorchFX trace 完整 graph：

- 对标注 tensor 反向遍历，找出最小 recomputation subgraph；
- 在相应 gradient 计算前插入 recompute graph；
- 直接释放原 tensor storage，并让重算 tensor 复用 storage pointer，无 GPU copy；
- 跟踪 view/reshape 的底层 storage alias，避免重复重算。

TorchTitan 第一版可继续用 Selective AC；要达到论文 memory/perf，需要新增 graph/tensor 粒度策略或对 mHC/attention 定制 selective save hooks。

## 7. 算子、kernel 与稳定性清单

| 模块 | 训练关键算子 | 数值/融合重点 | TorchTitan/Ascend 建议 |
|---|---|---|---|
| mHC | flattened RMSNorm；A/B/C 动态投影；20 次 Sinkhorn；pre/post mixing | 小矩阵、频繁 elementwise、PP 4H state | 先 PyTorch reference；再融合 RMSNorm+projection+mixing |
| CSA compressor | 双分支重叠压缩、weighted softmax reduction | packed samples、边界可见性、padding | 先定长 reference，再 varlen/fused |
| Lightning Indexer | low-rank Q；weighted ReLU MQA；per-query top-k | causal mask；top-k tie/determinism | 单独做 dense-score oracle 与 top-k parity |
| CSA sparse core | shared-KV MQA + selected KV + SWA | per-query index；partial/inverse RoPE；attention sink | NPU 最优先的高成本 backward kernel |
| HCA | m'=128 压缩 + dense compressed attention + SWA | 大压缩窗口、CP boundary | 比 CSA 更适合第一阶段打通 |
| grouped output projection | heads 分组降维后 final projection | TP sharding 不能照 MLA `wo` | 单独建 sharding plan |
| MoE router | Hash route / sqrt-softplus affinity / top-6 | route cache、balance bias、sequence loss | 前 3 层 Hash 与普通 router 分开实现 |
| Expert FFN | grouped GEMM + clamped SwiGLU | linear `[-10,10]`，gate upper 10 | 先组合 op，再 CANN fuse |
| EP | permute/A2A/grouped GEMM/A2A/unpermute | async splits、deterministic token order | HCCL AllToAllV baseline；再流水化 |
| Muon | batched Newton-Schulz | 逻辑矩阵不可切；FP32 local sum | 后置于 PP/EP 正确性 |
| Deterministic bwd | sparse-attn KV grad、MoE writes、mHC split-k | 固定累加顺序，避免 atomicAdd | debug mode 先 deterministic，性能版可配置 |

### 7.1 Anticipatory Routing

当 loss spike 触发时，step `t` 的 backbone 使用当前参数 `θ_t`，但 routing indices 使用历史参数 `θ_(t-Δt)`。系统提前抓取未来数据并计算/cache route indices，从而避免每步重复加载两套权重。常开时额外 wall time 被控制在约 20%；实际以自动 spike detector 触发短 rollback 和临时 anticipatory mode，因此总开销接近可忽略。

TorchTitan 迁移时的关键不是先复现整套 rollback，而是：

- 将 route indices 作为显式、可缓存的 step state；
- activation recompute 必须复用同一组 indices，不能在参数变化后重新路由；
- route cache 需进入 checkpoint/rollback 一致性测试。

### 7.2 Determinism 与 batch invariance

- sparse attention backward：为每个 SM/core 分配独立 accumulator，再做全局固定顺序求和；
- MoE backward：rank 内 token order 预处理 + rank 间 buffer isolation；
- mHC 小 output split-k：各 split 独立写出，再 deterministic reduce；
- attention decode：两个 kernel 的 accumulation order 对齐；
- GEMM：DeepSeek 以 DeepGEMM 替换 cuBLAS，以保证 batch invariance。

这些设计很适合 NPU bring-up：先用确定性路径把通信/重计算 bug 与数值噪声分离，再切性能路径。

### 7.3 TileLang

V4 用 TileLang 将数百个细粒度 ATen ops 融合。其 Host Codegen 把 Python runtime contract checks 与 argument marshaling 移到生成的 host launcher/TVM-FFI，论文报告 CPU validation overhead 从几十/几百微秒降到 1 微秒以内；并用 SMT/Z3 类形式分析处理 layout、index、barrier 与 vectorization 约束。

TileLang/CUDA kernel 不能直接成为 Ascend kernel，但值得迁移的是：

- 数学 contract 与硬件 schedule 分层；
- host-side shape/layout contract codegen；
- correctness-gated profile loop；
- 先 fuse 高频 memory-bound op chains，而非只盯 GEMM FLOPs。

## 8. 预训练 recipe 与后训练 infra

### 8.1 预训练

| 项目 | V4-Flash | V4-Pro |
|---|---:|---:|
| tokens | 32T | 33T |
| 最大 global batch | 75.5M tokens | 94.4M tokens |
| peak LR | 2.7e-4 | 2.0e-4 |
| end LR | 2.7e-5 | 2.0e-5 |
| warmup | 2000 steps | 同类调度 |
| sequence curriculum | 4K → 16K → 64K → 1M | 同 |
| sparse attention | 前 1T tokens dense；64K 时引入，先 warmup indexer | dense 阶段更长；之后同样两阶段引入 |
| router bias update | 0.001 | 0.001 |
| sequence balance loss | 1e-4 | 1e-4 |
| MTP loss | 0.3；LR decay 时 0.1 | 同 |

预训练还使用 sample-level attention masking；mid-training 加入 agentic data。

### 8.2 后训练基础设施

- 两阶段：各领域 specialist 做 SFT + GRPO；随后通过 full-vocabulary reverse-KL 的 On-Policy Distillation 合并到统一模型。
- MXFP4 QAT：MoE expert weights 与 CSA indexer QK path；index scores FP32→BF16。论文报告 top-k selector 2 倍加速、KV recall 99.7%。
- Teacher scheduling：教师权重放集中式分布存储，按需 ZeRO-like sharding 加载；只缓存教师最后一层 hidden state，训练时再通过对应 lm_head 重构 full logits；按 teacher id 排序 samples，使每 minibatch 至多一个 teacher head 在 device。
- Rollout：每 token Write-Ahead Log；抢占时保存未完成请求 KV cache；硬件故障时用 WAL tokens 重新 prefill。直接从头重采样会引入 length bias。
- 1M 数据：metadata 与重 per-token fields 分离；metadata 做全局 shuffle/packing，heavy fields 用共享内存 loader，minibatch 消费后立即释放。
- DSec sandbox：Rust Apiserver/Edge/Watcher + 3FS；统一 SDK 覆盖 function call、container、Firecracker microVM、QEMU fullVM；支持分层 image、trajectory logging、抢占恢复与可重放。

这部分对“先跑通 TorchTitan V4 PP 预训练”不是阻塞项，但其 state lifecycle、WAL、teacher-head scheduling 和 deterministic replay 很适合后续 RL 平台。

## 9. 开源状态：可用代码与缺口

| 项目 | 已公开内容 | 训练可用性/限制 |
|---|---|---|
| V4 HF repos | 权重、config、推理参考、encoding；MIT | 可做 tensor schema/checkpoint oracle；不是完整 pretraining trainer |
| HF Transformers V4 | 通用 architecture/modeling | 可作 reference；训练前仍需 CSA causal/top-k、mHC、Hash route parity tests |
| DeepGEMM/MegaMoE | CUDA fused EP+expert mega-kernel；MIT | NVIDIA 路线；Ascend 不能直接复用 |
| DeepEP | CUDA expert-parallel communication library；MIT | 可借接口/overlap 思路；HCCL 需重写 backend |
| DualPipe | V3/R1 的双向 PP reference；MIT | 算法/调度参考；不是 V4 完整 trainer |
| 3FS | 分布式文件系统 | 可借 checkpoint/teacher/KV storage 思路 |
| smallpond | 数据处理框架 | 数据侧参考，不解决 model parallel |
| TileLang | kernel DSL | CUDA-oriented V4 kernel开发路径；Ascend 用 AscendC/CANN 等价实现 |
| TorchTitan DeepSeek-V3 | MLA、MoE、MTP、TP/EP/FSDP/PP、adapter | V4 最佳宿主；核心 attention/residual/optimizer 需新写 |
| SLAI T-Rex | MindSpeed-LLM CPT/SFT launcher、checkpoint 转换、数据与文档；MIT | Ascend V4 后训练脚手架；生产集群配置/全部 optimized kernels 未公开 |

### 9.1 关键代码链接

- TorchTitan V3 目录：https://github.com/pytorch/torchtitan/tree/main/torchtitan/models/deepseek_v3
- V3 model：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/deepseek_v3/model.py
- V3 MTP：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/deepseek_v3/mtp.py
- V3 parallelize：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/deepseek_v3/parallelize.py
- V3 sharding：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/deepseek_v3/sharding.py
- V3 state-dict adapter：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/deepseek_v3/state_dict_adapter.py
- TorchTitan generic PP：https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/pipeline_parallel.py
- Transformers V4：https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py
- DeepGEMM：https://github.com/deepseek-ai/DeepGEMM
- DeepEP：https://github.com/deepseek-ai/DeepEP
- DualPipe：https://github.com/deepseek-ai/DualPipe
- 3FS：https://github.com/deepseek-ai/3FS
- smallpond：https://github.com/deepseek-ai/smallpond
- TileLang：https://github.com/tile-ai/tilelang
- SLAI T-Rex：https://github.com/SLAI-AITP/SLAI-T-Rex

## 10. 面向 TorchTitan 的迁移矩阵

| 组件 | 复用等级 | 推荐动作 |
|---|---|---|
| Trainer/config/metrics/checkpoint skeleton | 高 | 复制 V3 registry 结构，先加 debug/Flash/Pro config |
| Generic PP split/scheduler | 高 | 先 Interleaved1F1B/VPP；接入 mHC 4H state；之后评估 DualPipeV |
| MTP | 高 | 复用 V3 MTP decoder/loss/state sharing，PP 稳定后启用 |
| MoE/EP | 中高 | 复用 common MoE、GroupedExperts、EP/FSDP mesh；改所有层 MoE、top-6、Hash route 与 router 数学 |
| FSDP/HSDP | 高 | 复用 dense/sparse FSDP mesh；检查 mHC small params 与 expert ownership |
| TP/SP | 中 | 复用 DTensor/SP 基础；CSA/HCA compressor、indexer、grouped output 需新 sharding |
| MLA | 低 | 只能借 low-rank projection 的 Module/DTensor 模式；数学不能直接继承 |
| CSA/HCA | 新写 | reference → autograd → TP → custom device kernel → CP |
| mHC | 新写 | state protocol、Sinkhorn、AC、fused kernel、PP buffer tests |
| Context Parallel | 新写 | neighbor boundary handoff + compressed KV all-gather + select/pad |
| Muon | 中低 | 可借 TorchTitan Muon/optimizer container；必须实现 V4 参数分组与 hybrid ZeRO |
| MegaMoE | 设计可借鉴 | 第一版标准 EP；性能阶段做 waves/async A2A/fused grouped GEMM |
| Deterministic kernels | 新写/后端相关 | correctness 模式优先；逐项替换 atomic accumulation |
| Tensor-level checkpoint | 新 infra | 第一版 SelectiveAC；显存瓶颈后再做 TorchFX tensor annotation |
| HF adapter | 中高 | 以 official config/tensor names 建独立 adapter；做 shape/name coverage |

## 11. 推荐的 TorchTitan V4 PP 实现

### 11.1 代码结构

建议先放实验目录，稳定后进入正式 models：

```text
torchtitan/experiments/deepseek_v4/
  __init__.py
  config_registry.py
  model.py
  mhc.py
  compressed_attention.py
  lightning_indexer.py
  moe.py
  mtp.py
  parallelize.py
  sharding.py
  state_dict_adapter.py
  test_reference.py
  test_pipeline.py
```

### 11.2 mHC state 作为 PP stage 的唯一主输入

一个尽量简单的接口：

```python
from dataclasses import dataclass

@dataclass
class DeepSeekV4PPState:
    hidden: torch.Tensor

def run_stage(stage: nn.Module, state: DeepSeekV4PPState, attention_masks: torch.Tensor | None, positions: torch.Tensor | None) -> DeepSeekV4PPState:
    return DeepSeekV4PPState(hidden=stage(state.hidden, attention_masks, positions))
```

约束：

- `hidden.shape == [B,S,4,H]`；
- stage 内每个 attention/MoE 子层只接收 `A_l X_l -> [B,S,H]`；
- 子层输出经 `C_l` 写回 4 路 state；
- final norm/lm_head 前按官方 head/collapse 规则还原单路 hidden；
- 不要在 stage 边界提前 collapse，否则改变模型数学；
- P2P metadata 必须固定携带 4H shape；DTensor 接收后要按当前 PP rank 的 local mesh/placements 重建。

### 11.3 stage split

第一版按层数切，第二版按 profile 加权切：

- Flash 43 层、4 virtual stages：`11 / 11 / 11 / 10`，初始 cut 可为 11、22、33；
- Pro 61 层、4 virtual stages：`15 / 15 / 15 / 16`，初始 cut 可为 15、30、45；
- 前 3 个 Hash-routed MoE layers 必须留在首段，避免跨 stage 发送 token ids；
- embedding 与 lm_head/MTP 的权重共享需仿照 V3/DualPipe 的浅层与深层 colocate 设计，或先取消物理共享，仅保持参数同步以降低首版复杂度；
- 最终应按 CSA/HCA、专家数、首 3 层路由、lm_head/MTP 和通信等待做 weighted split。

### 11.4 scheduler 选择

推荐顺序：

1. `ScheduleGPipe`：最容易建立顺序 oracle 与发现 stage protocol 错误；
2. `Schedule1F1B`：验证 activation lifetime；
3. `Interleaved1F1B/VPP`：首个可扩展版本；
4. `ScheduleDualPipeV`：仅在显存与 profiler 证明有收益后启用。

不要因为 DeepSeek 原论文使用 DualPipe，就跳过 VPP。SLAI 的 910C profile 显示 V4-Pro 在 64GB NPU 上，VPP 的 reserved memory 已达 51.7–54.6GB；DualPipeV 需要两个 model chunks 与更多 in-flight activations，可能反而迫使 microbatch 变小或重计算变多。

### 11.5 第一版 feature gates

建议默认关闭：

- MTP；
- CP；
- EP/ETP；
- Muon；
- FP8/FP4；
- anticipatory routing；
- MegaMoE；
- compile；
- custom sparse kernel。

使用 BF16 + AdamW + 短序列 + dense attention oracle，先得到 single-rank 与 PP 的 loss/grad parity。随后每次只打开一类 feature。

## 12. Ascend/torch_npu/HCCL 的具体映射

### 12.1 SLAI T-Rex 给出的已验证参考点

在 DeepSeek-V4-Pro、Ascend 910C、global batch 1024 的 profile 中：

| 并行维度 | 通信 primitive | 占通信时间 | 占总 kernel 时间 |
|---|---|---:|---:|
| TP + DP | AllReduce / AllGather / ReduceScatter | 48.4% | 25.2% |
| PP | Send / Receive | 36.7% | 19.2% |
| EP | AllToAllV | 14.5% | 7.6% |

最终并行/系统选择：

- `PP=8 + VPP`；
- attention `TP=2`；
- MoE `ETP=1`，通过 parallel folding 消除额外 ETP all-gather/reduce-scatter；
- async AllToAllV，直到消费点才同步；
- 将 shared expert forward 前移，填充 routing 动态 split-size 引起的 `before_ep_alltoall` 同步空档；
- optimizer states/FP32 masters offload 到 pinned host memory；当前 chunk fused AdamW、下一 chunk H2D prefetch、上一 chunk D2H writeback 三者双缓冲重叠。

该报告从 baseline 11.67% MFU 提升至 34.22%。这是 parallelism、CPU-NPU 协同、memory movement 与 kernel fusion 的组合收益，不应当作任何单项优化的 ablation。

### 12.2 HCCL 通信映射

| V4 机制 | HCCL/PyTorch primitive | 首版实现 | 性能版 |
|---|---|---|---|
| PP mHC state | `send/recv`、`batch_isend_irecv` | 固定 `[B,S,4,H]` P2P | 双 buffer、stream/event overlap、VPP |
| EP dispatch/combine | `all_to_all_single`/AllToAllV | 静态容量或显式 splits | async A2A + shared expert overlap + wave pipeline |
| CP boundary | neighbor P2P | 发送末尾 `m` 个 KV | 与 compression kernel 重叠 |
| CP compressed KV | `all_gather_into_tensor` | padding 后固定 shape | fused select/pad + async gather |
| Muon grad sync | `all_to_all_single` | BF16 exchange + local FP32 sum | batched logical matrices、stochastic rounding |
| DP/FSDP | all-gather/reduce-scatter | TorchTitan existing | bucket/order/profile tuning |

### 12.3 AscendC/CANN 算子优先级

1. `SparseAttnSharedkvGrad`：SLAI profile 占 compute Task-Duration 16.86%，是第一瓶颈；
2. mHC `unweighted RMSNorm + pre-projection contraction + mixing` 链；
3. CSA/HCA KV compressor 与 fused select-and-pad；
4. Lightning Indexer gradient/KL/top-k；
5. partial RoPE + inverse output RoPE；
6. grouped output projection；
7. limited/clamped SwiGLU forward/backward；
8. GroupedMatmul + GmmAdd expert weight-grad；
9. deterministic sparse attention/MoE/mHC reductions；
10. FP8/MXFP4 quantize、scale 与 layout conversion。

SLAI profile 还显示 eager 的 `Cast`、`Add`、view/copy 等小算子形成 20 万级 kernel launch 长尾。NPU 优化应优先把完整数学链保留在 UB 内，而不是仅替换单个 elementwise op。

## 13. 测试与验收矩阵

### 13.1 单算子 reference

- mHC：Sinkhorn 行/列和、非负性、forward/gradcheck、BF16/FP32 parity；
- CSA compressor：与显式 Python window/softmax oracle 对比；
- Indexer：per-query causal mask、top-k、tie、packed sequence；
- sparse core：每个 query 仅访问自己的 selected KV + local SWA；
- partial/inverse RoPE：position shift 与相对位置不变量；
- router：Hash route、sqrt-softplus、top-6、sequence balance；
- clamped SwiGLU：边界点 subgradient。

### 13.2 PP correctness

扩展 `torch.distributed.pipelining` 的 `test_schedule_multiproc::test_grad_with_manual` 思路：

- `full_mod` 是完整 tiny V4，PP 版本是按 world size 切出的 stage；
- `manual` 顺序执行相同 modules，作为 loss/grad oracle；
- 输入从普通 `[B,S,H]` 初始化为 mHC `[B,S,4,H]`；
- 对比每个 stage 参数梯度，而不是只比 final loss；
- 参数化 GPipe、1F1B、Interleaved1F1B、DualPipeV；
- 参数化 `shape_inference` on/off；
- 专门覆盖非整齐层切分、最后 stage lm_head、microbatch 数小于/等于/大于 PP degree。

### 13.3 PP + torch_npu 重点

- HCCL P2P 的 4H tensor shape/dtype/stride；
- `_batch_p2p` 与逐个 P2P 的 grad parity；
- DTensor plain-tensor recv 后 mesh/placement 重建；
- VPP chunk 的 buffer 是否在最后 consumer 完成后释放；
- activation checkpoint 是否重算同一 route indices；
- allocator reserved/active 曲线是否随 step 单调增长；
- dynamic MoE split sizes 是否触发 host sync 或 HCCL mismatch；
- PP+EP+FSDP+TP 的 process-group 创建顺序与 collectives 顺序一致。

### 13.4 分阶段验收标准

| 阶段 | 必须通过 |
|---|---|
| tiny single-rank | forward/loss/全参数 grad 对 reference |
| PP=2 GPipe | loss/grad parity；无 hang；buffer 回落 |
| PP=2 1F1B | 多 microbatch parity；稳定跑 100+ steps |
| PP=2 VPP | virtual chunks parity；无跨 step activation 泄漏 |
| +FSDP | state-dict save/load；reshard parity |
| +EP | token accounting、capacity、router/experts grad parity |
| +TP/SP | DTensor placements 与 local tensor shape 全覆盖 |
| +CSA sparse | dense oracle parity；causal/per-query mask 覆盖 |
| +CP | boundary windows 与 padding/visible range 正确 |
| +Muon | matrix ownership、更新 parity、checkpoint resume |
| NPU performance | profiler 中 P2P/A2A/compute overlap；MFU/step-time 稳定 |

## 14. 推荐里程碑

### M0：模型 schema 与 reference

- 解析 V4-Flash/Pro config 与 HF state dict；
- 实现 tiny mHC、HCA、CSA dense oracle、MoE/Hash routing；
- 完成 single-rank forward/backward parity。

### M1：BF16 mHC PP

- 使用 `[B,S,4,H]` stage protocol；
- GPipe/1F1B，`CP=EP=TP=1`；
- 加入 grad oracle 与显存生命周期测试。

### M2：VPP + FSDP

- explicit FQN cuts；
- SelectiveAC；
- Flash/Pro debug configs；
- checkpoint/state-dict adapter。

### M3：MoE + EP

- 所有层 MoE、前 3 层 Hash routing；
- top-6、shared expert；
- HCCL AllToAllV baseline；
- shared expert 与 split-size sync overlap。

### M4：CSA/HCA + TP/SP

- 完整 compressor/indexer/SWA/partial RoPE/sink/grouped output；
- DTensor sharding；
- AscendC 优先优化 sparse-attention backward 与 mHC 链。

### M5：长上下文 CP

- neighbor tail handoff；
- compressed KV all-gather；
- select-and-pad；
- 从 16K → 64K → 1M 逐级验证。

### M6：Muon、低精度与生产稳定性

- hybrid ZeRO；
- BF16 stochastic-round grad sync + FP32 local sum；
- FP8/MXFP4；
- anticipatory routing/rollback；
- deterministic kernels；
- 最后再评估 DualPipeV/MegaMoE wave kernel。

## 15. 主要风险与决策建议

| 风险 | 影响 | 建议 |
|---|---|---|
| mHC 4H P2P payload | PP bandwidth 和 activation memory 激增 | 优先 VPP、microbatch/profile 调优；不要过早用 DualPipeV |
| CSA per-query top-k 错误 | silent correctness bug | dense oracle + causal/per-query mask 单测作为合入门槛 |
| route recompute 不一致 | backward 数学错误/不稳定 | 显式 cache route indices，AC 复用 |
| Muon 切碎逻辑矩阵 | optimizer 数学错误 | matrix-aware bucket ownership，不用普通 ZeRO 参数 flatten |
| HCCL dynamic split sync | host stall/hang | 固定容量 baseline；统一 collective order；再做异步 splits |
| CUDA kernel 不可迁移 | Ascend 性能落差 | 迁移算法/contract，以 AscendC 重写；参考 SLAI profile 排优先级 |
| 一次打开过多并行维度 | 难以定位 hang/内存/数值问题 | PP→FSDP→EP→TP→CSA→CP→Muon 串行推进 |
| HF 推理代码当训练代码 | backward、mask、determinism 缺口 | 只作 schema/oracle，TorchTitan 内独立训练实现 |

最终建议：**以 V4-Flash tiny 为模型目标，以 TorchTitan DeepSeek-V3 为宿主，以 `[B,S,4,H]` mHC stage state 为第一个核心里程碑，以 VPP 为 Ascend 首选 schedule。** 等 PP 正确性、显存曲线和 HCCL P2P 都稳定后，再引入 CSA sparse、EP、CP 与 Muon。对 NPU 性能，SLAI T-Rex 的 `PP8 + VPP + TP2/ETP1 + async A2A + optimizer swap + AscendC fusion` 比直接照搬 DeepSeek CUDA DualPipe/MegaMoE 更有可迁移性。

## 16. 参考链接

- DeepSeek V4 report：https://arxiv.org/html/2606.19348v1
- DeepSeek V3 report：https://arxiv.org/html/2412.19437v1
- DeepSeek V4 collection：https://huggingface.co/collections/deepseek-ai/deepseek-v4
- DeepSeek V4-Pro：https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
- DeepSeek V4-Flash：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash
- V4 Flash inference reference：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py
- Transformers V4 model：https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py
- TorchTitan：https://github.com/pytorch/torchtitan
- TorchTitan DeepSeek-V3：https://github.com/pytorch/torchtitan/tree/main/torchtitan/models/deepseek_v3
- TorchTitan pipeline parallel：https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/pipeline_parallel.py
- DeepSeek open infra index：https://github.com/deepseek-ai/open-infra-index
- DeepGEMM/MegaMoE：https://github.com/deepseek-ai/DeepGEMM/pull/304
- DeepEP：https://github.com/deepseek-ai/DeepEP
- DualPipe：https://github.com/deepseek-ai/DualPipe
- 3FS：https://github.com/deepseek-ai/3FS
- smallpond：https://github.com/deepseek-ai/smallpond
- TileLang：https://github.com/tile-ai/tilelang
- SLAI T-Rex paper：https://arxiv.org/html/2607.20145v2
- SLAI T-Rex code：https://github.com/SLAI-AITP/SLAI-T-Rex
