# Kimi K3 训练 Infra 深度研究：并行、算子、框架及向 TorchTitan/Ascend 的迁移

> 研究日期：2026-08-20  
> 主资料：Kimi K3 Technical Report §2、§5.2、Figure 11；MoonshotAI 公开仓库与模型文件；TorchTitan `kimi_k2_7` 当前实现。

## 1. 结论先行

1. **K3 不是 K2.7 的“扩容版”**。它保留 7168 hidden size，但把模型从 61 层、约 1.04T/32.6B active 扩到 93 层、2.78T/104.2B active，同时引入 Hybrid KDA–Gated MLA、AttnRes、Stable LatentMoE、SiTU-GLU 和 MoonViT-V2。真正影响 PP 迁移的不是层数，而是 **AttnRes 令 stage 间状态从单一 hidden tensor 变成 hidden/prefix + block residual bank**。
2. **论文中的预训练并行栈**是 `PP + virtual pipeline stages + interleaved 1F1B + EP + ZeRO-1 DP + Pipeline ZeRO-2 + CP/KCP`。它还将 EP、梯度规约、激活 offload/onload、ViT 前后向塞入 PP 空泡，Figure 11 表达的核心就是这套重叠关系。
3. **官方没有开源完整训练框架**。K3 GitHub 主仓库目前只有报告、README、License 和 assets；Hugging Face 提供架构/推理参考代码和权重 schema，但其中稀疏 MoE 训练分支直接抛出 `NotImplementedError`，不能把 `AutoModel` 当训练实现直接搬进 TorchTitan。
4. **TorchTitan 的 K2.7 是最佳脚手架，但不是 K3 的主体实现**。可直接复用训练入口、VLM 数据拼接、FSDP/HSDP、PP scheduler、DeepSeek-V3 MLA/MoE 的部分 sharding 和 state-dict adapter 结构；必须新写 KDA、AttnRes PP state、Stable LatentMoE、QB，以及后续的 KCP/MoonEP 等价实现。
5. **建议先实现“功能正确的 K3 PP”，再复现 Figure 11**。前者可以基于 TorchTitan generic PP 较快完成；后者还需要统一激活管理器、远端 PP offload、Pipeline ZeRO-2、动态 ViT bubble scheduling 和高度定制的 EP overlap，是独立的 infra 工程。
6. **Ascend 上可迁移的是设计，不是 CUDA 内核**。FlashKDA 是 CUTLASS/SM90+；MoonEP 当前公开设备支持为 NVIDIA GPU，Zhenwu PPU 仍在 review。Ascend 需要先用纯 PyTorch/torch_npu 参考算子打通正确性，再实现 CANN 融合 KDA、grouped GEMM 和 HCCL 通信。Mooncake Transfer Engine 当前公开仓库已声明 Ascend-family transport，但训练态远端激活缓存仍需单独集成验证。

## 2. 资料边界与复现边界

- K3 报告：https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf
- K3 主仓库：https://github.com/MoonshotAI/Kimi-K3
- K3 Hugging Face：https://huggingface.co/moonshotai/Kimi-K3
- K3 text model 参考：https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py
- TorchTitan K2.7：https://github.com/pytorch/torchtitan/tree/main/torchtitan/models/kimi_k2_7

论文没有披露可直接复现实验所需的全部生产信息，例如实际 PP/EP/TP/CP degree、集群拓扑、每卡 batch/microbatch、通信域映射、峰值显存、端到端 MFU、内部 trainer 源码和完整配置。因此下文将内容区分为：

- **论文明确披露**：模型结构、并行维度、关键算法和重叠设计；
- **公开代码可验证**：HF tensor schema、TorchTitan K2.7 的实现边界、MoonEP/FlashKDA/Mooncake 接口；
- **工程建议**：依据上述约束推导的 TorchTitan/Ascend 迁移路径，不等同于 Moonshot 内部实现。

## 3. K2.7 与 K3：模型层面对比

K3 报告的表格原始对照对象写的是“Kimi K2”，不是 TorchTitan 命名的 K2.7。TorchTitan README 明确说明 K2.5、K2.6 和 K2.7-Code 共享同一参数化架构和 tensor schema，因此模型结构上的对照成立；但上下文长度、训练 recipe 和发布 checkpoint 格式应以各 release 为准。

| 维度 | K2/K2.7 家族 | K3 | 对训练 infra 的影响 |
|---|---:|---:|---|
| 总参数 / 激活参数 | 约 1.04T / 32.6B | 2.78T / 104.2B | 参数、梯度和优化器状态压力显著上升 |
| Decoder | 61 层，hidden 7168，64 heads | 93 层，hidden 7168，96 heads | 更需要 PP/VP；hidden 不变有利于复用 embedding、PP buffer 框架 |
| Attention | DeepSeek-V3 风格 MLA | 69 KDA + 24 Gated MLA | 必须增加状态型 KDA 算子、混合层 builder 与 KCP |
| 层排列 | MLA decoder | `[KDA,KDA,KDA,Gated-MLA] × 23 + Gated-MLA` | 可按 24 层边界切 4 个 virtual stages |
| 位置编码 | MLA + RoPE/YaRN | MLA NoPE；位置/衰减主要由 KDA 承担 | 不能原样复用 K2.7 MLA 的 RoPE 路径 |
| Residual | 普通逐层 residual | AttnRes，block size 12 | PP 边界必须传播/缓存 residual bank |
| Routed experts | 384，top-8 | 896，top-16 | EP dispatch 量和负载不均问题更严重 |
| Routed expert 输入宽度 | full hidden 7168 | 先投影到 latent 3584 | EP 通信 payload 减半，但新增 down/up projection 和 norm |
| Expert intermediate | 2048 | 3072 | grouped GEMM 更重 |
| Shared experts | 1 | 2 | 适合和 routed EP 通信并行，但占用更多 dense TP 计算 |
| 激活 | SwiGLU | 有界 SiTU-GLU | 新算子；改善大规模训练数值稳定性 |
| Context | K2 论文基线 128K；TorchTitan K2.x config 可到 256K | 1,048,576 | 普通 CP 不够，需要 KDA 专用 KCP；内存/offload 成为一等公民 |
| Vision | K2.7：MoonViT3d，27 层，1152 dim，16 heads | MoonViT-V2，401M，27 层，12 heads | 视觉负载高度可变，不能长期固定压在 PP stage 0 关键路径 |
| Optimizer | TorchTitan 路径围绕 DistMuon 等现有 optimizer | Per-Head Muon + P2P Muon | 需要新参数分组和分布式 shard fetch 设计 |

Decoder的head头数从“Transformer的一个数字管全部” → “Q/KV 各一个数字” → “MLA头数、每头维度、共享方式全部参数化”。

### 3.1 KDA 是什么，以及为什么它改变 CP

KDA 每个 head 维护递归状态：

\[
S_t=(I-\beta_t k_t k_t^\top)\operatorname{Diag}(\alpha_t)S_{t-1}+\beta_t k_tv_t^\top,\qquad o_t=S_t^\top q_t
\]

工程上需关注：

- Q/K/V 投影后经过 causal ShortConv 和 Swish；Q/K 做 L2Norm；`β` 经 sigmoid；`α` 来自低秩 decay projection。
- 采用 log-decay 下界（报告给出下界 -5），使 16-token tile 的倒数在 BF16 范围内稳定表示，因而 causal tiles 能统一走 dense Tensor Core GEMM，避免对角位置路径。
- 输出使用 head-wise RMSNorm + full-rank gate；训练时 attention output 保持 FP32，以减少有偏舍入。
- chunkwise 实现将 chunk 内 token-parallel 计算和 chunk 间 head-parallel 状态传播重叠。
- 跨设备 KCP 不是 softmax attention 的 ring/context parallel：每个 rank 计算累计 transition `M_i` 与本地产生状态 `S_tilde_i`，做一次固定大小 all-gather，再用 associative prefix scan 恢复输入状态。通信量不随本 rank 序列长度线性增长。

公开 HF text 代码调用 FLA 的 `ShortConvolution`、`FusedRMSNormGated`、`chunk_kda` 和 `fused_recurrent_kda`；训练只允许 chunk mode：

- https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py
- https://github.com/fla-org/flash-linear-attention
- https://github.com/fla-org/flash-linear-attention/pull/691
- https://github.com/MoonshotAI/FlashKDA

### 3.2 Gated MLA

K3 仍保留 24 层 full attention，以补充 KDA 的全局内容交互；但相对 K2.7 MLA 有两个关键变化：

- 不使用 RoPE/YaRN（NoPE）；
- 增加 full-rank channel-wise output gate。

所以 TorchTitan 的 DeepSeek-V3 MLA 可以复用 projection、latent KV 和部分 TP 计划，但必须移除位置编码路径、加入 output gate，并保留报告要求的 FP32 attention output。

### 3.3 AttnRes：K3 PP 的核心难点

AttnRes 不再只把上一层输出当 residual，而是从若干 block 表示中计算伪 query/softmax 权重，按内容选择残差源。K3 的 block size 是 12：93 层形成 7 个完整 12-layer block 和最后 9-layer block。公开 HF 实现维护：

- `prefix_sum`：当前 block 内累积表示；
- `block_residual`：此前 block anchor，形状近似 `[B*S, n_blocks, H]`；
- 在全局 `layer_idx % 12 == 0` 时加入新 anchor；
- 最终 output AttnRes 后才进入 final norm/lm_head。

参考代码：https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py

这意味着 K2.7 的 `x = layer(x)`/单 tensor PP stage protocol 不够。K3 stage 必须接收并返回 `hidden/prefix + residual bank`；同时，切 stage 后必须保留**全局 layer index**，不能让局部 `ModuleList` 从 0 重新编号。

论文的生产优化是 microbatch-keyed cache：PP 通信只增量发送新产生的 block anchor，不在每个 virtual-stage 边界重发整个 bank，并在 microbatch 完成后释放缓存。这是实现 full-size K3 PP 时必须补的优化；把完整 bank 随 hidden 携带只适合 tiny-model 正确性阶段。

### 3.4 Stable LatentMoE、SiTU-GLU 与 QB

Routed path：

1. router 仍看 full hidden 7168；
2. routed token 先由 7168 投影到 latent 3584；
3. 在 latent space 做 896 experts/top-16 dispatch；每 expert 为 `3584 → 3072 → 3584`；
4. combine 后做 latent RMSNorm，再投影回 7168；
5. 两个 shared experts 仍在 full hidden 上计算并与 routed path 相加。

SiTU-GLU 是有界 GLU；报告的参数为 `beta1=4`、`beta2=25`，输出被控制在约 100 以内，用来压制极端激活。

Quantile Bias（QB）采用 sigmoid router。expert bias 只影响 top-k 选择，不进入 mixture weight；top-(k+1) 给出 cutoff margin。大规模实现不必 all-gather 每个 token 的 margin，而是每 expert 做 histogram，再 all-reduce 数百个 bin 的计数并估计 quantile。QB 在推理时冻结。

公开 HF 稀疏 MoE 代码只能作为 schema/reference：训练分支明确抛出 `NotImplementedError("Training mode is not supported in KimiSparseMoeBlock")`，因此 TorchTitan 必须接入自己的可训练 dispatcher/grouped GEMM。

## 4. K3 预训练并行栈

| 维度 | K3 设计 | 主要通信 | 解决的问题 |
|---|---|---|---|
| PP | layer pipeline + virtual stages | point-to-point send/recv | 2.78T 参数和层级显存；跨卡分层 |
| Schedule | interleaved 1F1B | PP P2P | 降低 bubble；允许一个 rank 承载多个非连续 model chunks |
| EP | 896 experts/top-16，MoonEP | dispatch/combine、远端 expert weight prefetch、grad reduce | MoE 参数分布与负载不均 |
| DP | ZeRO-1 | grad collective + optimizer shard | optimizer state 分片 |
| Pipeline ZeRO-2 | DP grad shards 存 CPU；GPU 双 grad buffer | reduce-scatter | 降低梯度常驻显存，并重叠规约/CPU 累加 |
| CP | MLA/ViT 的 context/patch parallel | gather-KV 等 | 超长序列和大图 |
| KCP | KDA transition/state prefix scan | 固定大小 all-gather | 1M context 下 KDA 跨设备状态传播 |
| Optimizer | Per-Head Muon + P2P Muon | parameter-shard P2P fetch | 避免 Muon 对所有参数 shard 做完整 all-gather |

### 4.1 PP + virtual stages + interleaved 1F1B

PP 负责按层拆模型；virtual pipeline 将每个物理 rank 再拆成多个 model chunks。Interleaved 1F1B 在 warmup 后交替做不同 microbatch 的 forward/backward，使每个物理 rank 更容易连续有活可做。

K3 还利用 schedule 做两类非传统工作：

- warmup 阶段不同 PP rank 的 resident activations 数量不均，早期 rank 更高；系统将部分 activation 远端 offload 到较空闲的 PP rank；
- ViT 不再只固定在 stage 0 串行执行：第一个 microbatch 的 ViT forward 提前，其余 ViT fwd/bwd 被切开放进 interleaved 1F1B 的空泡。

### 4.2 MoonEP

普通 EP 的总 step 时间由最热 rank 决定。MoonEP 按每个 microbatch/layer 的实际 router 输出在线规划动态冗余 experts：

- 每个 EP rank 最终严格接收 `S × K` tokens；
- 冗余 expert 权重提前 prefetch，backward 后将临时梯度规约回 owner；
- fused permute/unpermute 直接把 token 写到远端 expert-grouped 位置，grouped GEMM 读取 communication buffer view，避免二次 copy；
- 固定 buffer 为 `S × K`，静态 shape 避免逐层 host sync 和动态 shape 碎片；
- shared experts 在独立流上执行，与 routed path 的 dispatch/compute/combine 重叠。

公开代码：https://github.com/MoonshotAI/MoonEP

值得迁移的是 `固定 token 容量 + 静态 cu_seqlens + 零拷贝 grouped GEMM view + 冗余 expert 在线规划`。但公开实现依赖 symmetric memory/NVLink 语义，设备列表目前只有 NVIDIA 和仍在 review 的 Zhenwu PPU；Ascend 不能直接编译使用。

### 4.3 激活、梯度和 optimizer 内存

论文的 unified activation manager 在 tensor 粒度标注策略，而不是在模型 forward 中硬编码：

- recompute；
- block-FP8 压缩；
- local CPU/off-device offload；
- remote PP-rank offload。

关键实现思想：统一 GPU memory pool；主 compute stream 上管理 GPU 内存以减少多 stream allocator 碎片；按 layer prefetch 并与计算重叠。大部分激活采用 block-FP8 + offload；便宜的 elementwise 重新计算。

MoE 还做了专用 backward 变换：只保存 pre-dispatch input，在 backward 重新 dispatch，并让 dispatch recompute 与 grouped-GEMM backward 重叠。

Pipeline ZeRO-2 将 reduce-scatter 后的 grad shard 存 CPU，GPU 仅保留 ping-pong grad buffers。P2P Muon 只取本 rank 所负责参数的 optimizer shard，并用 chunk buffer 重叠 P2P 和 Newton–Schulz，而不是做完整 all-gather。

注意：这里的 block-FP8 activation storage/offload 不等同于官方 README 所说从 SFT 开始的 MXFP4-weight/MXFP8-activation QAT。

## 5. 如何读 Figure 11

Figure 11 是**重叠示意图**，不是精确到 kernel duration 的 profiler trace。

- 横轴是时间；底部每一横行代表一个物理 PP rank；格内数字是 microbatch id。
- 蓝色是 forward，橙/红色是 backward；不同深浅对应不同 virtual-stage/model chunk。
- 左侧是 warmup：DataLoader、首批 ViT forward 与参数 gather 叠加；紫色虚线表示从早期 PP rank 向较空闲 rank 的 remote activation offload。
- 中间是 steady state：attention、MLP、两个 shared experts（SE1/SE2）与 EP dispatch/combine（EP-D/EP-C）、backward dispatch recompute（EP-DR）、gradient reduce、activation offload/onload 并行。
- 顶部红色长条表示梯度规约并非等所有 backward 完成后一次做，而是在 layer/microbatch 级别持续 overlapped。
- 右侧 cooldown：ViT backward 与 ViT grad reduce 被安排在 decoder pipeline 尾部空隙。

这张图真正表达的是：K3 的效率来自**跨并行维度的 schedule 协同**，不是单独选择了 Interleaved1F1B。TorchTitan 现有 scheduler 可以复现蓝/橙的 PP 骨架，但默认并不自动得到图中的 MoonEP、activation remote offload、Pipeline ZeRO-2 和 ViT bubble injection。

### 5.1 后训练/RL infra 补充

论文后训练部分使用 co-located RL，并把 1M-context rollout 控制在数百张加速卡量级。主要机制包括：

- partial rollouts，避免等待少量超长样本造成尾部空转；
- external KV pool：活跃 decode blocks 留在 device，可能复用但暂时不用的 prefix 驱逐到 CPU DRAM，复用前预取；KDA recurrent state 与 MLA KV block 使用统一生命周期；
- 每轮训练结束后，将训练权重和 optimizer state 暂时 offload 到 NVMe，腾出 host DRAM 给 rollout KV pool，rollout 结束再恢复；
- 根据 active/queued requests 和 KV utilization 自动 throttle admission；
- reference/non-policy model 不常驻额外完整 buffer，而是复用 policy FP32 gradient buffer，chunk-by-chunk materialize 并用双 buffer/prefetch 重叠；
- AgentENV 以 Firecracker microVM 隔离工具环境，支持 pause/resume、fork、snapshot 和增量 checkpoint，避免 agent 等待外部工具时长期占用完整 sandbox 资源。

这些机制与“在 TorchTitan 上先跑通 K3 PP 预训练”不是同一阻塞路径；但 external state lifecycle、partial rollout 和 buffer reuse 对后续 K3 RL 平台很值得借鉴。报告没有给出这套 RL trainer/AgentENV 的完整可复现源码。

## 6. 算子与 kernel 清单

| 模块 | 训练关键算子 | 精度/融合重点 | TorchTitan/Ascend 状态 |
|---|---|---|---|
| KDA | causal depthwise ShortConv；Q/K L2Norm；chunk recurrence；transition scan | decay lower bound；FP32 output；head-wise RMSNorm + gate | 必须新增；NPU 先 reference，再 CANN fuse |
| Gated MLA | latent Q/KV projection；NoPE attention；full-rank output gate | output FP32；KV staging overlap | 可改 DeepSeek-V3 MLA |
| AttnRes | block bank RMSNorm；score projection；softmax；weighted reduction | norm/score 建议 FP32 | 必须新增，且修改 PP state |
| LatentMoE | 7168→3584；EP permute/all-to-all；grouped GEMM；combine；norm；3584→7168 | 静态 token buffer；zero-copy view | 可复用 dispatcher 框架，数据宽度和顺序重写 |
| SiTU-GLU | bounded tanh/sigmoid/gate multiply | FP32 中间值更稳 | 易先用组合算子，再 fuse |
| QB | top-(k+1)；margin histogram；quantile update | 每 expert 数百 bins | 新增 all-reduce histogram |
| Optimizer | per-head Newton–Schulz；P2P shard fetch | chunk/ping-pong buffer | 后置里程碑，不阻塞第一版 PP |
| Vision | patch embed；空间/时间 attention；temporal pool；2×2 pixel shuffle | 动态 image shapes | 先复用 K2.7 VLM data path，再换 encoder |

## 7. 开源状态：哪些是真代码，哪些只是论文设计

| 项目 | 已公开内容 | 能否直接训练 K3 |
|---|---|---|
| Kimi-K3 GitHub | README、报告、License、assets | 否；没有 trainer/model implementation |
| Kimi-K3 Hugging Face | 权重、config、Transformers 架构/推理参考 | 否；KDA 有训练 chunk 路径，但 sparse MoE training 未实现 |
| FLA | training-ready linear attention/KDA、融合模块；已有 KDA CP | CUDA/ROCm/XPU 可作为 KDA 基线；无 Ascend backend |
| FlashKDA | CUTLASS 高性能 KDA，SM90+、CUDA 12.9+ | CUDA 专用；NPU 不可直接迁移 |
| MoonEP | 训练态 EP dispatch/combine/prefetch/reduce-grad | NVIDIA 可集成；Ascend 需重写通信/内存层 |
| Mooncake Transfer Engine | 多层级、高带宽数据传输；当前声明含 Ascend-family transport | 可借鉴/试接 remote activation，但不是开箱即用训练管理器 |
| TorchTitan K2.7 | VLM + DeepSeek-V3 decoder，FSDP/TP/EP/PP 脚手架 | 是 K3 最合适的宿主，但需新增核心模型与 infra |

授权注意：K3 repo/weights 使用 Kimi K3 License，TorchTitan 是 BSD 风格项目。若计划 upstream，不能默认把 HF 文件整段复制进 TorchTitan；更稳妥的是依据论文、公开 config/tensor schema 做可验证的独立实现，并单独做 license review。

## 8. 面向 TorchTitan 的迁移矩阵

| 组件 | 复用等级 | 推荐动作 |
|---|---|---|
| Trainer/config/logging/checkpoint skeleton | 高 | 直接沿用 K2.7 注册和 job config |
| VLM media placeholder/scatter/data pipeline | 高 | 先复用，后替换 MoonViT-V2 encoder |
| Generic PP scheduler | 中高 | 复用 GPipe/1F1B/looped schedule；新增 K3 stage state 与精确 FQN split |
| FSDP/HSDP | 高 | 按 layer fully-shard；AttnRes 顶层输出模块放末 stage |
| MLA | 中高 | 复用 latent projection/TP 基础；移除 RoPE，加入 output gate/FP32 output |
| K2.7 MoE/EP | 中 | 复用 router/dispatcher/grouped GEMM 框架；改成 latent-before-dispatch、top-16、两 shared experts |
| Qwen3.5 hybrid layer pattern | 中 | 借其 linear/full attention layer builder 和 TP shape 思路；GDN 数学不能替代 KDA |
| KDA | 低/新写 | reference forward/backward → device kernel → TP → KCP |
| AttnRes | 低/新写 | 新增 block state、PP cache、checkpoint 策略 |
| QB | 新写 | 先关闭；EP 正确后实现 histogram all-reduce |
| MoonEP | 设计可借鉴 | 第一版用 TorchTitan 标准 EP；性能阶段再做动态冗余 expert |
| Unified activation manager / Pipeline ZeRO-2 | 新 infra | 第一版用 AC/FSDP；显存或规模需要时再补 |
| ViT bubble schedule | 新 infra | multimodal correctness 后按 profiler 引入 |

关键代码入口：

- K2.7 model：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/model.py
- K2.7 parallelize：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/parallelize.py
- K2.7 sharding：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/sharding.py
- K2.7 adapter：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/state_dict_adapter.py
- Generic PP：https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/pipeline_parallel.py
- Qwen3.5 GDN：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/qwen3_5/gdn.py
- Qwen3.5 sharding：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/qwen3_5/sharding.py

## 9. 推荐的 K3 PP 实现

### 9.1 代码结构

先放 `torchtitan/experiments/kimi_k3/`，稳定后再移入 `torchtitan/models/kimi_k3/`：

```text
kimi_k3/
  __init__.py
  config_registry.py
  model.py
  kda.py
  gated_mla.py
  attention_residual.py
  moe.py
  vision_encoder.py
  pipeline.py
  parallelize.py
  sharding.py
  state_dict_adapter.py
  README.md
```

尽量保留 TorchTitan PP 自动切分熟悉的顶层 FQN：`tok_embeddings`、`layers.*`、`norm`、`lm_head`、`vision_encoder`。不要直接继承 K2.7 的 DeepSeek-V3 model forward，因为 K3 decoder layer 的输入/输出协议不同；更适合组合公共小模块，重写 K3 `Decoder`。

### 9.2 层类型与 stage split

```python
def k3_attention_kind(layer_idx: int) -> str:
    return "mla" if (layer_idx + 1) % 4 == 0 or layer_idx == 92 else "kda"

K3_PP_CUTS = ["layers.24", "layers.48", "layers.72"]
```

对 text-only correctness，推荐 `PP=2 + 4 virtual stages + Interleaved1F1B`：

| Virtual stage | 层范围（0-based） | 组成 |
|---|---|---|
| VS0 | 0–23 | 18 KDA + 6 MLA；tok embedding；暂不启用 vision |
| VS1 | 24–47 | 18 KDA + 6 MLA |
| VS2 | 48–71 | 18 KDA + 6 MLA |
| VS3 | 72–92 | 15 KDA + 6 MLA；output AttnRes、norm、lm_head |

24/48/72 同时是 12-layer AttnRes block 边界，能降低 state 处理复杂度。开启 vision 后不要简单把完整 401M ViT 永久压在 VS0；先用 `pipeline_parallel_first_stage_less_layers` 做粗平衡，随后再实现论文的 ViT bubble scheduling。

### 9.3 PP state 的两阶段实现

**正确性版**：定义固定 shape 的 stage carrier，至少包含：

```python
@dataclass
class K3PPState:
    hidden: torch.Tensor
    block_residual: torch.Tensor
```

若当前 TorchTitan/PyTorch pipeline shape inference 对复合对象支持不稳定，可在 tiny model 中将 fixed-capacity residual bank 与 hidden 打包成单 tensor，并在 stage wrapper 中解包。必须确保所有 microbatch shape 静态；不要让 bank 的第二维在运行中变化。

**生产版**：对每个 `(microbatch_id, attn_res_block_id)` 建 cache；边界只发送新 anchor 和 hidden，不重复发送历史 bank；下游 virtual stage 查 cache；microbatch backward 完成后释放。否则 full-size K3 的 PP 带宽会被 residual bank 放大。

还要注意：末 stage 上的 `output_attn_res_norm/proj` 属于模型输出路径，自动 layer 平均切分不会认识这些 FQN，需要显式放入最后一个 model part。

### 9.4 TP/EP 计划

- **KDA TP**：Q/K/V、decay up、beta、full-rank gate 按 heads 做 column-wise；ShortConv channel、`A_log`、`dt_bias` 与本地 heads 一致；small decay-down projection 可先 replicated；`o_proj` row-wise。每个 TP rank 运行本地 heads 的 KDA kernel。
- **Gated MLA TP**：低秩 down/norm 可先 replicated，up projection column-wise，output row-wise；删除 RoPE cache；新增 output gate column-wise。
- **AttnRes**：第一版让 bank 和 hidden 使用相同 sequence placement；norm/proj replicated，避免过早引入 DTensor reduce 语义。
- **Stable LatentMoE**：router 看 full H；先执行 routed down projection，再 dispatch 3584 latent；expert 在 EP 上；shared experts 走 dense TP；combine 后 norm/up。
- **启用顺序**：EP=1 → 标准 EP=2 → TP/SP → QB → MoonEP 等价优化。不要在第一个版本同时打开 PP+EP+TP+FSDP+AC。

### 9.5 CP/KCP

TorchTitan K2.7 当前 README 仍将 CP 列为 TODO。即便 generic CP 可用，也不能直接替代 KCP：KDA 需要 transition/state 的 associative scan，而 MLA/ViT 才走常规 KV gather/ring 类路径。建议把 1M context 放在最后阶段：

1. 8K/64K 验证无 CP；
2. MLA/ViT 普通 CP；
3. KDA KCP fixed-size all-gather + prefix scan；
4. 256K/1M 数值与性能验证。

## 10. Ascend NPU/HCCL 迁移

### 10.1 通信映射

| K3 机制 | CUDA/NCCL 语义 | Ascend/HCCL 目标 |
|---|---|---|
| PP | send/recv、batched P2P | `dist.send/recv` 或 `dist.batch_isend_irecv`，先验证 buffer lifetime |
| EP | all-to-all/all-to-all-v | HCCL `all_to_all_single`/变长 dispatch；固定容量优先 |
| KCP | fixed-size all-gather | HCCL all-gather `M_i` 与 `S_tilde_i`，本地 prefix scan |
| QB | histogram all-reduce | HCCL all-reduce int/count bins |
| ZeRO-1/2 | reduce-scatter + all-gather | HCCL reduce-scatter/all-gather；CPU shard staging |
| P2P Muon | peer shard fetch | HCCL P2P；chunk double buffer |
| Remote activation | RDMA/NVLink/TE | Mooncake Ascend transport 或 host/NPU staged fallback |

### 10.2 NPU 优先算子

1. causal depthwise ShortConv1d；
2. KDA chunk recurrence、triangular transition 与 GEMM；
3. fused head-wise RMSNorm + gate；
4. SiTU-GLU；
5. AttnRes FP32 norm/softmax/weighted depth reduction；
6. latent MoE grouped GEMM；
7. EP permute/all-to-all/unpermute；
8. QB histogram all-reduce；
9. PP stage send/recv + AttnRes cache lifecycle。

FlashKDA 当前要求 CUTLASS、SM90+、CUDA 12.9+，不能作为 NPU backend。FLA 当前公开平台列出 NVIDIA/AMD/Intel，也没有 Ascend。建议先写纯 PyTorch differentiable KDA reference，让 torch_npu 跑通 autograd；再用 CANN 自定义算子逐步替换 profiler 热点。

Mooncake 当前公开 README 已列出 Ascend-family transports，这是远端激活 offload 的潜在入口；但需要验证 NPU HBM 注册、异步 completion、overlapped region、训练 stream/event 语义和异常恢复，不能因为“支持 Ascend”就假定可直接复现论文路径。

### 10.3 已知组合风险

TorchTitan issue #2189 展示了 NPU 上 `PP+EP+FSDP+TP+full checkpointing` 在序列从 4K 增到 8K 时出现 DTensor `Partial` redistribution 和 recompute metadata shape 不一致。这与 K3 的动态 routed-token shape、AttnRes state、长序列组合高度相关：

- https://github.com/pytorch/torchtitan/issues/2189

TorchTitan 的异步 activation offload 目前也仍是开放需求，不能假定已有 K3 unified activation manager 的等价实现：

- https://github.com/pytorch/torchtitan/issues/2379

在 PyTorch 2.11/torch_npu 上，PP 首要回归项应是 `_batch_p2p → dist.batch_isend_irecv`、手工 shape inference、前反向 buffer 生命周期与多 microbatch gradient parity。可从 `test_schedule_multiproc::test_grad_with_manual` 的思路扩展一个 `K3PPState` 用例：比较非 PP 与 PP 的 loss、logits、每个参数梯度以及一次 optimizer step。

## 11. 推荐里程碑与验收

| 阶段 | 范围 | 验收标准 |
|---|---|---|
| M0 | TorchTitan K2.7 debugmodel，Ascend PP=2 | GPipe、1F1B、looped schedule 均不 hang；grad parity |
| M1 | tiny K3 text-only，单卡 | H=256、12 层（9 KDA+3 MLA）、block=4、8 experts top-2、latent=128；FP32 reference parity |
| M2 | tiny K3 PP=2 | composite/packed state；no-PP vs PP loss/logits/grads/optimizer-step parity |
| M3 | 4 virtual stages | cuts 对齐 AttnRes block；microbatches ≥ total virtual stages；无 stale cache |
| M4 | AC + FSDP | 全局 layer id、recompute shape、state-dict round trip 正确 |
| M5 | Stable LatentMoE + EP | EP=1/2 parity；routed/shared path 梯度正确；动态 routing 不改 recompute metadata |
| M6 | TP/SP | KDA head shard、MLA projection shard、shared expert layout 正确 |
| M7 | MoonViT-V2 | text/image parity；先 stage0 粗平衡，再 bubble schedule |
| M8 | 长上下文 | MLA/ViT CP → KCP；64K→256K→1M |
| M9 | 性能 infra | QB、MoonEP 等价、统一 activation manager、Pipeline ZeRO-2、P2P Muon |

必须覆盖的 PP 测试：

- split 正好在 layer 12/24/48/72 前后；
- stage-local ModuleList 不改变 global `layer_idx`；
- `output_attn_res_*` 只在 last stage；
- 不同 microbatch 数、最后一个 microbatch、forward-only/eval；
- PP P2P buffer 复用前已完成 work/event；
- backward 后 microbatch cache 全释放；
- 动态 router 在 checkpoint recompute 中选择一致或显式保存 routing decision；
- state-dict 从 HF FQN 到 TorchTitan FQN 的可逆转换。

## 12. 代码索引

### K3 官方

- 报告：https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf
- 主仓库：https://github.com/MoonshotAI/Kimi-K3
- HF 模型：https://huggingface.co/moonshotai/Kimi-K3
- text/KDA/AttnRes/MoE reference：https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py
- multimodal wrapper/vision reference：https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_k3.py
- config：https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json

### K3 infra 组件

- FlashKDA：https://github.com/MoonshotAI/FlashKDA
- Flash Linear Attention：https://github.com/fla-org/flash-linear-attention
- MoonEP：https://github.com/MoonshotAI/MoonEP
- Mooncake Transfer Engine：https://github.com/kvcache-ai/Mooncake

### TorchTitan 参考

- K2.7 目录：https://github.com/pytorch/torchtitan/tree/main/torchtitan/models/kimi_k2_7
- K2.7 README：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/README.md
- K2.7 model：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/model.py
- K2.7 parallelize：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/parallelize.py
- K2.7 sharding：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/sharding.py
- K2.7 state-dict adapter：https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/kimi_k2_7/state_dict_adapter.py
- Generic pipeline：https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/pipeline_parallel.py
- Qwen3.5 目录：https://github.com/pytorch/torchtitan/tree/main/torchtitan/models/qwen3_5

## 13. 最终建议

如果目标是“在 TorchTitan 上跑通 K3 的 PP 训练”，最短路径是：

1. 以 K2.7 为 VLM/trainer/PP/FSDP 脚手架；
2. 先做 tiny、text-only K3，关闭 QB、MoonEP、KCP、ViT 和 P2P Muon；
3. 新写 hybrid layer、KDA reference、Gated MLA、AttnRes、Stable LatentMoE；
4. PP stage state 先求静态 shape 和梯度正确，再改成 incremental AttnRes cache；
5. 按 `PP → AC/FSDP → EP → TP/SP → vision → CP/KCP → offload/optimizer` 逐维打开；
6. Ascend 上优先验证 HCCL P2P 和 grouped MoE 动态 shape，再进入融合算子优化。

这一路线可以先得到“可训练、可验证、可逐步优化”的 K3；若一开始追求 Figure 11 的完整重叠，模型 bug、DTensor layout、HCCL P2P、activation cache 和 kernel 性能问题会同时耦合，定位成本会非常高。
