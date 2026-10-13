# Kimi K3 + 1F1B 流水线并行 NPU 调试说明

## 结论

`run_kimi_k3_npu_1f1b.sh` 已在 8 张 Ascend 910B2 上完整跑通：
**10/10 个训练步全部完成**，loss 从 12.52 单调降至 3.38（step 9 一次正常的
SGD 抖动），grad_norm 从 15.25 收敛到 2.31，进程组干净销毁，无任何报错。

调试共修复 **14 个问题**（9 个代码 bug、2 个脚本/CLI 问题、2 个环境问题、
1 个通信超时配置问题），逐条记录见下文。

### 最终训练指标（rank7 = last stage，持有 loss）

| step | loss | grad_norm | step | loss | grad_norm |
|------|----------|-----------|------|----------|-----------|
| 1 | 12.51644 | 15.25 | 6 | 5.05704 | 5.28 |
| 2 | 10.50880 | 14.13 | 7 | 4.25825 | 4.63 |
| 3 | 7.76087 | 7.09 | 8 | 3.76490 | 2.61 |
| 4 | 6.43016 | 6.25 | 9 | 4.23975 | 2.14 |
| 5 | 5.76318 | 7.94 | 10 | 3.38300 | 2.31 |

- step 1 loss 12.52 与 vocab=163840 的随机初始化期望值 ln(163840)~=12.0 吻合。
- 每步约 5.5~6.5 分钟（见"性能特征"一节，瓶颈是 KDA 的 eager CPU 回退路径）。
- rank0（first stage）的日志里 loss 显示 -1.00000 是哨兵值（PP 下只有 last
  stage 计算 loss），属正常现象。

### 运行配置

- 硬件/软件：8 x Ascend 910B2，CANN 9.1.0，torch 2.14.0.dev20260719+cpu
  （NPU 定制版），torch_npu 2.14.0.dev20260719，conda 环境 torch214
  （python 3.11）。
- 并行：PP=8（1F1B，num_pp_microbatches=8）+ FSDP2，DP_shard=1，TP=1，EP=1。
- 模型：kimi_k3_debugmodel_text（24 层，其中 18 层 KDA + 6 层 full attention，
  32 专家 MoE，dim=1024，vocab=163840）。
- 数据：本地 C4 单分片 /data/c4/en/c4-train.00000-of-01024.json.gz（HF cache
  已预物化，356,317 行）。
- 训练：tokens/mb=2048，seq_len=1024，AC=full，bfloat16，seed=42，10 步，
  checkpoint 关闭。

---

## 问题清单（按修复顺序）

### 1. ImportError: validate_converter_order 不存在
- 现象：启动即挂，`cannot import name 'validate_converter_order'`。
- 根因：本仓库（WIP 分支）中该函数实际名为 `validate_converter_compatibility`，
  kimi_k3/__init__.py 引用了旧名，且 import 顺序也不满足 isort。
- 修复：`torchtitan/models/kimi_k3/__init__.py` 改用正确函数名并整理 import。

### 2. torchvision 缺失 + ABI 不匹配（环境）
- 现象：`ModuleNotFoundError: torchvision`；直接装 PyPI 稳定版后报
  `operator torchvision::nms does not exist`。
- 根因：稳定版 torchvision 是针对 torch 2.14 稳定版编译的，与本环境的
  dev 定制 torch C++ ABI 不匹配。
- 修复：从 download.pytorch.org 安装与 torch 同夜的
  `torchvision-0.29.0.dev20260725+cpu` wheel，`--no-deps` 安装。
  另：pip 全程使用阿里云镜像 + constraints 文件钉住
  `torch==2.14.0.dev20260719+cpu`，防止依赖解析覆盖 NPU 定制 torch。

### 3. KeyError: 'c4_local'（数据集未注册）
- 现象：配置 kimi_k3_debugmodel_text 时 `KeyError: 'c4_local'`。
- 根因：DATASETS 注册表中没有本地镜像 C4 数据集条目，且 debug 配置里
  原来写死的路径不存在。
- 修复：
  - `torchtitan/hf_datasets/text_datasets.py` 新增 `c4_local`（json 格式，
    data_files 指向 /data/c4/en/*.json.gz）；
  - `torchtitan/models/kimi_k3/config_registry.py` 的 debug 配置改为只用
    单个分片 c4-train.00000-of-01024.json.gz（~35 万文档，短调试够用，
    json.gz -> arrow 物化也快）。

### 4/5. 脚本 CLI 参数与 tyro 语法不匹配
- 现象：`--dataloader.dataset`、`--dataloader.dataset_path`、
  `--activation_checkpoint.mode full`、`--checkpoint.enable False` 均被
  tyro 拒绝（"Unrecognized or misplaced options"）。
- 根因：
  - dataset 字段是 tyro.conf.Suppress（由 config 决定，不暴露 CLI），
    dataset_path 字段根本不存在；
  - 激活检查点模式是 union 类型，tyro 要求位置子命令形式
    `activation-checkpoint:full`，且必须放在所有 flag 之后；
  - bool 字段关闭用 `--checkpoint.no-enable` 而非 `--checkpoint.enable False`。
- 修复：run_kimi_k3_npu_1f1b.sh 删除无效参数，改用正确 tyro 语法。

### 6. set_kimi_k3_sharding_config 缺少必填参数 enable_sp
- 现象：`TypeError: ... missing 1 required keyword-only argument: 'enable_sp'`。
- 根因：KimiK3Model.Config.update_from_config 调用时未传新加的必填参数。
- 修复：传 `enable_sp=False`（kimi_k3 的 parallelize.py 不支持 TP/SP，
  该分支永远走非分片路径）。

### 7. KimiLatentMoE 里过时的负载均衡检查
- 现象：`ValueError: KimiLatentMoE cannot combine sign-based and quantile
  balancing`。
- 根因：该检查属于旧的 quantile 路由方案；当前 WIP 已切换为 sign-based
  平衡（TokenChoiceTopKRouter + register_moe_load_balancing_hook，
  load_balance_coeff=1e-3），检查已过时且必然误触发。
- 修复：删除该检查（`torchtitan/models/kimi_k3/moe.py`）。

### 8. torch.compile(create_block_mask) 在 NPU 上触发 inductor 失败
- 现象：`RuntimeError: 0 active drivers ([]). There should only be one.`
  （inductor/triton 在 NPU 无驱动）。
- 根因：`torchtitan/models/common/attention.py` 里
  `torch.compile(create_block_mask)` 无条件走 inductor，而 NPU 没有
  triton 后端。
- 修复：`create_attention_mask()` 对非 cuda/cpu 设备回退 eager
  `create_block_mask`（语义完全一致，仅慢）。已单独验证 NPU 上 eager
  create_block_mask 与 flex_attention 前向数值正确。

### 9. torch pipelining 新旧 API 不匹配（核心问题）
- 现象：`ValueError: Expecting 8 arg_mbs but got 4`。
- 根因：torchtitan（本仓库 main，2026-09）调用的是 torch main 在 2026-07
  之后新增的预切分微批接口
  `pp_schedule.step(arg_mbs=..., kwarg_mbs=..., target_mbs=...)`；而本机
  安装的 torch 2.14.0.dev20260719（早于该改动）的 step() 没有这些参数，
  它们落入 `**kwargs` 后被整批自动切分逻辑 `_split_inputs` 错误切块，
  导致微批数量对不上。
- 修复：`torchtitan/distributed/pipeline_parallel.py` 新增
  `_PresplitMicrobatchSchedule` 适配器。`_build_pipeline_schedule` 返回前
  用 `inspect.signature` 检测：若已装 torch 的 step() 不含 arg_mbs 参数，
  则用适配器包装 schedule。适配器复刻了 torch main 新 step() 的全部
  bookkeeping（梯度模式检查、stage 的 has_backward 传播、清运行态、
  `_check_inputs` 校验、`_step_microbatches` 委托、last stage 输出合并），
  同时覆盖 step() 与 eval()（validator 用），整批调用路径原样透传。
  torch main 环境下适配器完全不介入，对上游零影响。
- 已验证：torch main 的 PipelineScheduleSingle/Multi.step 与本适配器逐行
  对照，行为一致；单进程冒烟测试通过（预切分/eval/混用拒绝/no_grad 拒绝/
  整批透传/属性透传/输出合并）。

### 10. K3 首阶段 block-residual 校验条件写反
- 现象：`ValueError: First K3 pipeline stage must not receive block residual
  state.`（在首阶段正常路径上必然触发）。
- 根因：WIP 为支持 PP 把 block_residual_TND 改成了可选第二位置参数
  （首阶段初始化为空 [T,0,D]，后续 stage 跨阶段接收），但校验条件写反：
  报错信息说"不得接收"（收到才报错），代码却在 `is None`（正常情况）时报错。
- 修复：`torchtitan/models/kimi_k3/model.py` 条件翻转为 `is not None`。

### 11. eager 因果卷积漏了 groups=C
- 现象：`RuntimeError: Given groups=1, weight of size [6144, 1, 4], expected
  input[1, 6144, 619] to have 1 channels, but got 6144 channels instead`。
- 根因：`kda.py` 的 `_causal_conv1d_eager`（NPU 走的 CPU/GPU eager 回退）
  调 `F.conv1d` 时漏传 `groups=C`，depthwise 权重 [C,1,W] 被按 groups=1 的
  普通卷积解释（in_channels=1）。CUDA 路径用的是 attn_gym 的融合
  causal_conv1d 内核，不经过这段代码，所以从未暴露。
- 修复：`F.conv1d(..., groups=weight_CW.shape[0])`。已对照 attn_gym
  causal_conv1d 的语义（depthwise、[C,W] 权重、conv 后接 silu、按
  cu_seqlens 分段、causal 左 padding）确认 eager 路径等价。

### 12. torch.compile(flex_attention) 在 NPU 上触发 inductor 失败
- 现象：`InductorError: LoweringException: SubgraphLoweringException:
  Buffers cannot be created while lowering a pointwise subgraph`。
- 根因：与问题 8 同类——`FlexInnerAttention._compiled_flex_attn` 是
  `torch.compile(flex_attention, options=inductor_configs)`，NPU 无
  inductor/triton 后端。问题 8 只修了 create_block_mask 这一条编译路径，
  flex_attention 本体还有一条。
- 修复：`compiled_flex_attn()` 静态方法内按 q 的设备类型分流：cuda/cpu 走
  编译路径，其余设备 eager 调 flex_attention（torch_npu 会派发到自带
  内核，语义一致）。已核对 eager flex_attention 签名与调用参数完全兼容
  （kernel_options 由 _apply_kernel_options 统一处理，空 dict 安全）。

### 13. HCCL 建链超时（EI0006）杀死慢速第一步
- 现象：run10/run11 均在训练开始约 8.5 分钟后死于 rank7
  `Communication_Error_Get_Socket(EI0006): Getting socket times out`，
  报错点在 clip_grad_norm 的 PP-mesh allreduce。
- 根因（两个因素叠加）：
  1. KDA 在 NPU 走 eager 回退（问题 8/12 的必然代价）：`_kda_eager` 是
     逐 token 的 Python 循环（每 token 约 6 个小算子），纯 CPU dispatch
     瓶颈。实测 NPU AICore 利用率仅 0-5%——NPU 喂不饱，step 1（含
     metadata 推断与首次建链）需 10 分钟以上。
  2. 1F1B 下 last stage（rank7）最先做完 backward 并入队
     clip_grad_norm 的 PP-mesh allreduce，HCCL 开始为该进程组建链
     （socket）；其余 rank 的 CPU 要更久才到达同一 collective，
     超过 HCCL 建链超时（默认约 510s，由 HCCL_CONNECT_TIMEOUT 控制，
     与 PyTorch 的 PG watchdog 无关——所以单纯调大
     --comm.init_timeout_seconds 无效，run11 已验证）。
- 修复（run_kimi_k3_npu_1f1b.sh 环境变量）：
  ```bash
  export HCCL_CONNECT_TIMEOUT=3600     # 建链等待上限（秒）
  export HCCL_EXEC_TIMEOUT=7200000     # 集合通信执行超时（毫秒）
  ```
  并加 `--comm.init_timeout_seconds 3600 --comm.train_timeout_seconds 3600`。
- 附：单卡基准实测 `_kda_eager` 前向 0.76s、反向 2.97s（T=2048, 2 段），
  单层本身并不慢；流水线内变慢一个量级来自 autograd 逐节点 CPU 开销与
  FSDP/PP 钩子穿插。整段诊断结论：是"慢"不是"死锁"（8 个 worker 全程
  40-90% CPU 活跃计算，rank0 在 06:51 即完成第一步 CPU 侧调度）。

### 14. 脚本未钉住解释器，误用 base 环境 python 3.14
- 现象：run12 启动即挂：`ImportError: cannot import name 'SpmdType' from
  'spmd_types' (/root/miniconda3/lib/python3.14/site-packages/...)`。
- 根因：脚本裸调 `torchrun`，依赖调用方 shell 的 conda 环境；从新 shell
  启动时 PATH 解析到 base 环境（python 3.14，装有旧版 spmd_types）。
- 修复：脚本内钉住 `PYTHON_BIN=/root/miniconda3/envs/torch214/bin/python`，
  用 `"${PYTHON_BIN}" -m torch.distributed.run` 启动，不再依赖调用方环境。

---

## 性能特征与后续建议

- **当前速度**：~6 分钟/步（tps 约 4-6 tokens/s）。瓶颈是 KDA 的 eager
  逐 token 回退（NPU 没有 attn_gym 的 CUDA 内核，inductor/triton 也不可用）。
  这是功能验证可接受的速度；若要提速：
  1. 把 `_kda_eager` 重写为 chunked/scan 形式的向量化实现（gated delta
     rule 的分块并行式，fla 库有参考），可把每层耗时降低 1-2 个数量级；
  2. 或等 torch_npu 提供 KDA/short_conv 的 NPU 内核后走内核路径。
- **数值验证**：本次为功能性跑通（loss 下降、grad_norm 收敛、无 NaN）。
  若要做 CLAUDE.md 要求的 bit-wise 对比（--debug.seed=42
  --debug.deterministic），需在相同配置下跑两次并用
  scripts/loss_compare.py 比对 loss/grad_norm。
- **提交前**：改动过的文件需过 `pre-commit run --all-files`（本仓库用
  flake8 + ufmt，不是 ruff；已按 88 列 black 风格整理过新增代码）。
- **监控小坑**：metrics 输出带 ANSI 颜色码且格式是 `step: N`（冒号无斜杠），
  grep 时注意先 `sed 's/\x1b\[[0-9;]*m//g'` 去色。

## 性能优化

● 问到点子上了——慢的根源不在 PP，PP 只是把“NPU 空转”平均分给了 8 张卡。真正的瓶颈是 KDA 层的 eager CPU 回退路径，这是之前诊断 Bug 13 时实测过的（run13 期间 NPU AICore 利用率仅 0-5%，worker 进程 CPU 却在 40-90%
  空转不掉——CPU 在拼命 dispatch，NPU 在等喂）。

  时间都花在哪了

  这 24 层里有 18 层是 KDA。NPU 上没有 attn_gym 的 CUDA 融合内核、也没有 inductor/triton（Bug 8/12 都被迫回退 eager），_kda_eager 是逐 token 的 Python 循环，每个 token 约 6 个小算子。粗算每个 rank 每步的调度量：

  8 个微批 × ~2-3 个 KDA 层/rank × 2048 token/微批 × 6 算子/token
    × (前向 + AC重算前向 + 反向)  ≈  数十万次微小的 kernel launch

  每次 launch 都要过 Python 解释器 + dispatcher + NPU 下发。tflops 0.02 vs 单卡 300+ TFLOPS 峰值——差 4 个数量级，NPU 基本全程在等 CPU。（按墙钟算有效吞吐约 16384 token / 6 分钟 ≈ 40+ tok/s；打印的 tps:6 应是按 world
  size 均摊口径。）

  为什么 PP 全开也救不了

  每次 launch 都要过 Python 解释器 + dispatcher + NPU 下发。tflops 0.02 vs 单卡 300+ TFLOPS 峰值——差 4 个数量级，NPU 基本全程在等 CPU。（按墙钟算有效吞吐约 16384 token / 6 分钟 ≈ 40+ tok/s；打印的 tps:6 应是按 world
  size 均摊口径。）

  size 均摊口径。）


  为什么 PP 全开也救不了
  为什么 PP 全开也救不了

  1. PP 切分的是“层的归属”，不是 CPU 调度工作本身。 每个 rank 仍要在自己进程里串行跑完那份 Python 循环（GIL 单线程），流水线填满后每步耗时 ≈ 最慢 rank 的 CPU 时间——各 rank 都一样慢。
  2. 气泡占比异常高。 1F1B 的气泡比例 = (p−1)/(m+p−1) = 7/15 ≈ 47%——你配置了 num_pp_microbatches = PP = 8，微批数只等于级数，理论上一半时间在填/排水。经验值 m ≥ 2-4× p（如 m=32）。
  3. AC=full 让前向跑两遍（反向时重算），eager 开销再乘 1.5；FSDP2 的 all-gather 钩子还穿插在逐 token 循环之间。
  4. 顺带：debugmodel 本身计算量就小，PP=8 跑小模型是功能验证配置，不是性能配置——即使在 GPU 上这个组合的 mfu 也高不了。

  提速路径（按性价比排序）

  ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┬──────────────────────────────────────────────────────────────────┬──────────────────────┐
  │                                                         手段                                                          │                             预期收益                             │         成本         │
  ├───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────┼──────────────────────┤
  │ 把 _kda_eager 向量化为 chunked delta rule（分块并行式，fla 库 gated_delta_rule 有现成参考，纯 torch 算子 NPU          │ 1-2 个数量级                                                     │ 中：需要仔细对拍数值 │
  │ 能直接吃）                                                                                                            │                                                                  │                      │
  ├───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────┼──────────────────────┤
  │ AC 从 full 改 none（内存才用 15.6%，余量很大）                                                                        │ ~20%（省掉重算的那遍前向）                                       │ 一行参数             │
  ├───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────┼──────────────────────┤
  │ 微批数提到 16/32 消气泡                                                                                               │ 消掉最多 ~47% 空转（KDA 修好后才有意义，现在瓶颈在 CPU           │ 内存 ↑               │
  │                                                                                                                       │ 不在气泡）                                                       │                      │
  ├───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────┼──────────────────────┤
  │ 等/写 NPU 融合内核（CANN 算子或 torch_npu 后续支持）                                                                  │ 1-2 个数量级                                                     │ 高，长期             │
  └───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┴──────────────────────────────────────────────────────────────────┴──────────────────────┘

  当前 ~6 分钟/步对功能验证是够用的（这次的 100 步 run 会因此跑 ~11 小时）；如果要在 NPU 上做认真的性能评测，KDA 向量化是绕不开的第一步。需要的话我可以把 chunked KDA 的实现 + 与现 eager 路径的数值对拍做出来

## 改动文件清单

| 文件 | 改动 |
|------|------|
| run_kimi_k3_npu_1f1b.sh | 修正 tyro CLI 参数；钉住 torch214 解释器；HCCL/PG 超时配置 |
| torchtitan/distributed/pipeline_parallel.py | 新增 _PresplitMicrobatchSchedule 适配器（torch 新旧 pipelining API 兼容） |
| torchtitan/models/kimi_k3/__init__.py | 修复 validate_converter_compatibility 引用 |
| torchtitan/models/kimi_k3/model.py | update_from_config 补 enable_sp；首阶段 block-residual 校验条件修正 |
| torchtitan/models/kimi_k3/moe.py | 删除过时的 quantile 负载均衡检查 |
| torchtitan/models/kimi_k3/kda.py | _causal_conv1d_eager 补 groups=C |
| torchtitan/models/kimi_k3/config_registry.py | debug 配置改用本地 C4 单分片 |
| torchtitan/models/common/attention.py | create_attention_mask 与 compiled_flex_attn 对非 cuda/cpu 设备 eager 回退 |
| torchtitan/hf_datasets/text_datasets.py | 新增 c4_local 数据集条目 |
| 环境（torch214） | 安装 requirements*.txt（阿里云镜像 + constraints 保护定制 torch）、匹配版 torchvision nightly |

运行日志：/tmp/kimi_run13.log（本次成功运行）；各 rank 分日志在
outputs_ascend/kimi_k3_1f1b/torchrun_logs/29f5ebd5-*/attempt_0/。
