# Kimi K3 MoonEP + PP 三组实验报告

实验日期：2026-11-15。服务器：177.45.25.1；容器：cxy_pta；环境：torch215。

本次完成三组实验：1F1B + Full AC 的原生 EP / MoonEP 配对对照，以及 ZBVZeroBubble、DualPipeV 搭配 MoonEP 和默认原生 remat 的功能验证。成功运行均为单机 8 卡、10 步。V 型策略的结果不能解释为 Full 重计算已验证，也不能将其与旧 Replayable 测试的全部差异归因于 MoonEP。

## 1. 主要结果

- 公平性能对照取双方均设置 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True 的复测：原生 EP 为 29.0609 秒/步，MoonEP 为 26.6525 秒/步；平均步耗时降低 8.29%，名义吞吐提升 9.04%。
- 原始分配器下原生 EP 完成 10 步；MoonEP 在第 5 步 OOM，保留失败记录，不能用前几步形成完整性能结论。
- ZBVZeroBubble + MoonEP + DefaultActivationRematConfig：2.1750 秒/步，10 步、退出码 0。
- DualPipeV + MoonEP + DefaultActivationRematConfig：1.4155 秒/步，10 步、退出码 0。
- 本轮未验证 ZBV / DualPipeV 的 FullActivationRematConfig，未做数值一致性或长期收敛验收。

## 2. 环境与源码

| 项目 | 受测值 |
| --- | --- |
| 硬件 | 单机 8 × Ascend 950DT；运行时每卡总量约 91.75 GiB |
| 并行度 | DP-replicate=1、DP-shard=4、EP=4、PP=2、TP=1、CP=1 |
| Python | /home/cxy/miniconda3/envs/torch215/bin/python |
| PyTorch / torch_npu | 2.15.0+cpu / 2.15.0+git1a25e6b；实际训练设备为 NPU |
| torch-remat / NumPy | 0.2.2 / 1.26.4 |
| TorchTitan | 0.4.0，editable 源码 /home/cxy/titan/torchtitan；该快照无可用 Git 元数据，未取得提交号 |
| TorchTitan-Ascend | /home/cxy/titan/torchtitan-ascend，4d7181b40b23c8cce758a08f89f9df1ee42f3744 |
| PR #189 head | 92725abde7ee9abf2a955bb7d6fed925bf1fbe40 |
| MoonEP 源码 | caffdc91a87d7cbd7478c22c0273e69ec2b9c495 |

Ascend 受测提交含 [PR #189](https://gitcode.com/Ascend/torchtitan-ascend/pull/189/discuss) 的 MoonEP 适配及后续 GMM 兼容修正，不是直接检出 PR head。未记录卡间互连拓扑图，结论限定此单机环境。

MoonEP 从共享目录 /mnt/share/s00977099/MoonEP 复制到实验副本。共享预编译 Python 扩展与 torch215 有 ABI 符号不匹配，已在副本内重编 Python C++ binding，保留该源码对应的 kernel / SHMEM 库，未替换其他环境的包。构建记录为实验目录 build-extension.sh、build.log、build.exit=0。

构建设置含 MOONEP_BUILD_BACKEND=npu、MOONEP_BACKEND=npu、ASCEND_MOONEP_PRODUCT=Ascend950、ASCEND_MOONEP_SIMT=1、ASCEND_MOONEP_UDMA=1。编译支持 UDMA 不等于运行启用 UDMA：本次沿用同步 MTE 默认配置，recompute_dispatch=False、prefetch_sync=False、grad_publish=collective。

## 3. 配置与测量口径

共同模型为 Kimi K3 7.47B 配方：13 层、32 专家、top-k=2、隐藏维度 4608、词表 2048；总参数 7,465,655,104，活跃参数 3,470,796,608。采用 BF16、DistMuon + AdamW、学习率 1e-5；model.local_compile_regions=[]，梯度累积次数为 1。

| 配置 | 第一组：1F1B 对照 | 第二、三组：V 型调度验证 |
| --- | --- | --- |
| 调度 | 1F1B | ZBVZeroBubble / DualPipeV |
| PP 虚拟 stage | 总计 2，每 PP rank 1 个 | 总计 4，每 PP rank 2 个 |
| token slots / microbatch / DP rank | 32768 | 1024 |
| PP microbatches | 8 | 4 |
| 名义全局 token slots / step | 1,048,576 | 16,384 |
| maximum context length | 2048 | 2048 |
| 数据包装 | SingleDatasetConfig，关闭 packing | MMSamplePackingConfig，保留默认 packing |
| 重计算 | FullActivationRematConfig | DefaultActivationRematConfig |
| attn_res_cache | 配方原值 | MoonEP 引擎自动关闭 |
| 分配器 | 原始设置及双方 expandable 配对复测 | 原始设置 |
| 步数 | 10 | 10 |

1024 / 32768 是 microbatch 的 token 槽位预算，不应直接记作序列长度；含 padding 的槽位数也不等于 loss 有效 token 数。第一组与第二、三组的 token 预算、packing、remat 不同，不适合横向按耗时评判调度优劣。

**步耗时**来自 rank 0 的 structured_logs/training.global_rank_0.jsonl 中 step_end 原始毫秒值，取 step 3–10 算术平均；另检查全部 8 个 rank 均完成 step 1–10 的 collect_dist_metrics_end。前两步排除以降低启动和预热影响。每项只有一次短程运行，未证明稳定性，未给出重复实验置信区间。

step_end 是训练循环主机端计时，覆盖 train_step 和该 span 内收尾；train_step 的 loss / grad_norm 标量读取带有主机同步。本轮未额外插入每步 torch.npu.synchronize，未使用 NPU event 或 profiler 分离 kernel 与通信时间，表格反映日志中的训练步耗时。

**名义吞吐** = 全局 token 槽位 / 8 / 平均步耗时。**MFU** 使用现有估计 22,001,281,920 FLOPs/token，分母仍为 312 TFLOPS/卡的 A100 回退值，不是 950DT 真实 MFU；真实峰值更高时，真实 MFU 更低。

**显存**取全部 rank、全部 10 步的控制台 memory 最大值，该字段对应 PyTorch max_reserved，不是峰值活跃 allocated；未必包含 MoonEP 外部 SHMEM / VMM 的全部占用，不能据此宣称整卡 HBM 精确节省量。

配对复测的 global_valid_tokens 在 10 步中逐步一致，范围为 2,289–2,962；这是 loss 有效 token 计数，远小于 1,048,576 的名义槽位预算，不能将表中吞吐当作有效训练 token 吞吐，也不能仅凭该计数相同确认输入逐位相同。双方未从共同初始 checkpoint 加载，未逐份校验完整输入与随机状态；loss / grad_norm 有差异，未判定数值一致性。日志还有 FSDP 返回 view 张量的通用警告，本次短程完成不代表该风险或长期质量已完成验收。

## 4. 第一组：1F1B + Full AC

| 实验 | 完成步数 | step 3–10 均耗时 / s | 名义 tokens/s/卡 | A100 回退 MFU / % | 最大 reserved / GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史原生 EP 基线 | 10 | 33.5561 | 3906.06 | 27.54 | 88.00 |
| 本轮原生 EP，原始分配器 | 10 | 29.0986 | 4504.40 | 31.76 | 83.53 |
| 本轮 MoonEP，原始分配器，失败 | 4 | 未形成完整窗口 | — | — | 85.42 |
| 配对复测：原生 EP + expandable | 10 | 29.0609 | 4510.25 | 31.80 | 74.97 |
| 配对复测：MoonEP + expandable | 10 | 26.6525 | 4917.81 | 34.68 | 83.56 |

历史基线只作背景。公平结论只取最后两行：双方同配方、1F1B、Full AC、token 预算、packing 和 expandable 设置；MoonEP 一侧增加 npu_moonep override，并通过 derive(config, MoonEPTrainer.Config) 使用专用引擎。因此比较的是 MoonEP 适配整体，包含专家实现与引擎。

原始 MoonEP 在第 5 步 rank 1 报 OOM：申请 2.38 GiB，总量 91.75 GiB，allocated 66.28 GiB、reserved 82.48 GiB、空闲 2.32 GiB；随后出现 aclshmem_finalize -3 清理错误。不能只凭 reserved 与 allocated 的差值认定唯一根因。双方改用 expandable 后完成运行，说明分配器设置影响此配置能否跑通，原配置仍应记为失败。

## 5. 第二组：ZBVZeroBubble + MoonEP

| 实验 | 完成步数 | step 3–10 均耗时 / s | 名义 tokens/s/卡 | A100 回退 MFU / % | 最大 reserved / GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧原生 EP + ReplayableBlockCheckpoint | 10 | 10.5817 | 193.54 | 1.36 | 73.15 |
| 本轮 MoonEP + DefaultActivationRematConfig | 10 | 2.1750 | 941.60 | 6.64 | 38.48 |

两次均为 1024 token slots / microbatch、4 microbatches、PP2 / EP4。旧记录使用 ReplayableBlockCheckpoint，新记录使用默认原生 remat，且专用引擎处理专家 split backward 和 attn_res_cache。这些变量共同变化，10.5817 → 2.1750 秒/步不能视为单独更换通信库的加速比。

## 6. 第三组：DualPipeV + MoonEP

| 实验 | 完成步数 | step 3–10 均耗时 / s | 名义 tokens/s/卡 | A100 回退 MFU / % | 最大 reserved / GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧原生 EP + ReplayableBlockCheckpoint | 10 | 4.0806 | 501.89 | 3.54 | 72.48 |
| 本轮 MoonEP + DefaultActivationRematConfig | 10 | 1.4155 | 1446.82 | 10.20 | 36.58 |

本轮 DualPipeV 与本轮 ZBV 的模型、token 预算、packing、默认 remat、MoonEP 配方一致，仅调度字段不同。两者完成 10 步，验证本次小 token 预算下的短程执行路径；旧 Replayable 的 4.0806 秒/步同样不能作为 MoonEP 单因素收益基线。

用户给出的根目录 kimi_k3_7b_dualpipeV_replay_ac_1024_console.log 未找到；实际参考文件在 outputs_ascend，文件名为小写 dualpipev，准确路径见下文。

## 7. 重计算结论的边界

MoonEPTrainingEngine 对相应 schedule 配置 split backward，activation_remat 非空时进入 split_backward_context：关闭 donated_buffer，在 retain_graph 回放中保留 remat 保存输入，并让 weight backward 保留图，适配拆开的输入梯度和权重梯度计算。K3 的 ZBV / DualPipeV 路径同时关闭 attn_res_cache。这些处理在 MoonEP 专用路径，普通 TrainingEngine 不会自动进入。

本轮两种 V 型调度日志明确为 DefaultActivationRematConfig：save_regions=['*']，recompute_regions=['*routed_experts.w13.*']。但 MoonEP 专家经 moonep_experts 自定义 region 执行，ops.py 中该 region 标记 recompute=False；默认 w13 模式不等于 MoonEP 专家整体重算。recompute_dispatch=False 也未启用另一条专家 dispatch 重算实现。

本次确认“默认原生 remat 配置与该执行路径能完成 10 步”，不能确认“专家整体或全 block 已按 Full 重算”。未采集 replay trace 或回放覆盖率，未做同路径 None / Default / Full 三方对照。Full、Selective 及其他 token 规模的支持状态不能外推。

## 8. 日志路径与查看命令

先连接服务器并进入容器：

~~~bash
ssh root@177.45.25.1
docker exec -it cxy_pta bash
cd /home/cxy/titan
~~~

实验根目录为 /home/cxy/titan/moonep_1f1b_compare_20261115。下列均为容器内绝对路径；/home 为宿主机挂载，亦可在宿主机读取。

### 8.1 本轮控制台日志

~~~text
/home/cxy/titan/moonep_1f1b_compare_20261115/baseline_console.log
/home/cxy/titan/moonep_1f1b_compare_20261115/moonep_console.log
/home/cxy/titan/moonep_1f1b_compare_20261115/baseline_expandable_console.log
/home/cxy/titan/moonep_1f1b_compare_20261115/moonep_expandable_console.log
/home/cxy/titan/moonep_1f1b_compare_20261115/zbv_moonep_console.log
/home/cxy/titan/moonep_1f1b_compare_20261115/dualpipev_moonep_console.log
~~~

前两项是原始分配器尝试，其中 moonep_console.log 包含 OOM；第三、四项为第一组最终配对结果；第五、六项为第二、三组。

### 8.2 每组 rank 0 完整日志

**历史 1F1B 基线**

~~~text
/home/cxy/titan/outputs_ascend/kimi_k3_7b_1f1b_ac_final/torchrun_logs/none_zg9jpadx/attempt_0/0/stdout.log
~~~

**本轮原生 EP，原始分配器**

~~~text
/home/cxy/titan/moonep_1f1b_compare_20261115/baseline/torchrun_logs/none_irsuk8kr/attempt_0/0/stdout.log
~~~

**本轮 MoonEP，原始分配器，失败**

~~~text
/home/cxy/titan/moonep_1f1b_compare_20261115/moonep/torchrun_logs/none_rz5w0jsm/attempt_0/0/stdout.log
~~~

**第一组最终：原生 EP + expandable**

~~~text
/home/cxy/titan/moonep_1f1b_compare_20261115/baseline_expandable/torchrun_logs/none_02xay95b/attempt_0/0/stdout.log
~~~

**第一组最终：MoonEP + expandable**

~~~text
/home/cxy/titan/moonep_1f1b_compare_20261115/moonep_expandable/torchrun_logs/none_y59xzog1/attempt_0/0/stdout.log
~~~

**第二组旧 Replayable**

~~~text
/home/cxy/titan/outputs_ascend/kimi_k3_7b_zbv_replay_ac_1024/torchrun_logs/none_nj1zgs3g/attempt_0/0/stdout.log
~~~

**第二组本轮 ZBV + MoonEP**

~~~text
/home/cxy/titan/moonep_1f1b_compare_20261115/zbv_moonep/torchrun_logs/none_sqebtafy/attempt_0/0/stdout.log
~~~

**第三组旧 Replayable**

~~~text
/home/cxy/titan/outputs_ascend/kimi_k3_7b_dualpipev_replay_ac_1024/torchrun_logs/none_i21km7ue/attempt_0/0/stdout.log
~~~

**第三组本轮 DualPipeV + MoonEP**

~~~text
/home/cxy/titan/moonep_1f1b_compare_20261115/dualpipev_moonep/torchrun_logs/none_4mued4ls/attempt_0/0/stdout.log
~~~

将相同运行的 attempt_0/0/ 换为 attempt_0/1/ 至 attempt_0/7/ 即可查看其余 rank；stderr.log 位于对应 rank 目录，错误记录存在时还会有 error.json。

原始 MoonEP OOM 的错误日志：

~~~text
/home/cxy/titan/moonep_1f1b_compare_20261115/moonep/torchrun_logs/none_rz5w0jsm/attempt_0/1/stderr.log
~~~

旧参考控制台日志：

~~~text
/home/cxy/titan/outputs_ascend/kimi_k3_7b_zbv_replay_ac_1024_console.log
/home/cxy/titan/outputs_ascend/kimi_k3_7b_dualpipev_replay_ac_1024_console.log
~~~

ZBV 还存在用户指定的根目录副本 /home/cxy/titan/kimi_k3_7b_zbv_replay_ac_1024_console.log。

### 8.3 常用查看命令

在容器内执行：

~~~bash
exp=/home/cxy/titan/moonep_1f1b_compare_20261115
grep -a "step:" "$exp/moonep_expandable/torchrun_logs/none_y59xzog1/attempt_0/0/stdout.log"
grep -a "step:" "$exp/zbv_moonep/torchrun_logs/none_sqebtafy/attempt_0/0/stdout.log"
grep -a "step:" "$exp/dualpipev_moonep/torchrun_logs/none_4mued4ls/attempt_0/0/stdout.log"
grep -aE "ActivationRematConfig|Save patterns|recompute patterns" "$exp/zbv_moonep_console.log"
grep -aE "out of memory|aclshmem_finalize" "$exp/moonep/torchrun_logs/none_rz5w0jsm/attempt_0/1/stderr.log"
tail -n 40 "$exp/vshape-controller.log"
cat "$exp/baseline_expandable.exit"
cat "$exp/moonep_expandable.exit"
cat "$exp/zbv_moonep.exit"
cat "$exp/dualpipev_moonep.exit"
/home/cxy/miniconda3/envs/torch215/bin/python "$exp/analyze_results.py"
~~~

上述四个成功运行的 .exit 均为 0。原始 moonep.exit 为 1，comparison.exit 因该失败为非零；最终配对控制器 expandable-comparison.exit、V 型控制器 vshape.exit 均为 0。

完整精度结构化事件在各输出目录 structured_logs/training.global_rank_0.jsonl 至 training.global_rank_7.jsonl。汇总为实验根目录 results.json，版本和构建哈希在 experiment-manifest.json。

## 9. 复现入口与待验证项

实验根目录 /home/cxy/titan/moonep_1f1b_compare_20261115 内：

| 文件 | 作用 |
| --- | --- |
| comparison_recipe.py | baseline、moonep、zbv_moonep、dualpipev_moonep 四个配置函数 |
| run.sh | torch215 / Ascend 初始化及 torchrun，原始分配器 |
| run-expandable.sh | 同入口，双方设置 expandable_segments:True |
| run-comparison.sh / controller.log | 第一组原始尝试及退出记录 |
| run-expandable-comparison.sh / expandable-controller.log | 第一组配对复测及退出记录 |
| run-vshape.sh / vshape-controller.log | ZBV / DualPipeV 顺序验证及退出记录 |
| analyze_results.py / results.json | 从所有 rank 结构化事件重算表格 |
| build-extension.sh / build.log | MoonEP binding 构建记录 |

第一组原始配方在 /home/cxy/titan/kimi_k3_pp_config.py 的 kimi_k3_7b_npu_1f1b_ac 函数。控制器记录了完整环境参数。脚本注释和打印横幅继承历史调度描述，不能以横幅里的 stages/rank 或标题判断实际 schedule；应以配置函数、解析后配置和 stage 初始化日志为准。

本轮未修改 TorchTitan-Ascend 生产代码。待后续验证：V 型调度 Full 重计算及实际回放覆盖率；相同初态/输入下 loss、grad_norm 和梯度一致性；更大 token 预算；真实 950DT 峰值及 event/profiler 分析；重复测量、完整 HBM 占用和长期收敛。现有结果不构成这些能力的支持承诺。

## 10. 源码与构建指纹

| 文件 | SHA256 |
| --- | --- |
| /home/cxy/titan/moonep_1f1b_compare_20261115/comparison_recipe.py | 369d9e296a50f20e625fc46b33402314cfe37c418560d4a7fa56972f1dbf8663 |
| /home/cxy/titan/moonep_1f1b_compare_20261115/run.sh | 29ddb854f55e01e102264849365ee20b2eb647973685b646bf6875c2d665c56c |
| /home/cxy/titan/moonep_1f1b_compare_20261115/run-expandable.sh | ef64cf2d09f579c83ca625119b7c104e52d657d4f42082df9b1af548f4004f1f |
| /home/cxy/titan/kimi_k3_pp_config.py | c14031350659929972f9139ef23c5443902c634727543e8b72eff5ec70b4987e |
| /home/cxy/titan/moonep_1f1b_compare_20261115/MoonEP/npu_patch/_C.cpython-312-aarch64-linux-gnu.so | a1737427c104c1cbfbc7a878c97b25394963eb6e5e3375c74b44d119da404994 |
| /home/cxy/titan/moonep_1f1b_compare_20261115/MoonEP/npu_patch/lib/libascend_moonep_kernels.so | 39c2fa04e372396221f6e9c7fe8645418752f830045a2acf0cd8275a45b8b9ee |
