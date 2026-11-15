# Kimi K3 7B 八机 64 卡 NPU 训练集群迁移与配置跑通报告

整理日期：2026-11-15
覆盖范围：把单机/双机环境迁移到 177.11.21.1 ~ 177.11.28.1 八台 8 卡 Ascend950DT 服务器，恢复 triton-ascend 编译路径，跑通 64 卡（dp_shard 32 × PP 2，EP 4）的 demo 训练，并评估 `kimi_k3_7b_npu_1f1b_ac_8node`（7.47B 模型、32768 tokens × 8 mbs × 10 步）的可行性。

证据边界：本文所有结论来自 2026-11-15 当天的实际运行日志与进程/设备现场检查。demo 配置（debug 模型、2048 tokens × 2 mbs × 2 步）已完整跑通；正式 10 步任务截至本文整理时**尚未启动**（用户要求先让出机器），其可行性为基于 2 机参考跑与 64 卡 demo 的推断，文中单独标注。

## 1. 结论摘要

| 事项 | 结果 | 证据 |
| --- | --- | --- |
| 8 台服务器的容器与代码迁移 | 完成，8 台容器 `cxy_pta` 均可用 | 各节点 `npu-smi` 8 卡在线，容器内 conda `torch215` 可用 |
| triton-ascend（NPU Inductor 编译后端） | 补齐，8 台全部生效 | 8 台运行 `check_triton.py` 均能注册 7 项 NPU backend feature |
| 64 卡 HCCL 建链 | 通过 | 64 rank 全部进入训练主流程 |
| 64 卡编译 + 前反向 + step 循环 | 通过 | 8 台全部打印 `step: 1` / `step: 2` 与 `[DONE]`，正常退出 |
| demo 训练指标 | step 1 → 2，末级 stage loss 8.14445 → 7.96801 | `/home/cxy/titan/outputs_ascend/k3_dbg8_clean` |
| 资源回收 | 干净 | 8 台 `torchtitan/torchrun` 进程数为 0，HBM 回到基线，8 卡空闲 |
| `kimi_k3_7b_npu_1f1b_ac_8node`（10 步） | 未运行，判断为"可跑通，但需先处理 node2 磁盘" | 见第 6 节 |

调试过程中定位并解决了 3 个阻断问题（NPU Inductor 后端缺失、64 卡 HCCL 建链失败、编译后 PP 卡死）以及 1 个由密集重启引发的衍生故障（Gloo 连接崩溃）。其中"编译后 PP 卡死"的根因是**重启残留状态**而非 64 卡规模本身，这一点对后续所有多机实验都适用。

## 2. 环境与集群

### 2.1 硬件与软件

| 项目 | 规格 |
| --- | --- |
| 节点 | 8 台：177.11.21.1 ~ 177.11.28.1（同一局域网，`enp35s0f2` 为业务网卡，177.11.x.1/18） |
| NPU | 每台 8 × Ascend950DT，98304 MB HBM/卡（8 卡实测 HBM 条目均为 `/ 98304`） |
| 宿主机 | openEuler 24.03，驱动 25.1.rc3，Docker 18.09.0 |
| 容器 | `cxy_pta`（由 177.45.25.1 的容器 `docker commit` 后流式迁移，镜像 `cxy_pta_migrate:20261115`） |
| CANN | 容器内 9.2.0 |
| PyTorch | 2.15.0+cpu（内部构建），torch_npu 2.15 |
| conda | `/home/cxy/miniconda3`，环境 `torch215` |
| 代码 | `/home/cxy/titan/torchtitan`（TorchTitan 0.4.0）+ `torchtitan-ascend` |

容器为 privileged + host network/IPC，挂载 11 个设备节点（davinci0-7、davinci_manager、hisi_hdc、hisi_soc_cache_mgmt）与 11 个宿主路径（`/home`、`/data`、`/mnt/share`、`/dev/shm`、`/usr/local/Ascend/driver` 等）。**关键点：`/home` 是宿主绑定挂载，代码与 conda 环境不在镜像里**，因此迁移必须单独搬运 `/home/cxy`（conda 12 GB + titan 3.2 GB）。

### 2.2 triton-ascend：不在镜像里的宿主机依赖（本次最关键发现）

torch_npu 的 Inductor NPU 后端（`TORCHINDUCTOR_NPU_BACKEND=triton_experimental`）依赖 triton-ascend，而它是**以 editable 方式安装**的：

- `site-packages/__editable__.triton_ascend-3.6.0+git97e8a2be.pth`
- `site-packages/__editable___triton_ascend_3_6_0_git97e8a2be_finder.py`
  - `MAPPING = {'triton': '/home/c30061108/workspace/deepep/triton-ascend/python/triton'}`

这个路径位于宿主机的 `/home/c30061108` 下（`/home` 是绑定挂载），**不在 docker 镜像里**。只迁移 `/home/cxy` 时，8 台上 `import triton` 都会失败，进而导致首次训练在编译阶段就报 `no scheduling registered for device npu`。

修复方法：把 `triton-ascend` 的 `python/`（约 452 MB）与 `third_party/`（约 105 MB）复制到 8 台机器的**同一个绝对路径** `/home/c30061108/workspace/deepep/triton-ascend`。

- `python/triton/backends/{amd,ascend,nvidia}`、`python/triton/{language,tools}/extra/*` 都是**绝对路径符号链接**指向 `third_party/`，因此两个目录必须一起复制，只复制 `python/` 会报 `ModuleNotFoundError: No module named 'triton.backends.amd'`。
- `build/`（3.3 GB）与 `dist/`（138 MB）不需要（无 RPATH 依赖，`ldd` 无缺失项），跳过可节省 3.4 GB/台。
- 分发方式：在 177.11.21.1 上 `tar -C $SRC -cf - python third_party | zstd -3 -T0 | ssh root@$ip "zstd -d | tar -C $PARENT/triton-ascend -xf -"` 逐台推送；磁盘不足 1.5 TB KB 时跳过。

验证脚本 `/home/cxy/titan/check_triton.py`：

```python
import triton
print("triton:", triton.__file__, triton.__version__)
import torch, torch_npu
import torch_npu._inductor
from torch._inductor.codegen.common import get_backend_features
print("npu backend features:", [str(f) for f in get_backend_features("npu")])
```

8 台输出一致：

```
triton: /home/c30061108/workspace/deepep/triton-ascend/python/triton/__init__.py 3.6.0
npu backend features: ['BackendFeature.BUCKETIZE', 'BackendFeature.INPLACE_BUFFERS',
 'BackendFeature.MASKED_SCATTER_WITH_INDEX', 'BackendFeature.SCAN', 'BackendFeature.SORT',
 'BackendFeature.TRITON_TEMPLATES', 'BackendFeature.TUPLE_REDUCTION']
```

## 3. 并行配置

### 3.1 拓扑

world_size = 64 = dp_shard(32) × pp(2)，EP 4 从 dense dp_shard 组中划分，edp_shard = 32 / 4 = 8。

| 项 | 8 机配置 | 说明 |
| --- | --- | --- |
| pipeline_parallel_degree | 2 | stage 0 = rank 0-31（node 0-3），stage 1 = rank 32-63（node 4-7） |
| data_parallel_shard_degree | 32 | 稠密参数 FSDP 组跨 4 台 |
| expert_parallel_degree | 4 | 32 个专家按 4 路切分 |
| edp_shard（推导） | 8 | 每 rank 持有 4/32 个专家，专家侧 FSDP 组 8 rank |
| tensor/context parallel | 1 / 1 | |
| schedule | 1F1B | `num_pp_microbatches = K3_MBS` |
| activation remat | FullActivationRemat | `config.model.local_compile_regions = []` |

### 3.2 与 2 机参考配置的差异

`kimi_k3_7b_npu_1f1b_ac_2node`（177.45.25.1 上已跑满 10 步）与 `kimi_k3_7b_npu_1f1b_ac_8node` 逐字段对比，**唯一差异是 `data_parallel_shard_degree` 8 → 32**（edp 2 → 8）。其余完全一致：32768 tokens/mb/DP rank、8 mbs、1F1B、FullActivationRemat、`local_compile_regions=[]`、unpacked 数据路径。

这意味着 8 机任务在"模型 + token 预算 + schedule"上是 2 机参考跑的直接放大版，变化只在 FSDP/EP 组规模与跨机通信域。

## 4. 调试过程与根因

| # | 现象 | 根因 | 处理 |
| --- | --- | --- | --- |
| 1 | 编译阶段 `InductorError: no scheduling registered for device npu` | triton-ascend 是 editable 安装，指向宿主机路径 `/home/c30061108/...`，未随容器迁移 | 复制 `python/` + `third_party/` 到 8 台同一绝对路径，验证 backend feature 注册 |
| 2 | 64 卡启动 `EI0015 hcclCommInitRootInfoConfig ... socket closed during recv` | 同机房另一个任务（`titan040_baseline`）占用 HCCL 端口，非 64 卡规模问题 | 等对方退出后重启，64 rank 建链一次通过 |
| 3 | 编译完成后卡死：stage 0 全部空闲、stage 1 报 `HcclBatchSendRecv dispatch timeout` | `pkill -9` 后数秒内重启，HCCL/Gloo 残留状态未释放 | 全集群杀干净 → 等 20 s → 确认 0 进程 → 换新端口 + 新输出目录，一次通过 |
| 4 | 密集重启后启动即崩：`gloo pair.cc:545 Read error ... Connection reset by peer` 级联 | 同 #3，某个 rank 先退出后 Gloo 连接被 reset；torchtitan 把 `TORCH_NCCL_ASYNC_ERROR_HANDLING` 覆盖为 3，单 rank 出错会 SIGTERM 整个作业 | 同 #3（清理等待） |

### 4.1 问题一：NPU Inductor 后端缺失

报错点：`torchtitan/models/common/vision_encoder.py` 的 `create_block_diagonal_mask()`（约 106-135 行）调用编译版 `create_block_mask`，经 `torchtitan/models/kimi_k2_7/vision_encoder.py:447` ← `torchtitan/models/kimi_k3/model.py:417 _prepare_multimodal_embeds()` ← `model.py:468 forward()` 触发，落在 `_initialize_stage` / `_forward_metadata_inference` 阶段。

修复后 64 卡上 `triton_te_flex_attention`、`triton_unk_fused_flex_attention_0` 等 kernel 正常编译（11-15 14:17:41 ~ 14:17:47 完成）。

### 4.2 问题二：64 卡 HCCL EI0015 不是规模问题

三次尝试（13:24 / 13:36 / 13:44）都在 `hcclCommInitRootInfoConfig` 阶段失败：rank 0 从未报错，rank 1-3 在 0.6 ms 内连续死亡。同期 8 台机器上有一个外来的 `titan040_baseline` 作业占用 HCCL 端口，直到约 13:47 退出。对方退出后同样的 64 rank 建链一次成功。

结论：**看到 EI0015 先确认是否有同机/同网段的其它作业占端口，再怀疑规模**。

### 4.3 问题三：编译完成后的 PP 卡死

首次 64 卡完整启动在 14:17 编译完成后卡住：

- stage 0（node 0-3）8 个 worker 主线程在 `hrtimer_nanosleep`，NPU 利用率 0%，HBM 约 8.2 GB/卡 —— 没有任何待完成的 HCCL work；
- stage 1（rank 32）HCCL watchdog 报 `Process group work UNKNOWN, seq_num 3 dispatch timeout ... the current working operator name is HcclBatchSendRecv` —— 只发出过 3 个集合通信，说明卡在**第一次 PP 的 batch send/recv**。

该次运行是在上一轮作业 `pkill -9` 后约 1 分钟启动的。随后 14:38 再次重启（kill 后 5 s）直接在建链阶段以 Gloo 连接崩溃退出（问题四），说明重启时的残留状态会以不同形式表现出来。

最终采用"干净重启"后一次通过，判定的根因是**上一轮进程被 SIGKILL 后 HCCL/Gloo 的 socket、端口、共享内存未完全释放**，与 64 卡本身无关（同样的 mesh 与 schedule 在干净环境下 8 分钟内跑完 2 步）。

## 5. 验证结果（8 机 64 卡 demo）

运行配置：`kimi_k3_debugmodel_npu_8node_demo`，debug 模型，2048 tokens × 2 mbs × 2 步，mesh 与正式任务完全相同（dp_shard 32 / EP 4 / PP 2）。

| 节点 | 角色 | 首次 step 时间 | step 1 / 2 loss | 退出 |
| --- | --- | --- | --- | --- |
| node0 (177.11.21.1) | stage 0 | 14:55:10 | -32.00000 / -32.00000（占位值） | `[DONE]` |
| node1 (177.11.22.1) | stage 0 | 14:54:51 | -32.00000 / -32.00000（占位值） | `[DONE]` |
| node2 (177.11.23.1) | stage 0 | 14:54:52 | -32.00000 / -32.00000（占位值） | `[DONE]` |
| node3 (177.11.24.1) | stage 0 | 14:54:51 | -32.00000 / -32.00000（占位值） | `[DONE]` |
| node4 (177.11.25.1) | stage 1 | 14:55:30 | 8.14445 / 7.96801 | `[DONE]` |
| node5 (177.11.26.1) | stage 1 | 14:55:19 | 8.14445 / 7.96801 | `[DONE]` |
| node6 (177.11.27.1) | stage 1 | 14:55:28 | 8.14445 / 7.96801 | `[DONE]` |
| node7 (177.11.28.1) | stage 1 | 14:55:03 | 8.14445 / 7.96801 | `[DONE]` |

- 启动 14:47:12，编译约 7.5 分钟，2 步训练后各节点正常退出并打印 `[DONE]`。
- 只有末级 stage 计算 loss；stage 0 打印的 `-32.00000` 是占位值，不代表训练指标。
- 训练结束后现场检查：8 台 `torchtitan/torchrun` 进程数 0，8 卡全部回到基线 HBM。
- 输出目录：`/home/cxy/titan/outputs_ascend/k3_dbg8_clean`（含 `torchrun_logs/`）。

## 6. `kimi_k3_7b_npu_1f1b_ac_8node`（10 步）可行性判断

### 6.1 显存：比 2 机参考更宽松

- 每 rank 每微批 token 数（32768）、每 stage 层数、PP 调度与 2 机参考完全一致 → **激活显存不变**；
- dp_shard 32 vs 8 → dense 参数与优化器分片小 4 倍；
- edp_shard 8 vs 2 → 专家分片小 4 倍。

2 机参考（dp_shard 8）能放下，8 机不会更紧。64 卡 demo 也已验证 EP=4 / edp_shard=8 的专家组划分可用。

### 6.2 时间估算

2 机参考跑（16 卡，2.1M tokens/步）稳态 **29.7 秒/步**（step 9 → 10，11:15:13.834 → 11:15:43.534）。8 机每步 8.4M tokens（4 倍）配 4 倍卡，线性扩展下仍约 30-60 秒/步，10 步约 5-10 分钟；加上 7B 模型编译（demo 的 debug 模型约 7.5 分钟，7B 预计 10-15 分钟），整体预计 20-25 分钟。

### 6.3 磁盘：node2 是唯一硬风险（跑之前必须处理）

| 节点 | `/` 可用 | 备注 |
| --- | --- | --- |
| node0 | 811 GB | |
| node1 | 55 GB | |
| **node2 (177.11.23.1)** | **6.2 GB，`/` 已 100%** | demo 编译后 inductor cache 已达 2.1 GB |
| node3 | 83 GB | |
| node4 | 143 GB | |
| node5 | 43 GB | |
| node6 | 880 GB | |
| node7 | 459 GB | |

Inductor 缓存目录在容器内 `/tmp/torchinductor_root`（容器 overlay 即宿主机 `/`），demo（debug 模型、2048 tokens）编译后已达 **2.1 GB**。7B 模型、32768-token shape 的 kernel 更多，预计 3-6 GB，node2 的 6.2 GB 余量大概率不够，编译写满根分区会导致整作业被 SIGTERM 拖垮。

处理方案（二选一）：

1. 清理 node2：`/tmp/codex-k3-pp-20261109-n1moej` 占 1.6 GB，另有旧 outputs / 日志可清；
2. 给本次运行重定向缓存：在启动脚本中 `export TORCHINDUCTOR_CACHE_DIR=/mnt/share/<user>/inductor_cache`（`/mnt/share` 为 350 TB NFS）。

### 6.4 尚未验证的点

| 项 | 说明 |
| --- | --- |
| 7B 模型 + 64 卡 组合 | 7B@32768 在 2 机验证过，64 卡 mesh 用 debug 模型验证过，组合本身未直接跑过 |
| MBS=8 @ 64 卡 | MBS=8 在 2 机验证过，MBS=2 在 64 卡验证过；MBS=4 的早期卡死已归因为重启残留 |
| 2 机 smoke2 的 `ERR02001` | 曾在 2 机上出现 `broadcastMasterID` 阶段 `DIST invalid parameter`（懒创建 HCCL comm），后续未复现，怀疑与连续快速重启有关 |
| loss 数值意义 | unpacked 迷你数据集 + 填充，参考跑的 loss 恒为 -8.0，本次为 8.14 → 7.97，均属连通性/吞吐验证，不是收敛验证 |

## 7. 运行手册

### 7.1 启动（每台执行，node_rank = 0..7）

```bash
cd /home/cxy/titan
CONFIG=kimi_k3_7b_npu_1f1b_ac_8node \
OUT=/home/cxy/titan/outputs_ascend/kimi_k3_7b_1f1b_ac_8node \
K3_TOKENS=32768 K3_MBS=8 K3_STEPS=10 \
MASTER_PORT=29500 LOG_RANK=0,32 \
bash run_kimi_k3_7b_pp_8node.sh <node_rank>
```

- 8 台可同时启动，节点间会自动重试 rendezvous；
- `K3_TOKENS` / `K3_MBS` / `K3_STEPS` 由配置工厂读取，分别控制每 DP rank 每微批 token 数、微批数与步数；
- `LOG_RANK` 控制 titan 日志打印的全局 rank（stage 1 用 32 或 40 观察）；`--local-ranks-filter` 只控制 torchrun tee 哪些本地 rank。

### 7.2 干净重启检查单（本轮最重要的经验）

1. 8 台全部 `docker exec cxy_pta pkill -9 -f torchtitan_ascend` 与 `pkill -9 -f torchrun`；
2. **等待至少 20 秒**；
3. 确认 8 台进程数为 0、`npu-smi info` 无残留进程；
4. 换一个新的 `MASTER_PORT` 与新的输出目录；
5. 再启动。

违反第 2-4 步会以两种形式失败：建链阶段 Gloo `Connection reset by peer` 级联，或编译完成后 stage 1 `HcclBatchSendRecv dispatch timeout`。

### 7.3 关键环境变量（启动脚本已内置）

| 变量 | 值 | 作用 |
| --- | --- | --- |
| `HCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` | `enp35s0f2` | 跨机通信绑定业务网卡（容器内无 `ip` 命令，脚本回退默认值） |
| `HCCL_IF_IP` | 各节点实际 IP | 由 fcntl ioctl 计算 |
| `HCCL_CONNECT_TIMEOUT` / `HCCL_EXEC_TIMEOUT` | 1800 / 3600 | 大集群建链与长 step 预留 |
| `TORCHINDUCTOR_NPU_BACKEND` | `triton_experimental` | 走 triton-ascend 编译 |
| `TORCHINDUCTOR_COMPILE_THREADS` / `TORCHNPU_PRECOMPILE_THREADS` | 1 / 1 | 限制每 rank 编译线程数，避免 8 rank 抢 CPU |
| `ASCEND_CUSTOM_OPP_PATH` | `fla_npu_transformer` | 融合算子 vendor 路径，由 `find_spec("fla_npu")` 推导 |

## 8. 日志与结果路径

### 8.1 路径总表

| 内容 | 路径 | 说明 |
| --- | --- | --- |
| 每节点 launcher 日志 | `/home/cxy/titan/launch_8node_dbg_rank{R}.log` | node_rank R 对应 `177.11.2(R+1).1`（R=0 → 177.11.21.1）。启动脚本的 stdout+stderr 全部落在这里，**最先看这个** |
| 训练输出根目录（demo） | `/home/cxy/titan/outputs_ascend/k3_dbg8_clean` | 本次成功的 64 卡 demo |
| 训练输出根目录（正式任务） | `/home/cxy/titan/outputs_ascend/kimi_k3_7b_1f1b_ac_8node` | `run_kimi_k3_7b_pp_8node.sh` 的默认 OUT |
| torchrun 逐 rank 日志 | `${OUT}/torchrun_logs/<run_id>/attempt_0/<local_rank>/{stdout.log,stderr.log}` | 每节点 8 份（local_rank 0-7）。完整 Python 侧日志，含 traceback；失败时同目录还会生成 `error.json` |
| 结构化指标日志 | `${OUT}/structured_logs/training.global_rank_<R>.<时间戳>-<随机串>.jsonl` | 每节点每 local_rank 一份 JSONL，记录 stepper/事件；高精度指标从这里取 |
| 通信 trace | `${OUT}/comm_traces/` | 仅在开启通信 trace 时非空 |
| 参考 2 机跑（已完成 10 步） | `177.45.25.1:/home/cxy/titan/launch_2node_unpacked_rank0.log` | 32768 tokens × 8 mbs，稳态 29.7 秒/步 |
| 历史尝试（失败现场） | `/home/cxy/titan/outputs_ascend/kimi_k3_debugmodel_8node_demo`、`..._dbg` | 早期 demo 与 MBS=4 卡死那次，`error.json` 保留在各自 `torchrun_logs` 下 |

说明：

- 本次配置未开启 TensorBoard 与 checkpoint 导出，因此 OUT 下没有 `tb/`、`checkpoints/` 目录；需要全精度 loss / grad_norm 对比时再按 `scripts/loss_compare.py` 的方式开启。
- stdout 里的 loss/grad_norm 只保留约 5 位有效数字，严格数值对比不能用它。
- `LOG_RANK` 只控制 **titan logger 在哪些全局 rank 打印**（默认 `0`），`torchrun --local-ranks-filter` 只控制 **tee 哪些本地 rank**。要让 stage 1 也有 titan 日志，设 `LOG_RANK=0,32`（或 40）。

### 8.2 常用查看命令

```bash
# 1) 一眼看进度：8 台各自的 launcher 日志（在 177.11.21.1 上对每台执行，或跳板机逐台 ssh）
grep -aE "step:|\[DONE\]|Error|Traceback|E[0-9]{5}" /home/cxy/titan/launch_8node_dbg_rank*.log | tail -20

# 2) 跟某一台的最新输出（node_rank=2 → 177.11.23.1）
tail -f /home/cxy/titan/launch_8node_dbg_rank2.log

# 3) 看某个 local rank 的完整 Python 日志（含 traceback）
OUT=/home/cxy/titan/outputs_ascend/k3_dbg8_clean
tail -50 ${OUT}/torchrun_logs/*/attempt_0/0/stderr.log

# 4) 全集群扫错：每台每 rank 的 error.json
for f in ${OUT}/torchrun_logs/*/attempt_0/*/error.json; do echo "== $f"; python3 -c \
  "import json,sys; d=json.load(open('$f')); print(d.get('message',{}).get('message','')[:300])"; done

# 5) 每个 rank 跑了多少步、最后一步是什么
grep -c "step:" ${OUT}/torchrun_logs/*/attempt_0/0/stdout.log
grep -h "step:" ${OUT}/torchrun_logs/*/attempt_0/0/stdout.log | tail -2
```

`structured_logs/*.jsonl` 记录的是时间线事件（`log_type_name` 如 `torch_distributed_teardown_end`、`event_name` 如 `global_valid_tokens`），**不含 loss 指标**，用于分析各阶段耗时（每条带 `delta_ms`）；训练指标还是看 `stdout.log` 或 TensorBoard。

（跨机执行时通过跳板机 177.45.25.1 → 177.11.21.1 → 22-28 逐层 ssh，22-28 只能从 21 二次跳转。）

## 附录 A：8 机配置工厂

`/home/cxy/titan/kimi_k3_pp_config.py` 中新增的两个工厂（与 `kimi_k3_7b_npu_1f1b_ac_2node` 的差异仅 `data_parallel_shard_degree`）：

```python
def kimi_k3_7b_npu_1f1b_ac_8node() -> Trainer.Config:
    """8 nodes x 8 NPUs: DP-shard 32 / EP 4 / PP 2, 7.47B model, 1F1B + full AC.

    world_size 64 = dp_shard(32) * pp(2). EP is carved out of the dense
    dp_shard region, so edp_shard = 32 / 4 = 8: each rank holds 4 of the 32
    experts with FSDP sharding over 8 ranks. Pipeline stage 0 covers ranks
    0-31 (nodes 0-3), stage 1 covers ranks 32-63 (nodes 4-7).

      K3_TOKENS  token slots per micro-batch per DP rank (default 32768)
      K3_MBS     pipeline micro-batches per step (default 8)
      K3_STEPS   training steps (default 10)
    """
    num_tokens = int(os.environ.get("K3_TOKENS", "32768"))
    num_microbatches = int(os.environ.get("K3_MBS", "8"))
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=1,
        data_parallel_shard_degree=32,
        context_parallel_degree=1,
        tensor_parallel_degree=1,
        expert_parallel_degree=4,
        pipeline_parallel_degree=2,
        pipeline_parallel_schedule="1F1B",
        num_pp_microbatches=num_microbatches,
    )
    config = kimi_k3_7b_npu(parallelism=parallelism)
    config.activation_remat = FullActivationRematConfig()
    config.model.local_compile_regions = []
    _use_unpacked_data(config)
    config.training.num_tokens_per_microbatch_per_dp_rank = num_tokens
    config.training.steps = int(os.environ.get("K3_STEPS", "10"))
    return config


def kimi_k3_debugmodel_npu_8node_demo() -> Trainer.Config:
    """8 nodes x 8 NPUs connectivity demo: debug model, same mesh as the real run.

    world_size 64 = dp_shard(32) * pp(2), EP 4 carved out of dp_shard
    (edp_shard = 8). Small token budget so the 64-rank bring-up, HCCL
    handshake and one backward pass are exercised quickly.

      K3_TOKENS  token slots per micro-batch per DP rank (default 2048)
      K3_MBS     pipeline micro-batches per step (default 4)
      K3_STEPS   training steps (default 3)
    """
    num_tokens = int(os.environ.get("K3_TOKENS", "2048"))
    num_microbatches = int(os.environ.get("K3_MBS", "4"))
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=1,
        data_parallel_shard_degree=32,
        context_parallel_degree=1,
        tensor_parallel_degree=1,
        expert_parallel_degree=4,
        pipeline_parallel_degree=2,
        pipeline_parallel_schedule="1F1B",
        num_pp_microbatches=num_microbatches,
    )
    config = kimi_k3_debugmodel_npu(parallelism=parallelism)
    config.activation_remat = FullActivationRematConfig()
    config.model.local_compile_regions = []
    _use_unpacked_data(config)
    config.training.num_tokens_per_microbatch_per_dp_rank = num_tokens
    config.training.steps = int(os.environ.get("K3_STEPS", "3"))
    return config
```

## 附录 B：启动脚本 `run_kimi_k3_7b_pp_8node.sh`

```bash
#!/usr/bin/bash
# Kimi K3 7B, 8 nodes x 8 NPUs (64 ranks), 1F1B + full activation remat.
# Run on ALL nodes; start node 0 first (nodes 1-7 may start at the same time,
# they retry the rendezvous).
#   bash run_kimi_k3_7b_pp_8node.sh 0   # on 177.11.21.1
#   bash run_kimi_k3_7b_pp_8node.sh 3   # on 177.11.24.1
set -e

NODE_RANK=${1:-${NODE_RANK:-0}}
NNODES=${NNODES:-8}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-177.11.21.1}
MASTER_PORT=${MASTER_PORT:-29500}
# The traffic NIC is enp35s0f2 on all 8 hosts (177.11.x.1/18). Auto-detect
# only when `ip` exists: the training container does not ship iproute2.
if [ -z "${IFNAME:-}" ] && command -v ip >/dev/null 2>&1; then
    IFNAME=$(ip -o -4 addr show | awk '$4 ~ /^177\.11\./ {print $2; exit}')
    IFNAME=${IFNAME%%@*}
fi
IFNAME=${IFNAME:-enp35s0f2}
CONFIG=${CONFIG:-kimi_k3_7b_npu_1f1b_ac_8node}
OUT=${OUT:-/home/cxy/titan/outputs_ascend/kimi_k3_7b_1f1b_ac_8node}
LOCAL_RANKS=${LOCAL_RANKS:-0}
export LOG_RANK=${LOG_RANK:-0}
REPO=/home/cxy/titan/torchtitan

source /home/cxy/miniconda3/etc/profile.d/conda.sh
conda activate torch215
source /usr/local/Ascend/ascend-toolkit/set_env.sh

export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=3600
unset PYTORCH_NPU_ALLOC_CONF
unset PET_LOCAL_ADDR                      # multi-node: loopback breaks HCCL NIC selection
export PYTHONPATH=/home/cxy/titan:${PYTHONPATH:-}
export TORCHINDUCTOR_NPU_BACKEND=triton_experimental
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHNPU_PRECOMPILE_THREADS=1

# Cross-node HCCL/Gloo: bind the 177.11.x host NIC.
export HCCL_SOCKET_IFNAME=${IFNAME}
export GLOO_SOCKET_IFNAME=${IFNAME}
export HCCL_IF_IP=$(python - "$IFNAME" <<'PY'
import fcntl, socket, struct, sys
name = sys.argv[1][:15].encode()
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print(socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name))[20:24]))
PY
)

FLA_NPU_OPP=$(python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
print(Path(find_spec("fla_npu").origin).parent / "opp/vendors/fla_npu_transformer")
PY
)
export ASCEND_CUSTOM_OPP_PATH="$FLA_NPU_OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

mkdir -p "${OUT}"
cd "${REPO}"

torchrun \
    --nnodes=${NNODES} \
    --nproc_per_node=${NPROC_PER_NODE} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    --local-ranks-filter ${LOCAL_RANKS} \
    --role rank \
    --tee 3 \
    --log_dir "${OUT}/torchrun_logs" \
    -m torchtitan_ascend.train \
    --module kimi_k3_pp_config \
    --config ${CONFIG} \
    --output-dir "${OUT}"

echo "[DONE] Output saved to: ${OUT}"
```

## 附录 C：现场排查常用命令

完整日志路径见第 8 节，这里只列进程/设备现场排查：

```bash
# 容器内进程与 NPU 占用
docker exec cxy_pta ps -eo pid,etimes,pcpu,comm --sort=-pcpu | head
npu-smi info | grep -E "/ 98304"

# 编译是否在进行（bishengir-compile 占 CPU 说明还在编译）
docker exec cxy_pta ps -eo comm | grep -c bishengir

# 进程卡在哪个内核栈（注意必须在容器 PID 命名空间内读 /proc）
docker exec cxy_pta cat /proc/<pid>/stack
```
