# HCCL Coalescing 设备选择修复 用例转测报告

| 项目 | 内容 |
| --- | --- |
| 报告日期 | 2026-11-10（2026-11-11 更新：用例收敛为最小覆盖，并在服务器复跑） |
| 分支 / 基线 | `startCoalescing_device_2.10`，HEAD `597dee6fd4`（单一 squash 提交，基于 `e359c57fc4`）；工作区另含未提交的最小用例集调整 |
| 被测改动 | 仅 `startCoalescing()` 使用实际本地设备（C++ `+4/−2`）；v1.1 空区域配对与 v1.2 `collective()` 登记均已回退并合入该提交。2026-11-11 已在服务器基于 v1.1 构建复跑最小用例（非空路径与当前最小修复一致），连续两次 2/2 通过 |
| 用例文件 | `test/distributed/test_hccl_coalescing_device.py`（sha256 `c5d43c9b8a8e3f067097b7a2820d70124840cf04d160885ea099a73a0db7cd64`） |
| 用例规模 | 115 行，2 个 test 方法：`test_reversed_mapping`（P2P + AllReduce）、`test_bound_overrides_current`（P2P），全部默认执行，无诊断门控 |
| 工作区净 diff | `+119/−2`（C++ `+4/−2`，用例 `+115`），相对基线 `e359c57fc4` |
| 辅助脚本 | `test/distributed/hccl_coalescing_device_multinode.py`、`test/distributed/hccl_coalescing_device_singlehost.py`（本地手工脚本，不在转测用例内） |
| 结论 | 设备选择修复（反序映射 P2P/AllReduce + 绑定设备优先）可转测；最小用例 2026-11-11 服务器连续两次 2/2 通过；空区域配对与多 peer 环形为已知限制，已移出转测用例；精确最小构建仍需转测 CI 重编确认 |

## 1. 转测范围与结论

本次转测覆盖：

- **反序映射**：`test_reversed_mapping`，2 进程，`mapping=(1,0)`，覆盖 `startCoalescing()` 的 `current_device()` 分支；同一次 spawn 内执行 P2P 与 AllReduce。
- **绑定设备优先**：`test_bound_overrides_current`，2 进程，`bind=True` 且 current device 切到下一张卡，覆盖 `getBoundDeviceId()` 分支。

不在本次转测范围：

- 标准/非连续/后部卡映射矩阵、子组用例：属于扩展覆盖，按最小覆盖收敛，未纳入用例文件。
- 空区域 Start/End 配对：已知限制，原 `test_empty` 已从用例文件移除（v1.1 曾修复并实测通过，当前最小修复不含该逻辑）。
- 多 peer 合并 P2P 环形：已知限制，原 `test_ring_reproducers` 已从用例文件移除。
- 通用 `collective()` 的 broadcast 专项：生产代码改动不在最终方案内。
- 真实双机 32 卡、跨机 AllReduce：未执行；辅助脚本只做单机 P2P 缩比/双机 P2P。

## 2. 测试环境与构建

| 项目 | 内容 |
| --- | --- |
| 硬件 | 单机 8 × Ascend950DT_9582 |
| CANN | 9.2.0（`/usr/local/Ascend/ascend-toolkit/set_env.sh`；`/usr/local/Ascend/cann -> cann-9.2.0`） |
| Python / Torch | conda 环境 `torch210`；`torch 2.10.0+cpu` / `torch211` / `torch212` / `torch215` |
| 代码路径 | `/home/cxy/pta/pytorch_cxy` |
| 被测构建 | 2026-11-11 复跑使用服务器 `build/packages`：`torch_npu 2.10.0.post7+git3f8813b`，`libtorch_npu.so` SHA256 `e092852da05f5a4757bfd098fba7f0b096b6b3ae586460292d8a65764e7ecfbe`（2026-11-10 09:22 构建，与 `build/packages_v11_saved` 逐字节一致）。服务器工作区 C++ 为 v1.1（起始设备修复 + 空区域配对），非空 P2P/AllReduce 路径与当前最小修复一致；精确最小 3 行构建尚未重编 |
| 用例文件校验 | 服务器与本地一致：115 行，sha256 `c5d43c9b8a8e3f067097b7a2820d70124840cf04d160885ea099a73a0db7cd64`；旧版 234 行用例备份于 `/home/cxy/pta/.hccl-fix-sync/test_hccl_coalescing_device.py.v11-server.bak` |

环境准备与构建：

```bash
source /home/cxy/miniconda3/etc/profile.d/conda.sh
conda activate torch210
source /usr/local/Ascend/ascend-toolkit/set_env.sh

export REPO=/home/cxy/pta/pytorch_cxy
cd "$REPO"
DISABLE_INSTALL_TORCHAIR=1 MAX_JOBS=96 python setup.py build
export PYTHONPATH="$REPO/build/packages:$PYTHONPATH"
export TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 ASCEND_LAUNCH_BLOCKING=0
export HCCL_NPU_SOCKET_PORT_RANGE=30000,31000
```

## 3. 用例清单

当前文件 115 行，共 2 个 test 方法，全部默认执行。`test_reversed_mapping` 通过 `OPS` 执行 `p2p`、`allreduce`；`test_bound_overrides_current` 只执行 `p2p`。

| 编号 | 用例 | 进程 / 卡数要求 | 映射 / 条件 | 覆盖算子 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | `test_reversed_mapping` | 2 进程 / ≥2 卡 | `mapping=(1,0)` 反序 | p2p / allreduce | 通过（2026-11-11 实测） |
| 2 | `test_bound_overrides_current` | 2 进程 / ≥2 卡 | `mapping=(1,0)`，`bind=True`，current 切到下一张卡 | p2p | 通过（2026-11-11 实测） |

> 本次最小用例集已于 2026-11-11 在服务器复跑，2 个方法全部通过（详见第 6 节）。历史完整运行（2026-11-10，v1.1 构建）包含 13 个方法，9 通过、2 跳过、2 失败；其中包含已删除的 broadcast、空区域、环形、子组和多映射用例，仅作追溯。

## 4. P2P 用例怎么跑

### 4.1 运行入口

P2P 有两个入口：

1. **unittest 入口**：`HcomCoalescingDeviceTest._spawn()` 使用 `torch.multiprocessing.spawn` 拉起 2 个 worker，每个 worker 自己 `init_process_group("hccl", ...)`，按 `mapping[local_rank]` 设置设备；反序用例的 mapping 为 `(1,0)`。
2. **torchrun 入口**：文件底部 `_torchrun()` 在检测到 `LOCAL_RANK`（torchrun 会自动设置）或 `HCCL_TEST_TORCHRUN=1` 时启用，按 `--device-offset + LOCAL_RANK` 生成映射，再按 `--reverse` 反转。

单跑反序映射用例（P2P + AllReduce）：

```bash
python test/distributed/test_hccl_coalescing_device.py \
  HcomCoalescingDeviceTest.test_reversed_mapping
```

跑完整文件：

```bash
timeout 600 python test/distributed/test_hccl_coalescing_device.py
```

用 torchrun 指定只跑 P2P、反序映射：

```bash
ASCEND_RT_VISIBLE_DEVICES=2,3 \
TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 ASCEND_LAUNCH_BLOCKING=0 \
PYTHONPATH="$REPO/build/packages:$PYTHONPATH" \
HCCL_NPU_SOCKET_PORT_RANGE=30000,31000 \
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  test/distributed/test_hccl_coalescing_device.py \
  --reverse --operator=p2p --iterations=3
```

常用变体：

| 场景 | 参数 |
| --- | --- |
| 标准映射 | 去掉 `--reverse` |
| 反序映射 | `--reverse`（与 unittest 用例等价） |
| 绑定设备 | 加 `--bind-device` |
| 多卡偏移 | 加 `--device-offset=2` |

绑定设备 + current 切换用例走 unittest 方法：

```bash
# 绑定设备 + current 切换（默认执行）
python test/distributed/test_hccl_coalescing_device.py \
  HcomCoalescingDeviceTest.test_bound_overrides_current
```

### 4.2 P2P 区域内做什么

每个 rank 在 `_coalescing_manager(group=group, device=device, async_ops=True)` 内执行：

```python
dist.isend(tensors[0], dst=ranks[(group_rank + 1) % size], group=group)
dist.irecv(recv, src=ranks[(group_rank - 1) % size], group=group)
```

数据构造：

- `value = iteration * size + group_rank + 1`
- 发送 tensor 全为 `value`
- 接收 tensor 初始化为 `-1`

判定：

- `cm.works` 必须非空（合并 P2P 必须返回分组 Work）；
- 等待所有 Work，`set_device(device)` 后 `npu.synchronize()`；
- 接收值必须等于 `iteration * size + (group_rank - 1) % size + 1`，`rtol=0, atol=0`。

示例：2 rank、iteration 0 时，rank0 发送 1、期望收到 rank1 发送的 2（`(0-1) % 2 + 1 = 2`）；rank1 发送 2、期望收到 rank0 发送的 1（`(1-1) % 2 + 1 = 1`）。

### 4.3 两个用例的区别

- **反序映射**：`test_reversed_mapping`，2 进程 `(1,0)`，验证 `startCoalescing()` 按 `current_device()` 选择实际设备；同一 spawn 内也执行 AllReduce。
- **绑定设备**：`test_bound_overrides_current`，2 进程 `(1,0)`，`bind=True` 且 current 切到下一张卡，验证 `getBoundDeviceId()` 优先于 current device。
- 空区域、环形、子组、多映射矩阵不在本次用例文件内，作为已知限制/扩展覆盖记录在第 7、8 节。

## 5. AllReduce 用例怎么跑

### 5.1 入口

AllReduce 没有独立的 test 方法，它是 `test_reversed_mapping` 的子算子：

```python
OPS = ("p2p", "allreduce")
```

`test_reversed_mapping` 会依次执行 P2P 和 AllReduce。想只跑 AllReduce，用 torchrun 入口：

```bash
ASCEND_RT_VISIBLE_DEVICES=2,3 \
TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 ASCEND_LAUNCH_BLOCKING=0 \
PYTHONPATH="$REPO/build/packages:$PYTHONPATH" \
HCCL_NPU_SOCKET_PORT_RANGE=30000,31000 \
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  test/distributed/test_hccl_coalescing_device.py \
  --operator=allreduce --reverse --iterations=3
```

unittest 方式无法只选 AllReduce；`test_reversed_mapping` 会依次跑 `p2p`、`allreduce`：

```bash
python test/distributed/test_hccl_coalescing_device.py \
  HcomCoalescingDeviceTest.test_reversed_mapping
```

### 5.2 AllReduce 区域内做什么

每个 rank 分配两个 `int32[32]` tensor：

- `value = iteration * size + group_rank + 1`
- tensor i 全为 `value + i`，i = 0, 1

在 `_coalescing_manager` 内对两个 tensor 各调用一次同步 `dist.all_reduce`：

```python
for tensor in tensors:
    dist.all_reduce(tensor, group=group)
```

该路径命中 `_coalescing_manager` 的 Python 快路径，区域结束时调用 `group.allreduce_coalesced()`，由 `_end_coalescing(device)` 返回分组 Work。

判定：等待 `cm.works`，同步设备后逐元素检查，期望值：

```text
size * (iteration * size + i) + size * (size + 1) // 2
```

`rtol=0, atol=0`。

示例：2 rank、iteration 0 时，rank0 两个 tensor 为 `[1, 2]`、rank1 为 `[2, 3]`；AllReduce 后两 rank 都应为 `[3, 5]`。

### 5.3 覆盖说明

- AllReduce 覆盖反序映射 `(1,0)`。
- 只使用 `ReduceOp.SUM` 和同步调用；不覆盖同一区域混用算子、不同 reduce op、异步单算子 Work 语义。
- 子组和空区域不在本次用例范围内。

## 6. 实测结果汇总

### 6.1 最小用例集服务器复跑（2026-11-11）

- 时间：2026-11-11 07:34:54–07:35:51 CST。
- 环境：Ascend950DT ×8 + CANN 9.2.0；conda `torch210`（torch 2.10.0+cpu，torch_npu 2.10.0.post7+git3f8813b）；`build/packages` 构建 SHA256 `e092852d...`；`TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 ASCEND_LAUNCH_BLOCKING=0`。
- 命令：`cd /tmp && python /home/cxy/pta/pytorch_cxy/test/distributed/test_hccl_coalescing_device.py`（避免仓库根目录的源码树遮蔽 `build/packages/torch_npu`，`PYTHONPATH=$REPO/build/packages`）。
- 结果（连续两次运行）：

```text
run1: Ran 2 tests in 50.650s  OK  EXIT_CODE=0
run2: Ran 2 tests in 49.847s  OK  EXIT_CODE=0
```

执行内容：`test_reversed_mapping` 2 次 spawn（p2p、allreduce），`test_bound_overrides_current` 1 次（p2p），共 3 次 spawn，全部通过；两次运行后无残留进程。仅出现 torchair 未编译警告和 watchdog/HCCL 超时提示，无失败断言。

说明：服务器构建为 v1.1（起始设备选择修复 + 空区域配对），其非空 P2P/AllReduce 路径与当前最小 3 行修复一致；最小用例不涉及空区域，因此本次通过结果对当前最小修复有效。精确最小 3 行构建仍需在转测 CI 重编后复跑确认。

### 6.2 历史运行（仅追溯）

历史完整文件运行（2026-11-10，v1.1 构建）：13 个方法中 9 通过、2 跳过、2 失败（含已删除的 broadcast 专项）；该结果包含 v1.1 空区域配对与本次已移除的用例，不再作为当前准入依据。

## 7. A/B 对照与关键结论

### 7.1 设备选择修复（v1.0）

- 环境（2026-11-05）：CANN 9.2.0-beta.2，可见设备 `2,3`，两进程，反序映射 rank0→npu:1、rank1→npu:0。
- 原始代码按 `rank % N` 选到 `[0,1]`；修复后按 `current_device()` 选到 `[1,0]`。
- P2P 原始版在首次通信建域路径报 `HcclGroupEnd: not in a group call`；AllReduce 原始版 GroupEnd 路径异常；修复版 P2P、AllReduce 三轮数值检查均通过。

### 7.2 空区域配对（v1.1 曾修复，v1.3 已回退；用例已移出转测文件）

- 用例（2026-11-10）：原 `test_empty`；各 rank 绑定自身设备，current 切到下一张可见卡（rank0 为 0→1）。
- 旧代码（无配对）：空区域在 `_end_coalescing` 内报 `hcclGroupEnd` 错误。
- v1.1 修复后：默认映射、直接 `(0,7)` 映射、`PER_STREAM_QUEUE=1` 三种条件下均通过；后续普通 `all_reduce` 探针正常完成，说明 Start/End 已在同一设备队列配对。
- v1.3 按最小修复范围回退了该配对；原 `test_empty` 已从转测用例文件移除，空区域因此不作为设备选择修复的准入项。

### 7.3 已知限制：多 peer 合并 P2P 环形（用例已移出转测文件）

- 环境（2026-11-10）：Ascend950DT + CANN 9.2.0。
- 现象：合并区域内的成对、星形 P2P 可以完成；环形 send/recv 稳定触发 `WorkHCCL(..., OpType=COALESCED)` watchdog 超时；无环链形偶发挂起。
- 对照：相同拓扑改用非合并 `batch_isend_irecv`（原生 `hcclBatchIsendIrecv`）通过。
- 原因：合并路径在每个 P2P op 前后嵌套一层 `HcclGroupStart/End`，环形拓扑下 GroupEnd 等待对端匹配形成循环等待。
- 处理：原 `test_ring_reproducers` 已从转测用例文件移除；设备选择修复的覆盖由 `test_reversed_mapping`、`test_bound_overrides_current` 保证。

## 8. 未覆盖项与风险

| 项目 | 状态 | 说明 |
| --- | --- | --- |
| 16 卡后部映射 | 未覆盖 | 最小用例集不含 `last` 映射；资源具备后补测 |
| 真实双机 32 卡 | 未执行 | 多机脚本只做 P2P isend/irecv；单机双 agent 缩比已做 |
| 多 peer 合并 P2P 环形 | 已知限制（已移出用例文件） | 原 `test_ring_reproducers`；提交模型需单独修复和验收 |
| 空区域 End 队列配对 | 已知限制（已移出用例文件） | 原 `test_empty`；v1.1 曾修复，当前最小修复不含该逻辑 |
| 通用 `collective()` 登记路径 | 不在本次范围 | 最终方案不含登记改动 |
| 子组/多映射矩阵 | 未覆盖 | 最小覆盖收敛；如评审需要再补 |
| 最小用例服务器复跑 | 已执行（v1.1 构建） | 2026-11-11 07:35/07:38 连续两次通过 2/2（50.650s / 49.847s），无残留进程；精确最小 3 行构建未重编，转测 CI 会重编 |
| 跨机 AllReduce | 未执行 | 多机脚本不含 AllReduce |

## 9. 复现命令清单

```bash
# 环境
source /home/cxy/miniconda3/etc/profile.d/conda.sh
conda activate torch210
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export REPO=/home/cxy/pta/pytorch_cxy
export PYTHONPATH="$REPO/build/packages:$PYTHONPATH"
export TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 ASCEND_LAUNCH_BLOCKING=0
export HCCL_NPU_SOCKET_PORT_RANGE=30000,31000
cd "$REPO"

# 完整 unittest（2 个方法全部默认执行）
timeout 600 python test/distributed/test_hccl_coalescing_device.py

# 反序映射（P2P + AllReduce）
python test/distributed/test_hccl_coalescing_device.py \
  HcomCoalescingDeviceTest.test_reversed_mapping

# 绑定设备 + current 切换（P2P）
python test/distributed/test_hccl_coalescing_device.py \
  HcomCoalescingDeviceTest.test_bound_overrides_current

# 只跑 P2P（torchrun，两进程反序）
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  test/distributed/test_hccl_coalescing_device.py \
  --reverse --operator=p2p --iterations=3

# 只跑 AllReduce（torchrun，两进程反序）
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  test/distributed/test_hccl_coalescing_device.py \
  --reverse --operator=allreduce --iterations=3

# 双机 P2P（两节点分别执行；node1 改 --node_rank=1；辅助脚本，不在转测用例内）
env -u ASCEND_RT_VISIBLE_DEVICES TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 \
  ASCEND_LAUNCH_BLOCKING=0 timeout -k 15 600 python -m torch.distributed.run \
  --nnodes=2 --node_rank=0 --nproc_per_node=8 \
  --master_addr=<node0-ip> --master_port=29590 \
  test/distributed/hccl_coalescing_device_multinode.py \
  --pattern=pair --iterations=3
```

## 10. 转测建议

1. 以当前 2 个 test 方法作为转测基线，全部默认执行且必须通过：`test_reversed_mapping`（P2P + AllReduce）、`test_bound_overrides_current`（P2P）。
2. 16 卡和真实双机场景在资源具备后补测，重点验证后部 rank 的设备映射。
3. 最终最小修复不包含通用 `collective()` 登记路径；若后续作为独立增强项恢复，再补充 broadcast/reduce 等专项用例。
4. 最小用例已于 2026-11-11 在服务器（v1.1 构建）复跑通过；转测 CI 会用当前最小 3 行修复重新编译，届时以 CI 构建再确认 2 个方法全部通过并记录新 SHA256。
5. 空区域配对与多 peer 合并 P2P 环形为已知限制，对应用例已移出转测文件，需作为独立问题单独修复和验收，不属于本次设备选择修复范围。
