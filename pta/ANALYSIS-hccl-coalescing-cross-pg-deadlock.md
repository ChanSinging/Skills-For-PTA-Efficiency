# HCCL coalescing 窗口跨 PG 捕获导致死锁 —— 最小复现与根因分析

- 日期：2026-11-18
- 环境：Ascend 910B2 × 8，CANN 9.1.0-T101，torch 2.9.0+cpu / torch_npu 2.9.0.post9，conda `torch29`
- 资料：179.174.1.2（docker 宿主）`/home/l00841558/allreduce_bg_thread_20261118/`
- 状态：根因已定位，最小复现已确定；`torch_npu` 与 `CANN/HCCL` 两侧各有一个待修复缺陷

---

## 1. 一句话结论

在 `TASK_QUEUE_ENABLE=1`（默认）下，coalescing 窗口的 group 栈落在单一 per-device consumer 线程上，会把**其他线程 / 其他进程组**的集合通信误捕获进组；而 `HcclGroupEnd` 的 `groupLaunch` **不保证按 taskAppend 顺序下发**（本环境实测大包恒定先于小包）。当被捕获的一方与组外对端的集合通信序列不一致时，集合通信序列/COUNT 失配，双方永久互等，死锁。

**P2P 与 collective 混用本身合法且可完成，不是根因。**

---

## 2. 复现环境与资料

### 2.1 资料位置

| 路径 | 内容 |
|---|---|
| `/home/l00841558/allreduce_bg_thread_20261118/matrix_bg_ar.py` | 最小复现脚本 |
| `/home/l00841558/allreduce_bg_thread_20261118/run_cases.sh` | 运行脚本（含 stall 检测与 gdb 抓栈） |
| `/home/l00841558/allreduce_bg_thread_20261118/progress.log` | 四组 case 的 pass/stalled 汇总 |
| `.../bg_open_small_large/` | 卡住组：`run.log`、`status.log`、`hccl_excerpt/`、`gdb/`、`profile/rank_0..7` |
| `.../bg_open_large_small/` | 正常对照组（程序序 L→S） |
| `.../bg_split_small_large/` | 对照组（S 在开窗前、L 在窗口内） |
| `.../bg_closed_small_large/` | 对照组（S、L 都在开窗前） |

> 说明：资料实际在 **179.174.1.2**，不是 175。`profile/rank_*`（Level1）与 `plog/` 为 `root:root 750`，deploy 用户无 passwordless sudo 无法读取；本报告结论基于 world-readable 的 `run.log`、`status.log`、`hccl_excerpt/`（plog 过滤抽取）与 `gdb/`，关键证据齐全。

### 2.2 环境关键点

- `run_cases.sh` 未导出 `TASK_QUEUE_ENABLE` → 取默认值 **1**（`torch_npu/csrc/core/npu/register/OptionsManager.cpp:658`：`env_val != nullptr ? strtol(...) : 1`）。
- PG options：`{"hccl_op_expansion_mode": 1, "hccl_buffer_size": 32}`。
- 运行方式：`timeout -k 8 100 torchrun --standalone --nproc_per_node=8 matrix_bg_ar.py --case <name> --warmup`；卡住时脚本自动对 rank0/rank1 执行 gdb 抓栈后 SIGTERM。

---

## 3. 最小复现设计（`matrix_bg_ar.py`）

### 3.1 进程组拓扑

- `tp = new_group(ranks=[0,1,2,3], backend="hccl")` —— 主线程集合通信所在组
- `pp = [new_group(ranks=[i, i+4]) for i in range(4)]` —— 背景线程 P2P 所在组
- `ctrl = gloo 全 8 rank` —— 结果汇总

### 3.2 操作与开关

| 项 | 说明 |
|---|---|
| `S` | tp 组 AllReduce，`1024` 个 fp32 = **4KB** |
| `L` | tp 组 AllReduce，`262144` 个 fp32 = **1MB** |
| 窗口 | rank0 背景线程在 `pp[0]` 上 `_coalescing_manager(group=pp[0], device=device, async_ops=True)`，窗口时长 300ms |
| 窗口内 P2P | `dist.isend(payload, group=pp[0], group_dst=1)`（payload 1024 fp32） |
| rank0 主线程 | 等 `group_open` 事件后发起 tp 的 S/L（`async_op=True`），发完才 `release` 窗口 |
| ranks1–3 | 不开窗口，按程序序直接发起 S/L，然后各自 `batch_isend_irecv` 向 rank+4 发送 |

> **捕获由构造保证**：主线程必须等窗口确认打开才发 AR，且发完 AR 才 release；300ms sleep 发生在 release 之后，只是把窗口拉长到接近客户现场形态，**不是死锁的必要条件**，也不是靠时间窗碰运气。

### 3.3 四个 case

| case | tp 程序序 | rank0 主线程发起位置 | 结果 |
|---|---|---|---|
| `bg_open_small_large` | S→L | 都在窗口内 | **stalled** |
| `bg_open_large_small` | L→S | 都在窗口内 | pass |
| `bg_split_small_large` | S→L | S 在开窗前、L 在窗口内 | pass |
| `bg_closed_small_large` | S→L | 都在开窗前 | pass |

卡住组：8 rank 均走到 `ALL_ENQUEUED`，ranks4–7 打印 `CHECK_P2P ok=True`（P2P 已完成），随后无 `CHECK_AR`、无 `CASE_PASS`，触发 stall 检测抓 gdb 后 SIGTERM。

### 3.4 group 内 allreduce / p2p send 时序（卡死组 `bg_open_small_large`）

> 时间戳取自该次运行的 HCCL 日志（同一运行内可直接比较）；`op1`/`op2` 为 tp 通信子上的第 1、2 个集合操作。

```mermaid
sequenceDiagram
    participant R0 as rank0（pp[0] 窗口 + tp AllReduce）
    participant P as ranks1–3（无窗口）

    Note over R0: 窗口内（300ms）：全部只 append，不执行
    R0->>R0: append isend(payload) [51.677.585]
    R0->>R0: append AllReduce S（1024 fp32 = 4KB）[51.677.904]
    R0->>R0: append AllReduce L（262144 fp32 = 1MB）[51.678.241]
    R0->>R0: HcclGroupEnd [51.978.657]

    Note over R0: groupLaunch：下发序 ≠ append 序（大包在前）
    R0->>R0: 下发 isend（BatchSendRecv）[52.107.861] —— P2P 正常
    R0->>R0: 下发 AllReduce L（1MB）[52.180.380] —— op1
    R0->>R0: 下发 AllReduce S（4KB）[52.184.539] —— op2

    Note over P: 无窗口：按程序序立即下发
    P->>P: 下发 AllReduce S（4KB）[51.420.949] —— op1
    P->>P: 下发 AllReduce L（1MB）[51.422.533] —— op2

    Note over R0,P: op1 不匹配（1MB vs 4KB）→ tp 集合通信永远等不到配对 → 死锁
```

对照组 `bg_open_large_small` 与上图唯一差别：append 序是 L→S，`groupLaunch` 下发序同样是 L→S，与 ranks1–3 的程序序（L→S）一致，`op1`/`op2` 全部匹配，8 rank 打印 `CASE_PASS`。

---

## 4. 关键证据

### 4.1 卡死组 rank0（pid 3236810）：append 序 ≠ 下发序

HCCL excerpt（同一次运行内时间戳可直接比较）：

```
51.677.358  HcclGroupStart depth=1
51.677.508  HcclGroupStart depth=2              ← isend 内部嵌套一层
51.677.585  HcclSend      Finish taskAppend count[1024] dest[1]
51.677.904  HcclAllReduce Finish taskAppend count[1024]    ← S 先 append
51.678.241  HcclAllReduce Finish taskAppend count[262144]  ← L 后 append
51.978.657  HcclGroupEnd depth=[0]              ← 300ms 窗口关闭，此前 4 个 op 全部只 append 未执行
            groupLaunch entered
52.107.861  HcclBatchSendRecvInner size()[1] / StreamSynchronize stream=4
52.180.380  AllReduce, sendCount[262144]        ← 组下发先发 1MB
52.184.539  AllReduce, sendCount[1024]          ← 再发 4KB
52.186.477  groupLaunch doLaunches done         ← 下发完整执行
52.186.483  StreamSynchronize stream=170 → 之后再无任何日志（卡死）
```

**要点：rank0 完成了下发（`doLaunches done`），但下发顺序是 L→S，与 append 顺序 S→L 相反。**

### 4.2 卡死组 ranks1–3（以 rank1 pid 3236811 为例）：程序序 + 无窗口

```
51.420.949  AllReduce sendCount[1024]     ← 程序序先 S
51.422.533  AllReduce sendCount[262144]   ← 再 L
（比 rank0 开窗时刻 51.677 早 255ms 就已经下发了）
```

于是 tp 通信子上：rank0 的第一个集合操作是 1MB，ranks1–3 的第一个是 4KB。HCCL 集合通信按序列匹配（第 k 个对第 k 个、COUNT 必须一致），**永远匹配不上**。

### 4.3 正常对照组 `bg_open_large_small`（rank0 pid 3241977）

```
34.109.311  taskAppend count[262144]   ← append L
34.109.507  taskAppend count[1024]     ← append S
34.409.874  HcclGroupEnd
34.622.287  AllReduce sendCount[262144]
34.626.941  AllReduce sendCount[1024]
```

append L,S → 下发 L,S；rank1 也是 L(33.854.703) → S(33.858.844)。三处顺序一致 → 全 8 rank `CHECK_AR ok=True` + `CASE_PASS`。

**同样的捕获、同样的 P2P+collective 混用，只因为顺序一致就通过 —— 直接证明混用与捕获本身不致命。**

### 4.4 另两组对照

- `bg_split_small_large`：rank0 的 S 在 14.097.176 开窗前已下发；窗口内只有 L（append 14.345.988 → launch 14.849.759）。全 rank 的 tp 序列都是 S→L → pass。
- `bg_closed_small_large`：S(56.909.845)、L(56.912.667) 都在开窗前下发，窗口内只有 isend → pass。

### 4.5 gdb 线程栈

| rank | 线程 | 栈顶 |
|---|---|---|
| 0 | Thread 19 `acl_thread`（LWP 3237322，taskqueue consumer） | `rtStreamSynchronizeWithTimeout ← aclrtSynchronizeStreamWithTimeoutImpl ← hcclStreamSynchronize ← HcclLegacyGroupEnd ← HcclGroupEnd` |
| 0 | Thread 1（main） | `eventfd_read ← c10_npu::npuSynchronizeDevice` |
| 1 | acl_thread | 空闲（`eventfd_read`） |
| 1 | main | `rtDeviceSynchronizeWithTimeout ← aclrtSynchronizeDeviceWithTimeoutImpl ← npuSynchronizeDevice` |
| 4–7 | — | `CHECK_P2P ok=True` 后卡在末尾 ctrl gloo all_reduce |

**解读：**

- rank0 的 consumer 卡死在 `HcclGroupEnd` 内部的流同步，等两个 AllReduce 完成——它们永远完成不了；该 consumer 被占住后，本 device 队列上后续 op 也全部堵死。
- rank0 主线程已走到 `torch.npu.synchronize()` 并卡住，说明 **`Work::wait()` 早已返回** —— Python 层无法用 `wait()` 感知卡死，完成判定不能依赖它。
- ranks1–3 的 consumer 空闲，主线程卡在设备同步（等 tp AllReduce 匹配）。
- ranks4–7 的 P2P 已完成，仅卡在最终 barrier —— **P2P 不是卡点**。

---

## 5. 根因分析

### 5.1 捕获机制（`TASK_QUEUE_ENABLE=1`）

- `OpCommand::RunOpApiV3`（`torch_npu/csrc/framework/OpCommand.cpp:284`）在 TQ≠0 时把所有 HCCL 调用（含 `ProcessGroupHCCL::groupStart()/groupEnd()`、各 collective）入队到 taskqueue。
- `PER_STREAM_QUEUE=0` 时为 per-device 单队列，`NPUQueue::InitRepo` 每 device 只起一个 consumer 线程（`acl_thread`）。
- 于是 HCCL 库的 thread-local group 栈在 consumer 线程上被所有调用线程共享：rank0 背景线程在 `pp[0]` 上 `HcclGroupStart` 后，主线程在窗口内发起的 tp 组 AllReduce 被同一个 consumer 取走并 append 进这个尚未关闭的 group（日志中 depth 1→2，窗口内 4 个 op 只有 `taskAppend`，无执行）。
- 被捕获 op 的结束事件在 append 时即 record 到空 stream，立即"完成"——比真正执行早整个窗口时长。

### 5.2 `groupLaunch` 不保序

- 对照组和卡死组的共同规律：**只要 S、L 同在组内，下发顺序都是 L 先、S 后**，与 append 顺序无关。
- 这违反了"集合通信按提交顺序匹配"的隐含契约：组内 op 的下发顺序会改变该通信子上的集合操作序列，从而与组外对端的程序序对不上。
- 疑似与 `hccl_op_expansion_mode=1` 的缓冲区打包有关（待 `expansion_mode=0` 复跑判定，见第 8 节）。

### 5.3 为什么必须"不对称"

- `ut_mixed_group` 实验（同栈）中，所有 rank 采用相同的窗口/相同顺序，同组混用 80/80 窗口通过、`rc=0`；`bg_split_small_large` 中窗口内同样是 isend + 1MB AllReduce 混用，也通过。
- 只有当 **一部分 rank 被捕获、另一部分按程序序直接下发**时，两侧的集合操作序列才会分叉。
- 另外，若被捕获的全是同尺寸同类 op，重排不改变相对顺序，也不会失配——**必须存在尺寸/顺序差异才会暴露**。

### 5.4 与客户 `ut_allreduce` 场景的对应

客户探针 `ut_allreduce.py` 的 `_bg_send_probe`：

1. 背景线程开 `_coalescing_manager(group=pp_group)` 窗口；
2. 窗口内先 3 个 4KB AllReduce（`extra_tensors`）；
3. 主线程随后被捕获的 4MB `qkv` AllReduce 与 AllGather 进入同一组。

append 序是 4KB → 4MB，正是 `bg_open_small_large` 的 S→L 形态；组下发把 4MB 提前 → 序列倒置 → 与 peers 失配 → 死锁。此前 plog 中观察到的"rank0 卡在 GroupEnd、主线程一路跑空、全 rank 互等"与该机制完全一致。

---

## 6. 结论（可直接引用）

> 在 `TASK_QUEUE_ENABLE=1`（默认）下，coalescing 窗口的 group 栈落在单一 consumer 线程上，会把其他线程/其他 PG 的集合通信**误捕获**进组。rank0 在 pp 组开窗发 isend 后，窗口内 tp 组的两次 AllReduce（1MB、4KB）被 append 进组，直到 `HcclGroupEnd` 才下发——但组下发顺序与 append 顺序不一致（实测 1MB 先于 4KB 下发），而 ranks1–3 无窗口、按程序序 4KB→1MB 已下发。于是 tp 通信子上 rank0 首个集合操作是 1MB、peers 首个是 4KB，集合通信序列/COUNT 失配，双方永远等不到配对；rank0 的 consumer 卡死在 `HcclGroupEnd` 的流同步，ranks1–3 主线程卡在设备同步，ranks4–7 在 P2P 完成后卡在最终 barrier。**P2P 与 collective 混用本身合法且可完成**（`bg_open_large_small` 同混用同捕获但通过，`bg_split_small_large` 中 isend+AllReduce 同组也通过）；死锁的必要条件是三条同时成立：
>
> 1. **跨线程/跨 PG 误捕获**（TQ=1，group 栈在 consumer 线程上全局）；
> 2. **组内下发顺序与组外对端程序序相反**（本栈实测大包在前）；
> 3. **只有部分 rank 被捕获**（不对称）。
>
> 规避：窗口内不要包含其他 PG 的 collective（split 形态），或 `TASK_QUEUE_ENABLE=0`。

---

## 7. 常见误判（本次核对中修正的三点）

| 误判 | 事实 |
|---|---|
| "group 内 P2P 与 collective 混用导致时序保证不了" | 混用合法且可完成：同栈 `ut_mixed_group` 同组混用 80/80 窗口 `rc=0`；本次 `bg_open_large_small`（同混用同捕获）与 `bg_split_small_large`（isend+AllReduce 同组）均 pass。问题在**误捕获 + 下发重排 + 不对称**，不在混用本身。 |
| "数据下发顺序变了，导致 rank0 没有执行下发" | rank0 **完整执行了下发**：`groupLaunch` 内 52.180.380 发 1MB、52.184.539 发 4KB、52.186.477 `doLaunches done`。失败原因是**下发序与对端相反**，不是没有下发。若误报为"未下发"，会把 CANN 侧引向"任务丢失"的错误方向。 |
| "ranks1–3 在等待卡死" | 对，但需补充：ranks1–3 主线程卡在 `npuSynchronizeDevice`，其 consumer 线程**空闲**；rank0 则 consumer 被困在 `HcclGroupEnd`。另外 ranks4–7 的 P2P 已完成，只卡在最终 barrier。 |

补充精度说明：

- 300ms 窗口不是必要条件，捕获由主线程/背景线程的握手保证；它只是模拟客户现场的窗口形态。
- `Work::wait()` 在 append 后即返回（事件提前），Python 层感知不到卡死。

---

## 8. 修复方向与待验证

### 8.1 torch_npu（根治方向）

coalescing 的作用域必须是**线程 / 进程组级**，不能让一个窗口把其他线程、其他 PG 的 op append 进同一 group。可选方案：

1. 窗口期间的 `groupStart/groupEnd` 与该线程的 HCCL 调用内联执行，绕开 taskqueue（恢复 HCCL thread-local 语义）；
2. consumer 侧按 (调用线程, PG) 维护独立 group 栈；
3. `ProcessGroupHCCL::coalescing_state_` 当前是 PG 成员（非 thread_local），同一 PG 跨线程也会被合并，建议一并 thread_local 化。

### 8.2 CANN / HCCL（需上报）

`HcclGroupEnd` 的 `groupLaunch` 不保证按 taskAppend 顺序下发（实测 1MB 恒先于 4KB）。集合通信序列本身就是匹配语义的一部分，组内重排会导致与组外对端的合法调用失配。**`matrix_bg_ar.py` 即最小复现**，建议提交 CANN。

### 8.3 用户侧规避

- 保证 coalescing 窗口内不包含其他 PG 的 collective（`bg_split_small_large` 形态已验证可行）；
- 或设置 `TASK_QUEUE_ENABLE=0`。

### 8.4 待验证

1. 用 `hccl_op_expansion_mode=0` 复跑四格矩阵，确认"大包在前"是否由 expansion 模式引入；若是，客户 PG options 中的 `expansion=1` 即为触发条件之一。
2. 若客户现场（driver 25.0.1）可用，复核该组合下的下发顺序行为。

---

## 9. `TASK_QUEUE_ENABLE=0` 复跑验证（2026-11-18）

### 9.1 方法

- 位置：179.174.1.2 宿主机 `/home/deploy/tq0_repro_20261118/`（`matrix_bg_ar.py` 原样复制）
- 环境：torch 2.9.0+cpu / torch_npu 2.9.0.post9，CANN 9.1.0-T101（`ASCEND_HOME_PATH=/home/cxy/cann_9.1.0/cann-9.1.T101`），910B2 × 8
- 差异：仅 `export TASK_QUEUE_ENABLE=0`（另设 `PER_STREAM_QUEUE=0`），其余与 `run_cases.sh` 一致；四组 case 依次执行

### 9.2 结果

| case | TQ=1 | TQ=0 |
|---|---|---|
| `bg_open_small_large` | **stalled（死锁）** | **pass（8/8 CASE_PASS，rc=0）** |
| `bg_open_large_small` | pass | pass |
| `bg_split_small_large` | pass | pass |
| `bg_closed_small_large` | pass | pass |

### 9.3 rank0 plog 证据（`bg_open_small_large`，pid 1204239）

```
09:14:20.929  HcclGroupStart depth=1 / HcclGroupEnd depth=0   ← pp[0]（group_name_2）通信子懒初始化的内部空组，与本问题无关
09:14:21.182.348  HcclGroupStart depth=1        [tid 1207172 背景线程]
09:14:21.182.573  HcclGroupStart depth=2        （isend 内部嵌套）
09:14:21.182.693  HcclSend Finish taskAppend count[1024]     ← 全程唯一一条 taskAppend
09:14:21.183.266  Start to run execute HcclAllReduce         [tid 1204239 主线程] ← S 内联执行
09:14:21.185.646  Start to run execute HcclAllReduce         [tid 1204239 主线程] ← L 内联执行
09:14:21.490.080  HcclGroupEnd depth=0
                  groupLaunch → HcclBatchSendRecvInner sendRecvInfo.size()[1]   ← 组内只有 send
                  doLaunches done
```

四组 case 的统计完全一致：`Finish taskAppend=1`、`Start to run execute HcclAllReduce=4`（2 次 warmup + 2 次测试）、组内 `sendRecvInfo.size()[1]` 均为 1。

### 9.4 结论

TQ=0 时 HCCL 调用在发起线程内联执行（`OpCommand.cpp:289` 的 else 分支），group 栈恢复真正的 thread-local：背景线程的窗口只包含自己的 isend，主线程的 tp AllReduce 在窗口内按程序序 S→L 直接执行，既没有被 append，也没有 groupLaunch 重排的机会，因此与 ranks1–3 的序列天然一致，不死锁。**这与第 5 节的机制判断完全一致；TQ=0 是该 bug 的有效规避手段，但不解决根因。**

---

## 附录 A：卡死组关键日志摘录

### A.1 rank0 HCCL（pid 3236810）

```
[2026-11-18 14:33:51.677.358] HcclGroupStart depth=1
[14:33:51.677.508] HcclGroupStart depth=2
[14:33:51.677.585] HcclSend Finish taskAppend count [1024] destRank [1]
[14:33:51.677.904] HcclAllReduce Finish taskAppend count [1024]
[14:33:51.678.241] HcclAllReduce Finish taskAppend count [262144]
[14:33:51.978.657] HcclGroupEnd depth=[0]
                   groupLaunch entered
[14:33:52.107.861] HcclBatchSendRecvInner size()[1] / StreamSynchronize stream_id=4
[14:33:52.180.380] AllReduce, sendCount[262144]
[14:33:52.184.539] AllReduce, sendCount[1024]
[14:33:52.186.477] groupLaunch doLaunches done
[14:33:52.186.483] StreamSynchronize stream_id=170
```

### A.2 rank1 HCCL（pid 3236811）

```
[14:33:51.420.949] AllReduce sendCount[1024]
[14:33:51.422.533] AllReduce sendCount[262144]
（其自身 batch_isend_irecv 的组内操作于 52.000.284 doLaunches done）
```

### A.3 运行日志要点

- 卡死组：ranks1–3 `main_outside` 依次发 S、L；rank0 `GROUP_ENTER → WINDOW_OPEN → main_during_bg_group S、L → GROUP_EXIT`；全部 `ALL_ENQUEUED`；ranks4–7 `CHECK_P2P ok=True`；无 `CHECK_AR`、无 `CASE_PASS`。
- 对照组：全 8 rank `CHECK_AR ok=True`（L、S 均通过）并打印 `CASE_PASS`。
- `progress.log`：`bg_open_small_large = stalled`，其余三组 `pass`。

---

## 附录 B：资料可读性

- `hccl_excerpt/` 为 plog 的过滤抽取，部分行（如嵌套 `HcclGroupEnd`）可能未包含，非完整日志。
- `profile/rank_0..7`（Level1）与 `plog/` 权限为 `root:root 750`，deploy 用户不可读；如需 profile 级时间线，需 root 调整权限或拷出。
