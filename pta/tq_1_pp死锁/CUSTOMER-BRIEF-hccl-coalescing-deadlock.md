# HCCL coalescing 死锁三点说明（客户版）

- 日期：2026-11-19
- 环境：Ascend 910B2 × 8，CANN 9.1.0-T101（并用 9.2.0-beta.2 复核机制），torch 2.9.0+cpu / torch_npu 2.9.0.post9，`TASK_QUEUE_ENABLE` 默认 1
- 本文按三点组织：**① 根因（含时序图）；② GPU / NCCL 有没有这个问题；③ taskqueue 与 per-stream queue 的影响**

---

## 摘要

1. **根因**：`TASK_QUEUE_ENABLE=1`（默认）下，coalescing 窗口的 `HcclGroupStart/End` 被放进 per-device taskqueue，由**单一 consumer 线程**代执行。HCCL 的 thread-local group 栈因此变成**进程级**：后台线程的 batch send 窗口会把主线程 / 其他 PG 的集合通信**裹挟**进组；且 `HcclGroupEnd` 的组内下发顺序不保证等于 append 顺序（实测大包恒定先于小包）。当被裹挟的一方与组外对端的集合通信序列不一致时，集合通信序列 / COUNT 失配，双方永久互等。
2. **GPU / NCCL 没有这个问题**：NCCL 的 group 深度是 `__thread int ncclGroupDepth`（真正的线程局部变量），group 边界严格属于**当前 CPU 线程**；线程 A 的 `ncclGroupStart` 不会把线程 B 的调用收进来。且 NCCL API 在调用线程内联执行，没有把执行搬到统一线程的 taskqueue。因此在 GPU 上，后台线程的 batch P2P 不会裹挟主线程的 AG，也不会出现"完成事件提前触发"。
3. **taskqueue / per-stream queue 的影响**：`TASK_QUEUE_ENABLE=1, PER_STREAM_QUEUE=0`（默认）正是把 group 边界变成进程级的配置；`PER_STREAM_QUEUE=1` 则走向另一个极端——groupStart/End 与 send/recv 落在不同 stream 队列、由不同 consumer 执行，batch P2P **静默退化为单发**（实测 `HcclBatchSendRecv`=0、576 次单发，约 14ms vs batch 约 1ms）。`TASK_QUEUE_ENABLE=0` 时调用内联在发起线程执行，恢复真正的线程局部语义，四组复现用例全部通过——这是当前唯一验证过的稳定规避手段，但不是根因修复。

---

## 一、根因：batch 窗口经 taskqueue 变成"进程级"，其他线程 / 进程组的集合通信被裹挟，组内下发重排 → 集合通信序列失配

### 1.1 客户初步判断的核对

| 初步判断 | 核对结果 |
|---|---|
| "线程 A 做 batch P2P，batch send start–end 的区间会把主线程的 AG/AR 裹进去" | **成立**。plog 显示窗口内主线程的 tp AllReduce 只有 `Finish taskAppend`、没有执行，直到 `HcclGroupEnd` 才下发；同一机制在 CANN 9.1.0-T101 与 9.2.0-beta.2（需 `hccl_op_expansion_mode=0` 绕过其 beta 版 batch 内核问题）上均可复现 |
| "record event 乱序先触发" | **成立**。被裹挟 op 的完成事件在 append 阶段就 record 到空 stream，`Work::wait()` / event 随即"完成"，比真正执行早整个窗口时长（实测 event 在关窗前约 172–262ms 即触发） |
| "导致满核 vs 通信死锁" | **现象成立，直接机制需修正**。rank0 实际**完整执行了下发**（`groupLaunch doLaunches done`），不是"没有下发"；死锁的直接原因是**组内下发顺序与组外对端程序序相反**（1MB 先于 4KB 出组），tp 通信子上 rank0 的首个集合操作是 1MB、peers 的首个是 4KB，序列 / COUNT 永远配不上。事件提前触发是同一捕获的伴生效应：主线程误以为通信已完成而继续跑（表现为"满核"），但它本身不是挂死的直接原因 |

**P2P 与 collective 混用本身合法且可完成，不是根因。** 同栈实验（`ut_mixed_group`）中同组混用 80/80 窗口通过、rc=0；本次最小复现里 `bg_open_large_small` 同样混用、同样被捕获，也全部通过——差别只在顺序是否一致。

### 1.2 最小复现（`matrix_bg_ar.py`）

- 进程组拓扑：`tp = ranks[0-3]`（主线程集合通信）；`pp = [i, i+4]`（后台线程 P2P）；`ctrl = gloo 8 rank`（结果汇总）。
- 操作：`S` = tp 组 AllReduce，1024 fp32（4KB）；`L` = tp 组 AllReduce，262144 fp32（1MB）。
- 窗口：rank0 后台线程在 `pp[0]` 上开 `_coalescing_manager` 窗口 300ms，窗口内 `isend(payload, group=pp[0], group_dst=1)`；rank0 主线程**等窗口确认打开后**才发起 tp 的 S/L，发完才关窗（捕获由握手保证，不靠时间碰运气）；ranks1–3 不开窗口，按程序序直接发起。
- PG options：`{"hccl_op_expansion_mode": 1, "hccl_buffer_size": 32}`；`TASK_QUEUE_ENABLE` 未显式设置 = 默认 1。

| case | tp 程序序 | rank0 主线程发起位置 | TQ=1（默认） | TQ=0 |
|---|---|---|---|---|
| `bg_open_small_large` | S→L | 都在窗口内 | **stalled（死锁）** | pass |
| `bg_open_large_small` | L→S | 都在窗口内 | pass | pass |
| `bg_split_small_large` | S→L | S 在开窗前、L 在窗口内 | pass | pass |
| `bg_closed_small_large` | S→L | 都在开窗前 | pass | pass |

> TQ=0 的复跑在宿主机 `/home/deploy/tq0_repro_20261118/`，仅改 `TASK_QUEUE_ENABLE=0`，四组全部 8/8 `CASE_PASS`。

### 1.3 时序图（卡死组 `bg_open_small_large`）

> 时间戳取自同一次运行的 HCCL 日志；`op1`/`op2` 为 tp 通信子上的第 1、2 个集合操作。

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

### 1.4 关键证据

**rank0（pid 3236810）HCCL 日志 —— append 序 ≠ 下发序：**

```
51.677.358  HcclGroupStart depth=1
51.677.508  HcclGroupStart depth=2              ← isend 内部嵌套一层
51.677.585  HcclSend      Finish taskAppend count[1024] dest[1]
51.677.904  HcclAllReduce Finish taskAppend count[1024]    ← S 先 append
51.678.241  HcclAllReduce Finish taskAppend count[262144]  ← L 后 append
51.978.657  HcclGroupEnd depth=[0]              ← 300ms 窗口关闭
            groupLaunch entered
52.107.861  HcclBatchSendRecvInner size()[1] / StreamSynchronize stream=4
52.180.380  AllReduce, sendCount[262144]        ← 组下发先发 1MB
52.184.539  AllReduce, sendCount[1024]          ← 再发 4KB
52.186.477  groupLaunch doLaunches done         ← 下发完整执行
52.186.483  StreamSynchronize stream=170 → 之后再无任何日志（卡死）
```

**ranks1–3（以 rank1 为例）—— 无窗口，按程序序立即下发：**

```
51.420.949  AllReduce sendCount[1024]     ← 程序序先 S（比 rank0 开窗早 255ms）
51.422.533  AllReduce sendCount[262144]   ← 再 L
```


**gdb 线程栈（卡死组）：**

| rank | 线程 | 栈顶 | 解读 |
|---|---|---|---|
| 0 | `acl_thread`（LWP 3237322，taskqueue consumer） | `rtStreamSynchronizeWithTimeout ← aclrtSynchronizeStreamWithTimeoutImpl ← hcclStreamSynchronize ← HcclLegacyGroupEnd ← HcclGroupEnd` | consumer 卡死在 `HcclGroupEnd` 内部的流同步，等两条 AllReduce 完成；consumer 被占住后，本 device 队列上后续 op 也全部堵死 |
| 0 | main | `eventfd_read ← c10_npu::npuSynchronizeDevice` | 主线程已走到 `torch.npu.synchronize()`——**`Work::wait()` 早已返回**，Python 层感知不到卡死 |
| 1 | `acl_thread` | `eventfd_read`（空闲） | 未开窗的 rank，consumer 无事可做 |
| 1 | main | `rtDeviceSynchronizeWithTimeout ← aclrtSynchronizeDeviceWithTimeoutImpl ← npuSynchronizeDevice` | 主线程卡在设备同步，等 tp AllReduce 匹配 |
| 4–7 | — | `CHECK_P2P ok=True` 后在末尾 ctrl gloo all_reduce 等待 | **P2P 已完成，不是卡点** |

### 1.5 死锁判据（三条必要条件同时成立）

1. **跨线程 / 跨 PG 误捕获**（TQ=1：group 栈落在 consumer 线程上，进程级）；
2. **组内下发顺序与组外对端程序序相反**（本栈实测大包先于小包，与 append 顺序无关）；
3. **只有部分 rank 被捕获**（不对称：rank0 窗口内、ranks1–3 无窗口）。

---

## 二、GPU / NCCL 有没有这个问题：没有

### 2.1 NCCL 如何感知 group 的 start / end：线程局部深度计数器

NCCL 靠 CPU 线程中的**线程局部状态（TLS）**识别 group 边界，不需要额外传 group ID。核心是嵌套计数器 `ncclGroupDepth` 与线程局部的 group 状态：

```c
__thread int ncclGroupDepth = 0;
```

- `ncclGroupStart()` → `ncclGroupStartInternal()` 主要就是 `ncclGroupDepth++`；
- **每个通信 API 内部也包了一对内部 Start/End**：以 `ncclAllReduce()` 为例，`ncclEnqueueCheck()` 内部依次做 `ncclGroupStartInternal()`（深度 +1）→ `taskAppend()`（把操作记入 comm 的 planner）→ `ncclGroupEndInternal()`（深度 -1，判断是否提交）；
- `ncclGroupEndInternal()` 的关键判断是：`if ((--ncclGroupDepth) > 0) goto exit;` —— 深度 > 0 说明外层还有 group，暂时只记录、不提交；降到 0 才组织任务、生成 kernel plan 并提交，然后重置本线程的 group 状态；
- 多个通信任务保存在各 `comm->planner`，线程局部的 `ncclGroupCommHead` 记录本批涉及哪些 communicator；
- 没有外层 Start/End 时同一套机制照样工作：单个 API 的内部 Start/End 就是深度 0→1→0，等价于只有一个 op 的 group。

因此下面这段调用对应的状态变化是：

| 调用 | `ncclGroupDepth` 变化 | 行为 |
|---|---|---|
| 外层 `ncclGroupStart()` | 0 → 1 | 开始收集 |
| `ncclAllReduce()` | 内部 1 → 2 → 1 | 记录 AllReduce 任务，不提交 |
| `ncclSend()` | 内部 1 → 2 → 1 | 记录 Send 任务，不提交 |
| 外层 `ncclGroupEnd()` | 1 → 0 | 触发整批任务的提交 |

### 2.2 为什么 GPU 上不会出现本次的三种效应

1. **不会跨线程裹挟**：`ncclGroupDepth` 与 `ncclGroupCommHead` 都是 `__thread`，边界严格属于当前 CPU 线程——线程 A 的 Start 不会把线程 B 的调用收进来。主线程的 AG/AR 有自己的深度 0→1→0，会**立即提交**，不会被后台 P2P 的 batch 窗口捕获。
2. **不会事件提前触发**：`ncclGroupEnd` 是异步提交（把 kernel 入队到 communicator 的 stream，非阻塞模式还可能先返回 `ncclInProgress`），不表示 GPU 执行完毕；随后在流上 record 的 event 排在已入队 kernel **之后**，只能等真正跑完才触发。
3. **没有"组内大包先行"的重排语义**：同一 communicator 上的操作按提交顺序进入流，event 与 kernel 的先后由 stream 顺序保证。

### 2.3 关键对比

| 维度 | GPU / NCCL | NPU / torch_npu + HCCL（TQ=1，默认） |
|---|---|---|
| group 状态存储 | `__thread ncclGroupDepth`（线程局部） | HCCL 内部也是 thread-local，但调用由 per-device consumer 线程代执行 → **实际进程级** |
| API 执行线程 | 调用线程内联 | 入 taskqueue，单 consumer 线程（`acl_thread`） |
| 跨线程 / 跨 PG 裹挟 | 不会 | **会**（本文 bug） |
| `groupEnd` 语义 | 异步提交 kernel，不等待执行 | `HcclLegacyGroupEnd` 内部 `hcclStreamSynchronize` 同步等待，consumer 被占住 |
| 完成事件触发时机 | groupEnd 后 record，流序 → 不会提前 | Work 事件在 append 时 record 到空 stream → **提前触发**，`Work::wait()` 早返回 |
| 组内下发顺序 | 按 append / 流序 | 实测**大包先于小包**（与 append 序无关；与 `hccl_op_expansion_mode` 的关系待验证） |
| 后果 | 无此死锁 | 序列 / COUNT 失配 → 死锁 |

### 2.4 结论

**同一份用户代码（后台线程 batch P2P + 主线程 AG/AR）在 GPU 上不会出现跨线程裹挟、事件提前和该形态的死锁**——这是 NCCL 的 TLS 设计保证的，而不是配置问题。

---

## 三、taskqueue 与 per-stream queue 的影响

### 3.1 默认配置 `TASK_QUEUE_ENABLE=1` + `PER_STREAM_QUEUE=0`：窗口变进程级

- `OpCommand::RunOpApiV3`（`torch_npu/csrc/framework/OpCommand.cpp:284`）：`TASK_QUEUE_ENABLE != 0` 时把调用打包入队（`enCurrentNPUStream`），由 per-device 的 consumer 线程（`acl_thread`）代执行；只有 TQ=0 才走 else 分支在发起线程**内联**执行（`OpCommandImpl::RunOpApi`）。
- `ProcessGroupHCCL::groupStart()/groupEnd()`（`torch_npu/csrc/distributed/ProcessGroupHCCL.cpp`，2.9.0.post9 约 6894–6902 行）**也走同一个入口**，所以窗口的开关也被搬到 consumer 上执行。
- `PER_STREAM_QUEUE=0` 时是 per-device 单队列、单 consumer，于是 HCCL 库的 thread-local group 栈在这一个线程上被所有调用线程共享：后台线程开窗后，主线程的 tp AllReduce 被同一个 consumer 取走并 append 进这个未关闭的组。
- 完整后果链：**跨线程捕获 → 被捕获 op 的事件提前完成 → `groupLaunch` 重排 → 与组外对端序列 / COUNT 失配 → consumer 卡死在 `HcclGroupEnd` 的流同步 → 本 device 队列全部堵死**。

### 3.2 `PER_STREAM_QUEUE=1`：反向失效（batch P2P 静默退化为单发）

- PSQ=1 时队列键 = stream，每个 stream 一个 consumer。`groupStart()/groupEnd()` 调用 `RunOpApiV3` 时**不传 task_stream** → 落到**调用线程当前 stream** 的队列；而 `send()/recv()/collective()` 真正下发时传 `&stream`（HCCL 通信 stream）→ 落到**通信 stream** 的队列。
- 两个队列、两个 consumer，而 HCCL group 栈是 thread-local → 窗口内 depth 在发 send 的线程上仍是 0，**12 条 isend 全部单发**，`HcclBatchSendRecv` 不出现。
- 实测（CANN 9.1.0，10 step）：`HcclBatchSendRecv*`=0，`HcclSend`/`HcclRecv` 各 576；组窗口 `doLaunches` 空转，12 个 send 在另一线程串行跑约 14ms（PSQ=0 的 batch 约 1ms）。
- **PSQ=1 下客户脚本不再死锁只是巧合**（跨线程捕获恰好不成立），代价是 P2P batching 静默失效、性能退化；它不是修复。

### 3.3 `TASK_QUEUE_ENABLE=0`：恢复线程局部语义（已实测四组全通过）

- TQ=0 时 `RunOpApiV3` 走 else 分支，HCCL 调用在发起线程内联执行，group 栈恢复真正的 thread-local：后台线程的窗口只包含自己的 isend，主线程的 tp AllReduce 在窗口内按程序序 S→L **直接执行**，既没有被 append，也没有 groupLaunch 重排的机会。
- rank0 plog 证据（`bg_open_small_large`，pid 1204239，背景线程 tid 1207172）：

```
09:14:21.182.348  HcclGroupStart depth=1        [tid 1207172 背景线程]
09:14:21.182.693  HcclSend Finish taskAppend count[1024]   ← 全程唯一一条 taskAppend
09:14:21.183.266  Start to run execute HcclAllReduce       [tid 1204239 主线程] ← S 内联执行
09:14:21.185.646  Start to run execute HcclAllReduce       [tid 1204239 主线程] ← L 内联执行
09:14:21.490.080  HcclGroupEnd depth=0
                  groupLaunch → HcclBatchSendRecvInner sendRecvInfo.size()[1]   ← 组内只有 send
```

- 四组 case 统计一致：`Finish taskAppend=1`、`Start to run execute HcclAllReduce=4`（2 次 warmup + 2 次测试）、组内 `sendRecvInfo.size()[1]` 均为 1。
- 注意：`GetPerStreamQueue()` 在 TQ=0 时强制返回 0（`OptionsManager.cpp:677-681`），所以不存在 "TQ=0 + PSQ=1" 的组合。

### 3.4 配置矩阵小结

| 配置 | group 边界的实际作用域 | 跨线程裹挟 | P2P batching | 实测结果 |
|---|---|---|---|---|
| TQ=1 + PSQ=0（默认） | 单 consumer 线程 = 进程级 | **会** | 生效 | `bg_open_small_large` **死锁** |
| TQ=1 + PSQ=1 | 按 stream 分裂到不同 consumer | 不会（巧合） | **失效（单发）** | 不死锁，但 batch 退化为 12 次单发 |
| TQ=0（PSQ 强制 0） | 发起线程（真 TLS） | 不会 | 生效 | 四组 **全 pass**（8/8） |

### 3.5 规避与修复方向

- **现场规避（已验证）**：设置 `TASK_QUEUE_ENABLE=0`。这是目前唯一验证过的稳定规避手段；代价是关闭了 taskqueue 的下发优化，需评估性能影响。
- **写法规避（已验证）**：保证 coalescing 窗口内不包含其他 PG 的 collective（`bg_split_small_large` 形态），避免"窗口开着时主线程发 AG/AR"。
- **CANN / HCCL 侧**：`HcclGroupEnd` 的 `groupLaunch` 不保证按 `taskAppend` 顺序下发（实测 1MB 恒先于 4KB）。集合通信序列本身就是匹配语义的一部分，组内重排会导致与组外对端的合法调用失配，建议上报 CANN；待验证项：`hccl_op_expansion_mode=0` 是否仍"大包在前"。
