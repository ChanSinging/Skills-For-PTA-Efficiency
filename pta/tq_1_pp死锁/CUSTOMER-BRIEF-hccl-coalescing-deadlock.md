# HCCL coalescing 死锁三点说明（客户版）

- 日期：2026-11-19
- 环境：Ascend 910B2 × 8，CANN 9.1.0-T101（并用 9.2.0-beta.2 复核机制），torch 2.9.0+cpu / torch_npu 2.9.0.post9，`TASK_QUEUE_ENABLE` 默认 1
- 详细证据与本机复现记录：同目录 `ANALYSIS-hccl-coalescing-cross-pg-deadlock.md`
- 本文按三点组织：**① 根因（含时序图）；② GPU / NCCL 有没有这个问题；③ taskqueue 与 per-stream queue 的影响**

---

## 摘要

1. **根因**：在背景线程中调用 group send/recv、主线程调用其他集合通信操作时，同一个 group 内会同时包含点对点和集合通信操作——**NPU group 暂不支持这种使用场景**（CANN 文档：[HcclGroupStart](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/hcclug/docs/zh/api_ref/comm_mgr_c/HcclGroupStart.md)）。本次复现中，rank0 的 group 内先下发小数据量 AllReduce、后下发大数据量 AllReduce，但实际执行时大数据量先执行；其他 rank 不在该 group 内，按程序序先执行小数据量 AllReduce——两边集合通信序列 / COUNT 失配，双方永久互等。
2. **GPU / NCCL 没有这个问题**：NCCL 的 group 深度是 `__thread int ncclGroupDepth`（真正的线程局部变量），group 边界严格属于**当前 CPU 线程**；线程 A 的 `ncclGroupStart` 不会把线程 B 的调用收进来。且 NCCL API 在调用线程内联执行，没有把执行搬到统一线程的 taskqueue。因此在 GPU 上，后台线程的 batch P2P 不会裹挟主线程的 AG，也不会出现"完成事件提前触发"。
3. **taskqueue / per-stream queue 的影响**：开启 taskqueue（默认）后，同一 device 上所有线程的 HCCL 调用汇聚到同一个 consumer 线程执行——线程"走到一起"，背景线程的 group 窗口因此把主线程的集合通信也包进来，**group 里包了太多通信操作**（P2P + collective 混用）。`PER_STREAM_QUEUE=1` 会让 group 操作与 send/recv 落到不同队列，batch 静默退化为单发；`TASK_QUEUE_ENABLE=0` 让调用回到发起线程内联执行，四组复现全部通过（规避手段，非根治）。

---

## 一、根因：同一 group 内同时包含 P2P 与集合通信操作——NPU group 暂不支持该使用场景

### 1.1 根因

在背景线程中调用 group send/recv、主线程调用其他集合通信操作时，同一个 group 内会同时包含点对点（send/recv）和集合通信（allreduce）操作。**NPU group 暂不支持这种使用场景**（CANN 文档：[HcclGroupStart](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/hcclug/docs/zh/api_ref/comm_mgr_c/HcclGroupStart.md)）。该场景下 group 内操作的执行顺序（含下发顺序与最终执行顺序）没有保证。

本次复现中该场景的实际表现：

1. rank0（背景线程持有 group）：group 内依次 append `isend` → 小数据量 AllReduce S（4KB）→ 大数据量 AllReduce L（1MB）；
2. `HcclGroupEnd` 之后实际执行时，**大数据量 AllReduce L 先执行**，小数据量 S 后执行（与 append 顺序相反）；
3. 其他 rank 不在该 group 内，按程序序先执行小数据量 AllReduce S（比 rank0 开窗早 255ms）；
4. 于是 tp 通信子上 rank0 的第一个集合操作是 1MB、其他 rank 的第一个是 4KB，序列 / COUNT 失配 → 双方永久互等 → 死锁。

> 默认配置（`TASK_QUEUE_ENABLE=1`）下，coalescing 窗口的 group 状态由 per-device consumer 线程代执行，主线程在窗口内发起的集合通信会被合并进同一个 group——这是本场景能够成立的原因，机制见第三节。

对客户现场判断的对应：

- "线程 A 做 batch P2P、batch send start–end 区间会把主线程的 AG/AR 裹进去" —— **成立**，本次复现的 group 内就是 `isend` + 两条 AllReduce 混排；
- "record event 乱序先触发" —— **成立**，是该场景下的伴生现象（被并进 group 的 op 在 append 阶段就 record 到空 stream，`Work::wait()` 早返回，实测 event 在关窗前约 172–262ms 即触发）；
- "这版驱动上会这样" —— **需修正**：机制在 torch_npu 用户态，不是驱动行为；CANN 9.1.0-T101 与 9.2.0-beta.2（需 `hccl_op_expansion_mode=0` 绕过其 beta 版 batch 内核问题）均可复现；客户现场 driver 25.0.1 未实测；
- "导致满核 vs 通信死锁" —— **现象成立**；rank0 实际**完整执行了下发**（`groupLaunch doLaunches done`），不是"没有下发"，死锁的直接原因是下发 / 执行顺序与其他 rank 的程序序相反。

### 1.2 复现场景（`matrix_bg_ar.py`）

- 进程组拓扑：`tp = ranks[0-3]`（主线程集合通信）；`pp = [i, i+4]`（后台线程 P2P）；`ctrl = gloo 8 rank`（结果汇总）。
- 操作：`S` = tp 组 AllReduce，1024 fp32（4KB）；`L` = tp 组 AllReduce，262144 fp32（1MB）。
- **背景线程 rank0**：在 `pp[0]` 的 coalescing group 内第一次 `isend` 下发后，保持窗口打开（sleep 300ms）；**主线程在该窗口内**先发起小数据量 AllReduce S、再发起大数据量 AllReduce L；随后执行 `group end`。
- **其他 rank**：不开 group，两条 AllReduce 按程序序直接下发（先 S 后 L），之后各自向 rank+4 执行 batch send/recv。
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

**正常对照组 `bg_open_large_small`**：append L,S → 下发 L,S，与 rank1 的 L→S 一致 → 全 8 rank `CHECK_AR ok=True` + `CASE_PASS`。同样的混用、同样的捕获，只因为顺序一致就通过——说明该不支持场景**不等于必现失败**，而是行为没有保证。

**gdb 线程栈（卡死组）：**

| rank | 线程 | 栈顶 | 解读 |
|---|---|---|---|
| 0 | `acl_thread`（LWP 3237322，taskqueue consumer） | `rtStreamSynchronizeWithTimeout ← aclrtSynchronizeStreamWithTimeoutImpl ← hcclStreamSynchronize ← HcclLegacyGroupEnd ← HcclGroupEnd` | consumer 卡死在 `HcclGroupEnd` 内部的流同步，等两条 AllReduce 完成；consumer 被占住后，本 device 队列上后续 op 也全部堵死 |
| 0 | main | `eventfd_read ← c10_npu::npuSynchronizeDevice` | 主线程已走到 `torch.npu.synchronize()`——**`Work::wait()` 早已返回**，Python 层感知不到卡死 |
| 1 | `acl_thread` | `eventfd_read`（空闲） | 未开窗的 rank，consumer 无事可做 |
| 1 | main | `rtDeviceSynchronizeWithTimeout ← aclrtSynchronizeDeviceWithTimeoutImpl ← npuSynchronizeDevice` | 主线程卡在设备同步，等 tp AllReduce 匹配 |
| 4–7 | — | `CHECK_P2P ok=True` 后在末尾 ctrl gloo all_reduce 等待 | **P2P 已完成，不是卡点** |

### 1.5 本次复现的观测小结

1. **group 内同时包含 P2P 与集合通信**（本场景的核心触发条件；NPU group 暂不支持该用法）；
2. **组内实际执行顺序与 append 顺序不一致**（小数据量 S 先下发、大数据量 L 先执行，与 append 顺序无关）；
3. **组外其他 rank 按程序序直接下发**（S 先、L 后），与 rank0 的执行序相反。

补充：该不支持场景**不等于必现失败**——若组内顺序恰好与组外一致（如 `bg_open_large_small`），可以侥幸通过；但该用法整体不可依赖。同尺寸同类 op 无法暴露顺序差异，这也是多数用例"看起来正常"的原因。

---

## 二、GPU / NCCL 有没有这个问题：没有

NCCL 的 group 边界靠**线程局部状态**识别：`__thread int ncclGroupDepth = 0;`，`ncclGroupStart` 使其 +1，每个通信 API 内部再包一层 Start/End 把任务记入本线程的 planner，外层 `ncclGroupEnd` 降到 0 才提交。全程**在调用线程内联执行**，没有 taskqueue 把调用搬到统一线程。

因此在 GPU 上：

1. **不会跨线程裹挟**：深度计数与 group 状态都是 `__thread`，线程 A 的 Start 收不进线程 B 的调用；主线程的 AG/AR 深度 0→1→0，立即提交。
2. **不会事件提前**：`ncclGroupEnd` 只是异步把 kernel 入队，之后 record 的 event 排在 kernel 之后，流序保证只能等真正跑完才触发。
3. **没有组内重排**：同一 communicator 上按提交顺序进入流执行。

| 维度 | GPU / NCCL | NPU + HCCL（TQ=1，默认） |
|---|---|---|
| 组内 P2P + collective 混用 | **支持**（group 典型用法），按提交顺序 | **暂不支持**（CANN 文档），顺序无保证 |
| group 状态作用域 | `__thread`，属于当前 CPU 线程 | HCCL 内部也是 thread-local，但调用被搬到 consumer 线程代执行 → **实际进程级** |
| API 执行线程 | 调用线程内联 | taskqueue 单 consumer（`acl_thread`） |
| 跨线程裹挟 / 事件提前 | 不会 / 不会 | **会 / 会**（本文场景） |
| `groupEnd` 语义 | 异步提交 kernel，不等待执行 | `HcclLegacyGroupEnd` 内部流同步等待，consumer 被占住 |

**结论**：同一份用户代码（后台线程 batch P2P + 主线程 AG/AR）在 GPU 上不会出现跨线程裹挟、事件提前和该形态的死锁——这是 NCCL 的 TLS 设计保证，不是配置问题。且 NCCL 的 group **支持** P2P + collective 混用，而 NPU group 暂不支持（见 1.1 的 CANN 文档）。

---

## 三、taskqueue 与 per-stream queue 的影响

**一句话**：开启 taskqueue（`TASK_QUEUE_ENABLE=1`，默认）后，同一 device 上所有线程的 HCCL 调用都会汇聚到**同一个 consumer 线程**执行——线程"走到一起"，背景线程打开的 group 窗口因此把主线程的集合通信也包进来，**group 里包了太多通信操作**（P2P + collective 混用），从而触发上述不支持场景。

- `TQ=1 + PSQ=0`（默认）：per-device 单队列、单 consumer，所有调用线程共享同一份 group 状态 → 主线程的 S/L 被 append 进背景线程的 group。
- `TQ=1 + PSQ=1`：按 stream 分成多个队列 / consumer，`groupStart/End` 与 `send/recv` 落到不同队列 → 窗口捕获不到 send，batch P2P 静默退化为单发（实测 `HcclBatchSendRecv`=0、576 次单发、约 14ms vs batch 约 1ms）。不死锁只是巧合，不是修复。
- `TQ=0`：调用回到发起线程内联执行，线程之间互不影响——背景线程的 group 只含自己的 isend，主线程的 S/L 按程序序直接执行；四组复现全部 8/8 pass（plog 中组内唯一 `taskAppend` 是 `HcclSend`）。代价是关闭 taskqueue 的下发优化，需评估性能。

| 配置 | 执行方式 | group 内包含 | 实测 |
|---|---|---|---|
| TQ=1 + PSQ=0（默认） | 单 consumer 线程 | P2P + 主线程集合通信（过多） | `bg_open_small_large` **死锁** |
| TQ=1 + PSQ=1 | 按 stream 多 consumer | 捕获不到 send，batch 退化单发 | 不死锁，性能退化 |
| TQ=0 | 发起线程内联 | 只有自己的 send | 四组全 pass |

**规避与修复**：现场临时规避用 `TASK_QUEUE_ENABLE=0`（已验证）；写法规避是窗口内不要发其他 PG 的 collective。根治方向：coalescing 窗口期间的操作绕开 taskqueue，或按 (线程, PG) 隔离 group 状态；在 CANN 明确支持 group 内 P2P + collective 混用之前，用户侧应避免该用法。

---

## 附：客户可能的追问与建议口径

**Q1：是不是 group 里 P2P 和 collective 不能混用？**
是。按 CANN 文档，NPU group **暂不支持**在同一 group 内混合点对点与集合通信操作（见 1.1 的链接）。本次死锁就发生在这个不支持场景下：rank0 的 group 内同时包含 `isend` 和两条 AllReduce。注意"不支持"不等于"必现失败"——顺序恰好一致时可能侥幸通过（如 `bg_open_large_small`），但行为没有保证，不能依赖。GPU / NCCL 则支持这种混用（group 的典型用法）。

**Q2：是不是 CANN / 驱动版本的问题？**
机制在 torch_npu 用户态（taskqueue 把所有线程的调用汇聚到同一 consumer 线程），CANN 9.1.0-T101 与 9.2.0-beta.2 均复现；该混用场景本身按 CANN 文档暂不支持（见 1.1 链接），与驱动版本无关。客户现场 driver 25.0.1 是唯一未实测的组合。

**Q3：GPU 上同样的代码为什么没问题？**
NCCL 的 group 深度是 `__thread` 线程局部变量，且 API 在调用线程内联执行、没有 taskqueue。后台线程的 batch 窗口不可能捕获主线程的 AG/AR，事件也不会提前触发。这是 NCCL 的设计保证，与 GPU 硬件无关——换任何"把通信调用搬到统一线程执行"的运行时，都会重现同样的问题。

**Q4：升级到某个版本能解决吗？**
目前没有可确认的修复版本。稳定规避是 `TASK_QUEUE_ENABLE=0`（已验证）；根治需要 torch_npu 修 coalescing 的执行线程语义，且用户侧避免在 group 内混用 P2P 与 collective（CANN 文档暂不支持该用法）。

**Q5：事件提前触发本身严重吗？**
严重，但它和序列失配是同一场景（不支持混用 + 顺序无保证）的两个后果：事件提前让 Python 层误以为通信完成、继续跑（表现为"满核"），序列失配让设备侧永远等不到配对。修复必须同时覆盖两者（窗口作用域 + 下发顺序），只修事件记录解决不了死锁。

---

## 附：资料位置

| 内容 | 路径 |
|---|---|
| CANN 文档：HcclGroupStart（NPU group 使用约束） | https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/hcclug/docs/zh/api_ref/comm_mgr_c/HcclGroupStart.md |
| 完整分析与证据（内部版） | `ANALYSIS-hccl-coalescing-cross-pg-deadlock.md` |
| 最小复现脚本 / 运行脚本 | 179.174.1.2 `/home/l00841558/allreduce_bg_thread_20261118/{matrix_bg_ar.py,run_cases.sh}` |
| `TASK_QUEUE_ENABLE=0` 四组复跑 | 179.174.1.2 `/home/deploy/tq0_repro_20261118/` |
| 卡死组 gdb 抓栈 | 同上 `bg_open_small_large/gdb/rank0_pid3236810.txt`、`rank1_pid3236811.txt` |
