# PP叠加TP死锁问题分析

# HCCL coalescing 死锁三点说明

- 日期：2026\-11\-19

- 环境：Ascend 910B2 × 8，CANN 9\.1\.0\-T101，torch 2\.9\.0\+cpu / torch\_npu 2\.9\.0\.post9，`TASK_QUEUE_ENABLE` 默认 1

- 本文按三点组织：**① 根因；② GPU / NCCL 有没有这个问题；③ taskqueue 与 per\-stream queue 的影响**

---

## 一、根因：TaskQueue 聚合多线程通信下发，HCCL 组内按数据量重排导致各 Rank 执行序列失配

**根因**：`TASK_QUEUE_ENABLE=1`（默认）下，，group线程中混入了其他线程的通信算子；这些算子在group内被按数据量大小重新排序，导致实际执行顺序与下发顺序不一致，进而引发死锁。（HCCL手册中明确不支持这种用法https://www\.hiascend\.com/document/detail/zh/CANNCommunityEdition/latest/commlib/hcclug/docs/zh/api\_ref/comm\_mgr\_c/HcclGroupStart\.md）
**背景**：用户采用多进程模式——主线程执行TP域操作（含allreduce/allgather通信），背景线程执行PP域的groupsend/recv操作。
开启taskque后，主线程和背景线程的算子都统一在taskque线程下发，因此groupsend/recv之间可能混入allgather或allreduce。HCCLgroup会将group内的通信按数据量大小排序后执行（与下发顺序不一致；GPU侧也有类似逻辑），而其他rank仍按下发顺序执行，最终导致死锁。
关闭taskque后，两个线程各自在自己的线程内下发，不存在上述问题。

![image\.png](图片和附件/image.png)

### 1\.1 客户判断的核对

|初步判断|核对结果|
|---|---|
|"线程 A 做 batch P2P，batch send start–end 的区间会把主线程的 AG/AR 裹进去"|**成立**。plog 显示group区间内主线程的 tp AllReduce 只有 `Finish taskAppend`、没有执行，直到 `HcclGroupEnd` 才下发；同一机制在 CANN 9\.1\.0\-T101 与 9\.2\.0\-beta\.2上均可复现|
|"导致满核 vs 通信死锁"|**现象成立**。rank0 实际**完整执行了下发**（`groupLaunch doLaunches done`），不是"没有下发"；死锁的直接原因是**组内下发顺序与组外对端程序序相反**（1MB 先于 4KB 出组），tp 通信子上 rank0 的首个集合操作是 1MB、peers 的首个是 4KB，序列 / COUNT 永远配不上。事件提前触发是同一捕获的伴生效应：主线程误以为通信已完成而继续跑（表现为"满核"），但它本身不是挂死的直接原因|

### 1\.2 最小复现（`matrix_bg_ar.py`）

- 进程组拓扑：`tp = ranks[0-3]`（主线程集合通信）；`pp = [i, i+4]`（后台线程 P2P）；`ctrl = gloo 8 rank`（结果汇总）。

- 操作：`S` = tp 组 AllReduce，1024 fp32（4KB）；`L` = tp 组 AllReduce，262144 fp32（1MB）。大数据和小数据

- group区间：rank0 后台线程在 `pp[0]` 上开 `_coalescing_manager` group区间 300ms，group区间内 `isend(payload, group=pp[0], group_dst=1)`；rank0 主线程**等group区间确认打开后**才发起 tp 的 S/L，发完才关窗；ranks1–3 不开group区间，按程序序直接发起。

|case|tp 程序序|rank0 主线程发起位置|TQ=1（默认）|TQ=0|
|---|---|---|---|---|
|`bg_open_small_large`|S→L|都在group区间内|**stalled（死锁）**|pass|
|`bg_open_large_small`|L→S|都在group区间内|pass|pass|
|`bg_split_small_large`|S→L|S 在开窗前、L 在group区间内|pass|pass|
|`bg_closed_small_large`|S→L|都在开窗前|pass|pass|

#### 1\.2\.1 实现伪代码

```Python
# 8 卡：TP 组 = [0,1,2,3]；P2P 对 = (0,4)(1,5)(2,6)(3,7)
tp = new_group([0,1,2,3])
pairs = [new_group([i, i+4]) for i in range(4)]
if rank == 0:
    # 背景线程：PP 域 group send/recv
    def bg():
        with coalescing_manager(group=pairs[0]) as g:   # 打开 group
            isend(payload, group=pairs[0])
            group_open.set()
            wait(release_group)                          # 等主线程把 AR 下发进 group
            sleep(window_ms)                             # 放大竞态窗口
        # 关闭 group → 触发"按数据量排序"再执行

    start_thread(bg)
    wait(group_open)

    # 主线程：TP 域 AllReduce（会混入上面的 group）
    all_reduce(small)   # 或 large，由 --case 决定
    all_reduce(large)
    release_group.set()
    join_thread()

elif rank < 4:
    all_reduce(small); all_reduce(large)   # 与 rank0 同序
    isend(payload, group=pairs[rank])
else:
    irecv(payload, group=pairs[rank-4])
```

### 1\.3 流程图

如上

### 1\.4 时序图（卡死组 `bg_open_small_large`）

```Plaintext
sequenceDiagram
    participant R0 as rank0（pp[0] group区间 + tp AllReduce）
    participant P as ranks1–3（无group区间）

    Note over R0: group区间内（300ms）：全部只 append，不执行
    R0->>R0: append isend(payload) [51.677.585]
    R0->>R0: append AllReduce S（1024 fp32 = 4KB）[51.677.904]
    R0->>R0: append AllReduce L（262144 fp32 = 1MB）[51.678.241]
    R0->>R0: HcclGroupEnd [51.978.657]

    Note over R0: groupLaunch：下发序 ≠ 执行顺序（大包在前）
    R0->>R0: 下发 isend（BatchSendRecv）[52.107.861] —— P2P 正常
    R0->>R0: 下发 AllReduce L（1MB）[52.180.380] —— op1
    R0->>R0: 下发 AllReduce S（4KB）[52.184.539] —— op2

    Note over P: 无group区间：按程序序立即下发
    P->>P: 下发 AllReduce S（4KB）[51.420.949] —— op1
    P->>P: 下发 AllReduce L（1MB）[51.422.533] —— op2

    Note over R0,P: op1 不匹配（1MB vs 4KB）→ tp 集合通信永远等不到配对 → 死锁
```

##### groupLaunchh和taskqueue的关系

> groupLaunchh是hccl中执行start任务时，hccl最后一步动作
taskqueue是更像是执行者，是消费队列，把以上group start end allreduce任务压进FIFO队列

### 1\.5 关键证据

**profilling结果**

![image\.png](图片和附件/image%201.png)


代码实际上先小数据量allreduce，再大数据量allreduce；实际上的结果是反过来的

**plog rank0（pid 3236810）HCCL 日志 —— append 序 ≠ 下发序：**

```Plaintext
51.677.358  HcclGroupStart depth=1
51.677.508  HcclGroupStart depth=2              ← isend 内部嵌套一层
51.677.585  HcclSend      Finish taskAppend count[1024] dest[1]
51.677.904  HcclAllReduce Finish taskAppend count[1024]    ← S 先 append
51.678.241  HcclAllReduce Finish taskAppend count[262144]  ← L 后 append
51.978.657  HcclGroupEnd depth=[0]              ← 300ms group区间关闭
            groupLaunch entered
52.107.861  HcclBatchSendRecvInner size()[1] / StreamSynchronize stream=4
52.180.380  AllReduce, sendCount[262144]        ← 组下发先发 1MB
52.184.539  AllReduce, sendCount[1024]          ← 再发 4KB
52.186.477  groupLaunch doLaunches done         ← 下发完整执行
52.186.483  StreamSynchronize stream=170 → 之后再无任何日志（卡死）
```

**ranks1–3（以 rank1 为例）—— 无group区间，按程序序立即下发：**

```Plaintext
51.420.949  AllReduce sendCount[1024]     ← 程序序先 S（比 rank0 开窗早 255ms）
51.422.533  AllReduce sendCount[262144]   ← 再 L
```

### 1\.6 结论

开启 TASK\_QUEUE\_ENABLE=1 时，主线程（TP 域）与背景线程（PP 域）的通信算子会汇总至同一 TaskQueue 线程下发，导致 PP 的 groupsend/recv 之间混入 TP 集合通信算子；随后 HCCL group 按数据量大小对算子重排执行，破坏了与其它 Rank 间的通信序列一致性，最终引发死锁。关闭 TaskQueue 让各线程独立下发即可规避。

---

## 二、GPU / NCCL 有没有这个问题：没有

**核心原因**：GPU / NCCL 没有跨线程的 TaskQueue，所有通信算子均在各自的调用线程内联下发，不会汇聚到同一个线程中混用。 配合 NCCL 严格线程局部（TLS）的 group 状态机，主线程的 TP 集合通信（AG/AR）与后台线程的 PP batch P2P 物理隔离，完全不会出现跨线程算子混用与序列失配死锁。

**结论**：虽然 NCCL 内部在组内生成执行计划时同样会按数据量大小对任务重排，但由于 GPU / NCCL 没有跨线程的 TaskQueue，所有通信算子均在各自调用线程内联下发，不会在同一个消费线程中混用；配合 TLS 隔离的 `ncclGroupDepth` ，后台线程的 P2P group 绝不会混入主线程的 AR/AG。 因此各 Rank 组内重排的集合完全一致，同一份用户代码在 GPU 上不会出现跨线程算子混排、事件提前触发及该形态的死锁问题。

---

## 三、taskqueue 与 per\-stream queue 的影响

### 3\.1 默认配置 `TASK_QUEUE_ENABLE=1` \+ `PER_STREAM_QUEUE=0`：背景线程变进程级

- `OpCommand::RunOpApiV3`（`torch_npu/csrc/framework/OpCommand.cpp:284`）：`TASK_QUEUE_ENABLE != 0` 时把调用打包入队（`enCurrentNPUStream`），由 per\-device 的 consumer 线程（`acl_thread`）代执行；只有 TQ=0 才走 else 分支在发起线程**内联**执行（`OpCommandImpl::RunOpApi`）。

- `ProcessGroupHCCL::groupStart()/groupEnd()`（`torch_npu/csrc/distributed/ProcessGroupHCCL.cpp`，2\.9\.0\.post9 约 6894–6902 行）**也走同一个入口**，所以group区间的开关也被搬到 consumer 上执行。

- `PER_STREAM_QUEUE=0` 时是 per\-device 单队列、单 consumer，于是 HCCL 库的 thread\-local group 栈在这一个线程上被所有调用线程共享：后台线程开窗后，主线程的 tp AllReduce 被同一个 consumer 取走并 append 进这个未关闭的组。

- 完整后果链：**跨线程捕获 → 被捕获 op 的事件提前完成 → ****`groupLaunch`**** 重排 → 与组外对端序列 / COUNT 失配 → consumer 卡死在 ****`HcclGroupEnd`**** 的流同步 → 本 device 队列全部堵死**。

### 3\.2 `PER_STREAM_QUEUE=1`：batch P2P 静默退化为单发

- PSQ=1 时队列键 = stream，每个 stream 一个 consumer。`groupStart()/groupEnd()` 调用 `RunOpApiV3` 时**不传 task\_stream** → 落到**调用线程当前 stream** 的队列；而 `send()/recv()/collective()` 真正下发时传 `&stream`（HCCL 通信 stream）→ 落到**通信 stream** 的队列。

- 两个队列、两个 consumer，而 HCCL group 栈是 thread\-local → group区间内 depth 在发 send 的线程上仍是 0，**12 条 isend 全部单发**，`HcclBatchSendRecv` 不出现。

- 实测（CANN 9\.1\.0，10 step）：`HcclBatchSendRecv*`=0，`HcclSend`/`HcclRecv` 各 576；组group区间 `doLaunches` 空转，12 个 send 在另一线程串行跑约 14ms（PSQ=0 的 batch 约 1ms）。

### 3\.3 `TASK_QUEUE_ENABLE=0`：恢复线程局部语义

- TQ=0 时 `RunOpApiV3` 走 else 分支，HCCL 调用在发起线程内联执行，group 栈恢复真正的 thread\-local：后台线程的group区间只包含自己的 isend，主线程的 tp AllReduce 在group区间内按程序序 S→L **直接执行**，既没有被 append，也没有 groupLaunch 重排的机会。

- rank0 plog 证据（`bg_open_small_large`，pid 1204239，背景线程 tid 1207172）：

```Plaintext
09:14:21.182.348  HcclGroupStart depth=1        [tid 1207172 背景线程]
09:14:21.182.693  HcclSend Finish taskAppend count[1024]   ← 全程唯一一条 taskAppend
09:14:21.183.266  Start to run execute HcclAllReduce       [tid 1204239 主线程] ← S 内联执行
09:14:21.185.646  Start to run execute HcclAllReduce       [tid 1204239 主线程] ← L 内联执行
09:14:21.490.080  HcclGroupEnd depth=0
                  groupLaunch → HcclBatchSendRecvInner sendRecvInfo.size()[1]   ← 组内只有 send
```

- 四组 case 统计一致：`Finish taskAppend=1`、`Start to run execute HcclAllReduce=4`（2 次 warmup \+ 2 次测试）、组内 `sendRecvInfo.size()[1]` 均为 1。

- 注意：`GetPerStreamQueue()` 在 TQ=0 时强制返回 0（`OptionsManager.cpp:677-681`），所以不存在 "TQ=0 \+ PSQ=1" 的组合。

### 3\.4 配置矩阵小结

|配置|group 边界的实际作用域|跨线程裹挟|P2P batching|实测结果|
|---|---|---|---|---|
|TQ=1 \+ PSQ=0（默认）|单 consumer 线程 = 进程级|**会**|生效|`bg_open_small_large` **死锁**|
|TQ=1 \+ PSQ=1|按 stream 分裂到不同 consumer|不会（巧合）|**失效（单发）**|不死锁，但 batch 退化为 12 次单发|
|TQ=0（PSQ 强制 0）|发起线程（真 TLS）|不会|生效|四组 **全 pass**（8/8）|

### 3\.5 规避与修复方向

- **现场规避（已验证）**：设置 `TASK_QUEUE_ENABLE=0`。这是目前验证过的稳定规避手段；代价是关闭了 taskqueue 的下发优化，需评估性能影响。

- **新写法引入**：新接口fuse\_isend\_irecv，在字节版本9\.1\.1 T108；用法和torch\.distributed\.batch\_isend\_irecv的接口完全一致。

- **CANN / HCCL 侧**：在group区间中，通信域管理、集合通信、点对点通信类型的接口不可混用。经过cann的确认是设计的约束，不支持该混用

### 3\.6 约束链接

hccl的约束链接，https://gitcode\.com/cann/hcomm/blob/master/docs/zh/api\_ref/comm\_mgr\_c/HcclGroupStart\.md

