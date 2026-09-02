# TorchWorkHCCL / TorchWorkHCCLQueue 讲解文档

> 讲解对象：
> - `comms/torchcomms/hccl/TorchWorkHCCL.hpp`
> - `comms/torchcomms/hccl/TorchWorkHCCL.cpp`
> - `comms/torchcomms/hccl/TorchWorkHCCLQueue.cpp`
>
> 辅助上下文（算子侧）：`comms/torchcomms/hccl/TorchCommHCCL.cpp`

---

## 1. 一页总览：这三个文件解决什么问题

torchcomms 的所有集合通信算子（all_reduce、broadcast、all_gather……）都是**异步下发**的：调用立刻返回一个 **Work 句柄**，通信在 NPU 上后台执行。这三个文件就是这个"句柄"的实现：

| 文件 | 角色 | 一句话 |
|---|---|---|
| `TorchWorkHCCL.hpp/.cpp` | **单个异步操作的句柄** | 用两个 ACL event（start/end）夹住 HCCL 调用，提供"查询完成状态 / 超时判定 / stream 级 wait"能力 |
| `TorchWorkHCCLQueue.cpp` | **Work 的回收站** | 按 stream 分组的 FIFO 队列，后台线程靠它轮询、回收已完成的 Work，并发现超时/错误 |

三者的协作关系：

```
算子侧 TorchCommHCCL (all_reduce 等)          TorchWorkHCCL              TorchWorkHCCLQueue
─────────────────────────────────          ───────────────            ───────────────────
getOperationStream()  选流
createWork()          创建 ────────────────> 构造：从事件池借 2 个 event
work->recordStart()   HCCL 调用前录事件 ───> start_event_
hcclAllReduce(...)    HCCL kernel 下发
work->recordEnd()     HCCL 调用后录事件 ───> end_event_
enqueueWork()         入队 ──────────────────────────────────────────> per-stream FIFO
return work           返回给用户
                                          wait()   <── 用户调用（stream 级等待）
                                                                    garbageCollect() <── 看门狗线程每秒调
                                                                    finalize()        <── comm 销毁时调
```

---

## 2. 背景知识：为什么需要这套机制

### 2.1 PyTorch 的异步执行模型

在 NPU 上，`hcclAllReduce()` 只是**把 kernel 放进 stream 的命令队列**就返回了，CPU 不等它执行完。所以：

- 算子函数必须立刻返回 → 但用户后续怎么知道结果好了？→ 返回 Work 句柄
- 通信用的输入 tensor 是用户传来的临时对象 → kernel 还没跑，tensor 可能先被释放？→ Work 要**持有 tensor 引用**保活
- 通信卡死了怎么办？→ 需要**超时检测**，而且不能靠阻塞等待（那就退化成同步了）→ 看门狗线程轮询

### 2.2 ACL event：异步完成的通知机制

ACL（Ascend Computing Language，CANN 的运行时层）的 event 是 stream 上的**里程碑标记**：

```
stream:  [op1] [op2] [record event E] [op3] ...
                            │
                            └── E 在它前面的所有 op 都执行完时"触发"(COMPLETE)
```

三个关键 API（由 `HcclApi.hpp` 里的 `AclApi` 抽象，便于单测 mock）：

| API | 作用 |
|---|---|
| `recordEvent(event, stream)` | 在 stream 当前位置打一个标记 |
| `eventQuery(event)` | 非阻塞查询：触发了吗？返回三态 `AclEventStatus{COMPLETE, NOT_READY, ERROR}` |
| `streamWaitEvent(stream, event)` | 让 stream **阻塞在设备侧**直到 event 触发（CPU 不阻塞！） |

`streamWaitEvent` 是理解 `wait()` 的关键：它不是让 CPU 等，而是在 GPU/NPU 的 stream 依赖图里加一条边，CPU 立刻返回。这正是 PyTorch 异步模型的标准做法。

---

## 3. TorchWorkHCCL.hpp：类结构

### 3.1 继承关系

```
c10::intrusive_ptr_target        （引用计数基类，同 c10d::Work）
        │
   TorchWork                     （torchcomms 公共基类：状态机 + hooks，third_party 里）
        │
  TorchWorkHCCL                  （HCCL 后端实现，本文件）
```

`TorchWork` 基类提供（`third_party/torchcomms/comms/torchcomms/TorchWork.hpp`）：

- **状态机**：`std::atomic<WorkStatus> status_`，五种状态：

```
                 recordStart 已下发        start_event 触发
  NOT_STARTED ──────────────────────> INPROGRESS ──────────────┬──> COMPLETED
  (还在 stream 队列里排队)              (kernel 真正开始跑了)      ├──> TIMEDOUT
                                                              └──> ERROR
```

- **生命周期 hooks**：start hook（进入 INPROGRESS 时触发）、end hook（进入终态时触发，保证只触发一次）、wait pre/post hook。外部观测者（比如日志/clog、上层包装）靠 hook 感知状态变化，不用耦合进后端实现。
- 纯虚接口 `wait()`；可覆盖的 `getTimeout()` / `hostSynchronize()` / `waitBlocking()`。
- 注意类注释：**TorchWork 本身不是线程安全的**，方法必须在单线程调用（后面线程模型一节展开）。

### 3.2 成员变量逐个说明

```cpp
std::vector<at::Tensor> inputTensors_;  // 多 tensor 算子的输入保活（all_gather 等）
at::Tensor inputTensor_;                // 单 tensor 算子的输入保活（all_reduce 等）

std::shared_ptr<TorchCommHCCL> comm_;   // 所属通信器（shared_ptr，保证 Work 活着时 comm 不被销毁）
aclrtEvent start_event_;                // HCCL 调用【前】记录 → 状态推进 + 超时计时起点
aclrtEvent end_event_;                  // HCCL 调用【后】记录 → 完成判定 + wait 的等待目标
aclrtStream stream_;                    // 下发 HCCL 的流（注意：不拥有，不负责销毁）

std::chrono::milliseconds timeout_ms_;  // 本次操作的超时阈值

std::optional<std::chrono::steady_clock::time_point> start_completed_time_;
                                        // start_event 触发的时刻，超时从这开始算
```

**为什么需要两个 event？** 这是本文件最核心的设计：

- `end_event_` 触发 ⟺ HCCL kernel 执行完毕 ⟺ 操作完成；
- `start_event_` 触发 ⟺ kernel **开始执行**。它有两个用途：
  1. 区分 `NOT_STARTED`（还在 stream 里排队，这不算超时！）和 `INPROGRESS`（执行中）；
  2. **超时计时起点**。如果从下发时刻开始计时，前面排了一堆大 kernel 时会把正常操作误判为超时；从 kernel 真正开始执行才计时，语义才正确。

**为什么要持有输入 tensor？** HCCL kernel 是异步的，用户可能在下发后立刻让 tensor 离开作用域。Work 持有引用计数，直到确认完成（`checkStatus()` 置 COMPLETED）或用户调用了 `wait()`（stream 依赖已建立）才释放（`inputTensors_.clear()` / `inputTensor_.reset()`）。

### 3.3 两个构造函数重载

```cpp
TorchWorkHCCL(comm, stream, timeout_ms, const std::vector<at::Tensor>&); // 多 tensor
TorchWorkHCCL(comm, stream, timeout_ms, const at::Tensor&);              // 单 tensor
```

单 tensor 重载是为 all_reduce / broadcast 这类最常用算子**避免 vector 堆分配**的小优化。两者唯一区别是存哪个成员。

### 3.4 友元设计

```cpp
friend class TorchCommHCCL;       // 算子侧要调 protected 的 recordStart/recordEnd
friend class TorchWorkHCCLQueue;  // 队列要调 private 的 checkStatus
```

`recordStart/recordEnd/checkStatus` 都不公开：普通用户只应该通过 `wait()`/`status()` 交互，这三个是"框架内部"接口，用友元收窄可见性。

拷贝/移动全部 delete——Work 是带引用计数的不可变实体，语义上就不该被复制。

---

## 4. TorchWorkHCCL.cpp：函数逐一讲解

### 4.1 构造 / 析构 —— 事件池交互

```cpp
TorchWorkHCCL::TorchWorkHCCL(...) : ... {
  start_event_ = comm_->getEvent();   // 从通信器的【事件池】借
  end_event_   = comm_->getEvent();
}

TorchWorkHCCL::~TorchWorkHCCL() {
  if (!comm_) return;                 // comm 已销毁时不归还（池也没了）
  comm_->returnEvent(start_event_);   // 归还回池（池满则销毁）
  comm_->returnEvent(end_event_);
}
```

事件池（`TorchCommHCCL` 侧实现）：`getEvent()` 优先从池里取，池空才 `aclrtCreateEvent`；`returnEvent()` 池没满（上限 `kDefaultMaxEventPoolSize = 1000`）就回收复用，满了就 destroy。**每个通信操作要 2 个 event，高频 all_reduce 下池化避免了反复创建/销毁系统调用的开销。**

### 4.2 recordStart / recordEnd —— 算子侧的"夹逼"

```cpp
void TorchWorkHCCL::recordStart(std::string_view coll_name) {
  ACL_CHECK(comm_->getAclApi(),
            comm_->getAclApi()->recordEvent(start_event_, stream_),
            "Failed to record start event for " << coll_name);
}
void TorchWorkHCCL::recordEnd() { /* 同理，录 end_event_ */ }
```

极其简单：在 `stream_`（下发 HCCL 的那条流）上打标记。它们**只被算子侧调用**，且永远成对出现在 HCCL 调用两侧：

```
stream_: ... [record start_event] [HCCL kernel] [record end_event] ...
```

`ACL_CHECK` 宏：调 ACL 失败时把错误码翻译成可读字符串并抛 `std::runtime_error`。

### 4.3 checkStatus() —— 状态机核心（私有，只被 Queue 调）

这是**唯一推进状态的地方**，逻辑分两步：

```cpp
WorkStatus TorchWorkHCCL::checkStatus() {
  // 0. 已到终态：幂等地直接返回
  if (status() == COMPLETED || ERROR || TIMEDOUT) return status();

  // 第一步：查 start_event_（只查一次，结果缓存在 start_completed_time_）
  if (!start_completed_time_.has_value()) {
    AclEventStatus start_status = eventQuery(start_event_);
    if (start_status == COMPLETE) {
      start_completed_time_ = steady_clock::now();  // 记下超时计时起点
      setStatus(INPROGRESS);                        // 触发 start hooks
    } else if (start_status == ERROR) {
      setStatus(ERROR);
    }
  }
  if (status() == NOT_STARTED || ERROR) return status();  // 还在排队/出错，到此为止

  // 第二步：start 已完成，查 end_event_
  AclEventStatus end_status = eventQuery(end_event_);
  if (end_status == COMPLETE) {
    setStatus(COMPLETED);          // 触发 end hooks
    inputTensors_.clear();         // 完成 → 释放输入 tensor 保活
    inputTensor_.reset();
  } else if (end_status == NOT_READY) {
    // 执行中 → 判超时：当前时间 - start_event 触发时刻 > timeout_ms_
    if (elapsed > timeout_ms_) {
      TC_LOG(ERROR, ...) << "Operation timed out after ... ms";
      setStatus(TIMEDOUT);
    }
  } else {
    setStatus(ERROR);              // 查询本身出错
  }
  return status();
}
```

三个讲解要点：

1. **两段式查询**：先 start 后 end。start 没触发说明 kernel 还在排队（`NOT_STARTED`），此时**不判超时**——排队久不是本次操作的错。
2. **超时 = kernel 执行时长超限**，不是"下发后经过的时间"。`start_completed_time_` 用 `optional` + 只赋值一次实现"记一次起点"。
3. **完成即释放 tensor**：`COMPLETED` 后输入 tensor 引用立刻清掉，缩短生命周期（大模型训练时 tensor 都很大，早释放早省内存）。

注意 `checkStatus()` 是**非阻塞轮询**（eventQuery 不阻塞），这正是看门狗线程能每秒扫一遍所有 Work 的前提。

### 4.4 wait() —— stream 级等待（用户最常调的接口）

```cpp
void TorchWorkHCCL::wait() {
  runWaitPreHooks();

  // 已到终态：直接返回（幂等）
  if (status() == COMPLETED || ERROR || TIMEDOUT) { runWaitPostHooks(); return; }

  // 核心：让【当前 stream】等本 work 的 end_event_
  aclrtStream current_stream = comm_->getCurrentNpuStream();
  ACL_CHECK(..., streamWaitEvent(current_stream, end_event_), ...);

  // 释放输入 tensor 引用
  inputTensors_.clear();
  inputTensor_.reset();

  runWaitPostHooks();
}
```

**为什么这样设计（讲课时重点展开）：**

- `streamWaitEvent` 是**设备侧等待**：CPU 立即返回，只是让当前 stream 后续的 kernel 依赖 `end_event_`。与 PyTorch 全异步的执行模型一致——`work->wait()` 之后用户继续 enqueue 算子，等 stream 真正跑到那里时通信早已完成，**CPU 全程不空转**。
- 对比两种"错误"做法：
  - `eventSynchronize(end_event_)`：阻塞 CPU 直到完成 → 退化成同步调用，性能崩塌；
  - 什么都不做 → 后续算子读到未完成的数据，结果错乱。
- **为什么释放 tensor 也安全**：注释里写明——"The NPU caching allocator manages stream semantics and will not reclaim memory until the stream operations complete"。NPU caching allocator 的内存回收本身遵循 stream 语义：块只有在"记录它被使用的 stream 都执行过"后才会真正复用。而且此时 `end_event_` 依赖已经挂到当前 stream 上了。

### 4.5 hostSynchronize() —— 真·阻塞版本

```cpp
void TorchWorkHCCL::hostSynchronize() {
  aclrtStream current_stream = comm_->getCurrentNpuStream();
  ACL_CHECK(..., streamSynchronize(current_stream), ...);   // CPU 阻塞直到流排空
}
```

用途：对齐 stock `ProcessGroupNCCL` 的 **barrier 语义**——c10d 的 barrier 需要 host 阻塞（基类注释：barrier host-blocks the CPU thread）。`wait()` 是 stream 级、`hostSynchronize()` 是 CPU 级，由上层 `WorkWrapper` 在同步 barrier 时选择调用。

### 4.6 getTimeout()

一行：返回 `timeout_ms_`。看门狗线程统一扫队列时用它判断各 Work 的阈值（不同算子可传不同 timeout）。

---

## 5. TorchWorkHCCLQueue.cpp：Work 的队列与回收

### 5.1 数据结构

```cpp
std::unordered_map<aclrtStream, std::queue<c10::intrusive_ptr<TorchWorkHCCL>>> stream_work_queues_;
std::mutex work_queues_mutex_;
```

**按 stream 分组的 FIFO**。为什么按 stream 分组、为什么 FIFO 就够——见 5.2 的队头性质。

### 5.2 enqueueWork() —— 入队

```cpp
void TorchWorkHCCLQueue::enqueueWork(c10::intrusive_ptr<TorchWorkHCCL> work, aclrtStream stream) {
  std::lock_guard<std::mutex> lock(work_queues_mutex_);
  stream_work_queues_[stream].push(std::move(work));
}
```

算子侧在 `recordEnd()` 之后立刻调用（见第 6 节时序）。注释强调 **"after events have been recorded"**——入队的前提是事件已录好，否则 GC 线程查不到有效状态。

### 5.3 garbageCollect() / garbageCollectLocked() —— 回收核心

```cpp
WorkStatus TorchWorkHCCLQueue::garbageCollectLocked() {
  WorkStatus last_status = COMPLETED;
  auto it = stream_work_queues_.begin();
  while (it != stream_work_queues_.end()) {
    auto& work_queue = it->second;
    while (!work_queue.empty()) {
      auto work = work_queue.front();          // 只看队头！
      WorkStatus status = work->checkStatus(); // 推进状态机
      if (status == COMPLETED) {
        work_queue.pop();                      // 出队，引用计数-1，可能析构、事件回池
      } else if (status == TIMEDOUT || ERROR) {
        return status;                         // 异常立刻上报
      } else {                                 // NOT_STARTED / INPROGRESS
        last_status = status;
        break;                                 // 停止处理本队列
      }
    }
    if (work_queue.empty()) it = stream_work_queues_.erase(it);  // 空队列连 map 项一起删
    else ++it;
  }
  return last_status;
}

WorkStatus TorchWorkHCCLQueue::garbageCollect() {
  std::lock_guard<std::mutex> lock(work_queues_mutex_);
  return garbageCollectLocked();
}
```

**为什么只查队头就够（讲课重点）**：同一条 stream 上的操作是 FIFO 完成的——队头没完成，后面的必然也没完成。所以每个队列只需查询**一个** event 状态，就能安全跳过整条队列。这让 GC 的代价是 O(活跃 stream 数) 而不是 O(挂起 Work 数)。

其他细节：

- 返回值语义：**所有队列里最"落后"的状态**（COMPLETED 表示全部干净；否则返回某个 NOT_STARTED/INPROGRESS/异常）。调用方 `checkWorkQueue()` 拿它更新通信器状态机（TIMEOUT/ERROR → `comm_state_`，后续算子调用直接抛异常）。
- `erase` 用迭代器安全删除空队列，避免迭代器失效。
- TIMEDOUT/ERROR **立即 return**，不再继续扫——错误要尽快上抛，且此时 work 留在队里。
- 线程安全注释：`garbageCollect()` 由**看门狗线程**调用，而 `enqueueWork()` 由**主线程**调用，`work_queues_mutex_` 保护二者竞争。

### 5.4 finalize() —— 销毁前清账

```cpp
WorkStatus TorchWorkHCCLQueue::finalize() {
  std::lock_guard<std::mutex> lock(work_queues_mutex_);
  WorkStatus status = COMPLETED;
  while (!stream_work_queues_.empty()) {
    status = garbageCollectLocked();
    if (status == ERROR || TIMEDOUT || COMPLETED) break;  // 收敛或出错，退出
    // 否则（还有 NOT_STARTED/INPROGRESS）继续循环 —— 忙等残留 Work 完成
  }
  stream_work_queues_.clear();   // 无论状态如何，清空所有队列
  return status;
}
```

通信器 `finalize()` 时（`TorchCommHCCL.cpp:197`）调用，语义：

1. 反复 GC 直到所有 Work 完成（`garbageCollectLocked` 返回 COMPLETED）或出现异常；
2. `clear()` 强制清空队列。**注释里的坑要讲**：clear 之后绝不能再引用任何 Work 对象——否则延长其生命周期，析构时 `returnEvent()` 会访问已经销毁的事件池，造成泄漏或副作用。所以这里 clear 完直接 return 状态值，不碰任何 work。
3. 调用方（`TorchCommHCCL::finalize`）检查返回值：还是 INPROGRESS/NOT_STARTED → 抛 "in progress or not started"（说明有 work 卡住没等到）；TIMEDOUT/ERROR → 抛相应异常。

注意 `finalize` 注释限定**只能主线程调用**（此时看门狗线程已被 join，不存在锁竞争）。

---

## 6. 算子侧视角：一个 all_reduce 的完整生命周期

这三个文件的真正"用户"是 `TorchCommHCCL` 里的十几个集合通信算子。以 `all_reduce`（`TorchCommHCCL.cpp:514`）为例，**所有算子都是同一个五段式模板**：

```cpp
c10::intrusive_ptr<TorchWork> TorchCommHCCL::all_reduce(
    at::Tensor& tensor, const ReduceOp& op, bool async_op, const AllReduceOptions& options) {
  checkInitialized();                      // ① 前置检查
  checkAndAbortIfTimedOutOrError();        //    （内部先做一次 GC，并检查 comm 状态）
  ensureTensorContiguous(tensor);
  checkTensorDevice(tensor);

  aclrtStream stream = getOperationStream(async_op);   // ② 选流 + 建立流依赖
  auto work = async_op
      ? createWork(stream, getOperationTimeout(...), tensor)  // ③ 创建 work（async 才保活 tensor）
      : createWork(stream, getOperationTimeout(...));

  work->recordStart("all_reduce");         // ④a 录 start event
  HCCL_CHECK(hccl_api_, hccl_comm_,
      hccl_api_->allReduce(tensor.data_ptr(), tensor.data_ptr(),  // in-place
                           tensor.numel(), getHcclDataType(tensor),
                           getHcclReduceOp(op), hccl_comm_, stream),
      "HCCL AllReduce failed");            // ④b 下发 HCCL kernel（立即返回）
  work->recordEnd();                       // ④c 录 end event

  enqueueWork(work, stream);               // ⑤ 入队 + sync 模式回桥
  return work;
}
```

send / recv / broadcast / reduce / all_gather(_v/_single) / reduce_scatter(_v/_single) / all_to_all(_v) / barrier / scatter / gather —— 全部是这个模板，只是中间换成对应 `hcclXxx` 调用。

### 6.1 getOperationStream()：CANN 的特殊约束（本移植的关键差异）

`TorchCommHCCL.cpp:1735`，必须重点讲：

```cpp
aclrtStream TorchCommHCCL::getOperationStream(bool async_op) {
  // HCCL kernels must not be issued on an arbitrary user stream on CANN:
  // a collective enqueued on a non-default torch.npu.Stream() never completes
  // (torch_npu's ProcessGroupHCCL likewise never uses the current stream
  // directly -- see getNPUStreamByCurrentType). Always issue on the internal
  // stream and bridge ordering with the current stream through events.
  aclrtStream current_stream = getCurrentNpuStream();
  // 当前 stream 录 dependency_event_，让 internal_stream_ 等它
  ACL_CHECK(..., recordEvent(dependency_event_, current_stream), ...);
  ACL_CHECK(..., streamWaitEvent(internal_stream_, dependency_event_), ...);
  if (!async_op) sync_current_stream_ = current_stream;   // sync 模式记下用户流，等回桥
  return internal_stream_;
}
```

- **约束**：CANN 上把 HCCL kernel 下发到任意用户 stream（非默认 `torch.npu.Stream`）会导致集合通信**永远不完成**。torch_npu 官方的 ProcessGroupHCCL 也不直接用当前流（`getNPUStreamByCurrentType` 重定向到池流）。
- **解法**：HCCL 永远跑在通信器自有的 `internal_stream_` 上，用 event 做**双向桥接**：
  - **正向**（保证输入就绪）：用户当前流录 `dependency_event_` → internal stream 等它 → HCCL kernel 一定看到之前的用户算子结果；
  - **反向**（保证结果可见）：
    - `async_op=true`：由用户调 `work->wait()`，在**用户自己选的时机**把 `end_event_` 挂到当前流；
    - `async_op=false`（同步语义）：`enqueueWork()`（`TorchCommHCCL.cpp:1715`）里发现 `sync_current_stream_ != nullptr`，直接 `streamWaitEvent(用户流, work->end_event_)` 把结果桥回用户流——调用返回后，用户后续 enqueue 的算子自然看到通信结果。

### 6.2 完整时序图

```
 主线程 (CPU)                          internal_stream_ (NPU)                看门狗线程
 ─────────────                        ─────────────────────                ──────────
 all_reduce(t, SUM, async=true)
   │ getOperationStream
   │   record dep_event @cur ───────────┐
   │   internal.wait(dep_event) ────────┼─┐
   │ createWork ←从事件池借 start/end    │ │
   │ recordStart ──────────────────────┼─┼─> [start_event]
   │ hcclAllReduce ────────────────────┼─┼─> [HCCL kernel]
   │ recordEnd ────────────────────────┼─┼─> [end_event]
   │ enqueueWork → workq_[internal]     │ │
   │ return work                        │ │                    (每秒一次)
   │                                    │ │  garbageCollect():
   ▼                                    ▼ ▼   checkStatus() → eventQuery
 work->wait()                       start 触发→INPROGRESS
   │ cur_stream.wait(end_event_)        │
   │ 释放输入 tensor                    end 触发→COMPLETED
   ▼                                    │                                  出队
 (继续 enqueue 后续算子,                └── 用户流后续 kernel 依赖 end_event ──┘
  CPU 不阻塞)                              → 读到通信结果
```

同步模式（`async_op=false`）唯一区别：`enqueueWork()` 里多一步"用户流等 end_event"，用户拿到返回值时语义上已完成（结果对后续同 stream 算子可见，但 CPU 仍不阻塞——除非走 `hostSynchronize`）。

---

## 7. 线程模型与并发

三个并发参与者：

| 线程 | 做什么 | 调到本文件的哪些函数 |
|---|---|---|
| **主线程（用户/算子）** | 下发算子、调 wait | `recordStart/recordEnd`（经算子侧）、`wait()`、`enqueueWork()`（经 `TorchCommHCCL::enqueueWork`） |
| **看门狗线程**（`TorchCommHCCL.cpp:1605`） | 每 1s 醒一次 | `garbageCollect()` → 各 Work 的 `checkStatus()` |
| （销毁时）主线程 | `comm->finalize()` | `finalize()`（先 join 看门狗再调） |

关键约束与保证：

1. **看门狗线程不能做任何 HCCL 调用**（`TorchCommHCCL.cpp:1603` 注释），它唯一能碰设备的就是 `checkStatus()` 里的 `eventQuery`。所以超时检测路径完全建立在 ACL event 轮询上——这就是本套机制存在的直接原因。
2. `work_queues_mutex_` 只保护 **map/queue 容器结构**，不保护 Work 对象内部。`TorchWork` 基类声明非线程安全，但本设计的**意图**是字段级无共享：`checkStatus()`（看门狗）写 `status_`（atomic）、`start_completed_time_`；`wait()`（主线程）只读 `status()` 和 `end_event_`。有一个**窄窗口的理论竞争**要心里有数（也是 NCCL 原版固有的）：`checkStatus()` 在置 COMPLETED 后会 clear 输入 tensor，而 `wait()` 在读到 INPROGRESS 时也会 clear——若两线程恰好同时走到各自的 clear，对 `std::vector` 是并发写。实践中窗口极小且与上游行为一致；如果被追问，可以坦承这是继承自 NCCL 版的已知瑕疵，修法是给 tensor 释放单独加锁或只在单侧释放。
3. 看门狗发现 TIMEOUT/ERROR 时：置 `comm_state_`，若 `abort_process_on_timeout_or_error` 则跑 abort hooks 后 `::abort()` 整个进程（训练任务 fail-fast）；否则后续算子调用在 `checkAndAbortIfTimedOutOrError()` 里抛异常。
4. HCCL 没有 abort/revoke API（`isAbortSupported() = false`），所以"取消"只能靠进程级 abort 或异常上报，队列里卡住的 work 交由 `finalize()` 强制清理。

---

## 8. 与 NCCL 原版的对照（移植视角）

本目录是 Meta torchcomms NCCL 后端 → 华为 HCCL 的移植。三个文件的对应关系和差异：

| NCCL 原版 | HCCL 移植 | 差异 |
|---|---|---|
| `cudaStream_t` | `aclrtStream` | 类型替换 |
| `cudaEventRecord` | `aclrtRecordEvent`（经 `AclApi::recordEvent`） | API 形状略不同 |
| `cudaEventQuery` 返回 `cudaSuccess / cudaErrorNotReady / 其他` | `AclEventStatus{COMPLETE, NOT_READY, ERROR}` | ACL 把 (错误码, 事件状态) 二元组折叠成三态枚举，`eventQuery` 封装在 `AclApi` 里 |
| `cudaStreamWaitEvent(s, e, 0)` | `aclrtStreamWaitEvent(s, e)` | 无 flags 参数 |
| `getCurrentCUDAStream(device)` | `c10_npu::getCurrentNPUStream(device).stream()` | 经 `TorchCommHCCL::getCurrentNpuStream()` 封装 |
| CUDA graph capture 检查（ctor 里 "If not in graph capture mode"、`syncCurrentStreamIfNotCapturing`） | **未移植** | HCCL 版不支持 graph capture：事件总是创建/记录/同步，`hostSynchronize` 直接 `streamSynchronize` |
| `recordFunction`（profiler 集成）、`TracingGuard` | **未移植** | `recordStart(coll_name)` 只剩录事件 + 错误信息里带上算子名；追踪/性能剖析钩子留空 |
| `TorchWorkNCCLQueue` | 逐行等价移植 | 数据结构、GC 算法、finalize 语义完全一致 |

此外一个**架构级差异**：NCCL 版可以直接在用户当前 stream 上下发通信；HCCL 版因为第 6.1 节的 CANN 约束，改为"internal stream + 事件双向桥接"，因此多了 `dependency_event_`、`sync_current_stream_` 这套机制（这部分在 `TorchCommHCCL` 里，但讲 Work 时必须提到，因为它决定了 `stream_` 成员指向谁）。

---

## 9. 讲课 Q&A 预案

**Q1：wait() 为什么不用 eventSynchronize 阻塞等？**
A：那会阻塞 CPU、退化成同步调用。`streamWaitEvent` 把等待放进设备侧 stream 依赖图，CPU 立即返回，与 PyTorch 异步模型一致；只有 barrier 这类需要 host 语义的场景才用 `hostSynchronize()`。

**Q2：超时从什么时候开始算？为什么？**
A：从 `start_event_` 触发（kernel 真正开始执行）开始，记录在 `start_completed_time_`。若从下发时刻算，stream 前面排队的其他 kernel 会被误算进本操作的耗时。

**Q3：GC 为什么只查每个队列的队头？**
A：同一 stream FIFO 完成，队头未完则后面必然未完。查询代价 O(活跃 stream 数)。

**Q4：inputTensors_ 什么时候释放？会不会提前释放？**
A：两条路径——`checkStatus()` 发现 COMPLETED 时，或用户 `wait()` 之后。wait 路径安全因为：end_event 依赖已挂上用户流，且 NPU caching allocator 的内存复用遵守 stream 语义，不会在 stream 操作完成前把内存给别人用。

**Q5：两个线程同时操作同一个 Work（主线程 wait、看门狗 checkStatus）安全吗？**
A：容器由 mutex 保护；Work 对象层面按"字段级无共享"设计（status_ 是 atomic）。诚实的补充：输入 tensor 的释放在两条路径（checkStatus 完成时 / wait 返回前）都会做，存在窄窗口的理论竞争——该问题 NCCL 原版同样存在，属于继承的已知瑕疵，可作后续加固点。

**Q6：为什么 HCCL 版一定要 internal stream？**
A：CANN 上把 HCCL kernel 发到非默认用户 stream 会导致集合通信永不完成（torch_npu 官方实现也规避这一点）。所以统一发 internal stream，用 `dependency_event_`（正向）和 `end_event_`/`wait()`（反向）桥接与用户流的顺序。

**Q7：finalize() 里 clear() 之后再返回状态，为什么强调不能持有 work 引用？**
A：clear 是最后一次引用释放点；之后任何对 work 的访问都可能让对象"复活"到 comm 析构之后，其析构会 `returnEvent()` 触碰已销毁的事件池 → 泄漏/UAF。

**Q8：事件池上限 1000，满了怎么办？**
A：`returnEvent()` 发现池满直接 `destroyEvent` 销毁，池只是性能优化不是正确性依赖。

---

## 10. 一句话总结（收尾用）

> `TorchWorkHCCL` 用一对 ACL event 把"一次异步 HCCL 调用"变成可查询、可等待、可判超时的对象；`TorchWorkHCCLQueue` 把这些对象按 stream 排成 FIFO，让一条只允许做 eventQuery 的看门狗线程以最小代价完成回收与故障发现；算子侧的十几个集合通信函数全部复用同一个五段式模板（选流→建 work→recordStart→HCCL 调用→recordEnd→enqueue），并靠事件桥接解决 CANN "HCCL 不能上任意用户流"的平台约束。
