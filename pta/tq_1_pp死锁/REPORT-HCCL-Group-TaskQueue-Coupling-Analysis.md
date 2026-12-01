# PTA 中 HCCL Group（Coalescing）与 TaskQueue 耦合问题深度分析报告

- **整理日期**：2026-11-28
- **适用场合**：部门技术汇报与架构评审（聚焦 TaskQueue 与 HCCL Group 耦合机制拆解及根因定位，暂不引入侵入式重构）
- **涉及代码基线**：`Ascend/pytorch`（`v2.10.0` / `v2.11.0` / `v2.12.0` / `master`）、`CANN 9.1.0` / `CANN 9.2.0`
- **关联事件**：
  1. PR `#49451` / `#49452` / `#49453` / `#49454`：多机多卡 / 非默认卡映射下 `startCoalescing` 选卡错配问题
  2. 字节客户现场问题：PP 后台线程 + TP 主线程并发下 HCCL Group 误裹挟死锁（`PP叠加TP死锁问题分析`）
  3. 社区 / CI 回归：`test_stage.py` 与 `test_schedule_multiproc.py` 两个 PP 用例在 CANN 9.2 下首轮 P2P 死锁

---

## 1. 核心结论（Executive Summary）

> **一句话原因**：HCCL 要求一次批量通信里的 `HcclGroupStart`、组内算子和 `HcclGroupEnd` **必须在同一个线程里成对执行，且中间不能混进别的通信**；但默认开启 TaskQueue（`TASK_QUEUE_ENABLE=1/2`）后，PTA 把这一整套操作拆成了多条独立任务，按“当前卡号”分别扔给每张卡各自的后台消费线程（`acl_thread`）去执行，结果把原本成对的操作要么**拆散了**，要么**混在一起了**。

具体表现为两类典型问题：
1. **该在一起的被拆散了（1 个线程拆到 2 个后台线程）**：
   - `startCoalescing()` 阶段拿不到张量卡号，只能去猜卡（老逻辑按 `rank % 卡数` 猜，PR `#49451~#49454` 按 `current_device()` 猜）。一旦猜的卡号和后面张量实际所在的卡号不一致，`GroupStart` 会进 A 卡的后台线程，而通信算子和 `GroupEnd` 进了 B 卡的后台线程。B 卡线程根本没调用过 `GroupStart`，执行 `GroupEnd` 时直接报错（`ret=5`）并卡死 → **对应问题 ①（多机/反序绑卡）和问题 ③（PP 用例未调 `set_device` 默认落到 0 卡）**。
2. **不该在一起的被混在一起了（2 个业务线程挤进 1 个后台线程）**：
   - 每张卡只有 1 个后台消费线程。当后台线程打开 PP 的 Group 窗口还没关闭时，主线程发出的 TP `AllReduce` 也被塞进了这同一个后台线程，被误裹进了 PP 的 Group；随后 HCCL 在 `GroupEnd` 时按数据量重排（大包先发、小包后发），和其他卡的顺序对不上，直接死锁 → **对应问题 ②（字节客户 PP+TP 并发死锁）**。

**共性验证**：关掉 TaskQueue（`TASK_QUEUE_ENABLE=0`）后，不再转交给后台消费线程，哪个 Python 线程调的接口就在哪个线程里直接执行——Start 和 End 天然在同一线程（不会拆散），主线程和后台线程也各自执行（不会混在一起），因此三个问题全部消失。

| 编号 | 问题现象 | 本质原因 | 触发条件 | `TASK_QUEUE_ENABLE=0` |
| :---: | :--- | :--- | :--- | :---: |
| **①** | 多机/偏移/反序绑卡报 `HcclGroupEnd: not in a group call (ret=5)` | **拆散了**：Start 和 End 进了不同卡的后台线程 | `global_rank % visible_devices != tensor.device` + `TQ=1` | 通过 |
| **②** | 字节客户 PP 后台线程 + TP 主线程死锁（`bg_open_small_large`） | **混一起了**：主线程 TP 被塞进后台线程的 PP Group 并重排 | `TQ=1` + 后台线程开 PP 窗口期间主线程发 TP 小→大 AllReduce | 通过（8/8） |
| **③** | PP 用例 `test_stage.py` / `test_schedule_multiproc.py` 挂死 | **拆散了**：首次 Start 落到 0 卡线程，End 落在 `rank` 卡线程 | 未传 `device_id`、未调 `set_device`，`#49451~#49454` 用 `current_device()` 首轮落 0 卡 + `TQ=1` | 通过（34/34） |

---

## 2. PTA 现状实现深度拆解

### 2.1 TaskQueue 的设计原理、线程模型与路由规则（核心根源）

本次三类问题的本质并不是单个通信算子写错，而是 **PTA 的 TaskQueue 机制与 HCCL Group 的线程约束在现有实现下天然冲突（几乎是“二选一”的互斥关系）**。下面从源码完整拆解 TaskQueue 的工作机制：

#### 1. 为什么 PTA 要引入 TaskQueue？
在 Ascend 平台上，Host 侧算子参数拼装、ACL/OpApi 下发有一定 CPU 开销。为了避免 Python 主线程被同步下发拖慢，PTA 在 Host 侧引入了经典的**“生产者-消费者”异步任务队列（TaskQueue）**：
- **生产者（Python 调用线程）**：只负责把待执行的算子/HCCL 闭包打包写入内存环形队列，写完立刻返回，继续跑下一行 Python 代码；
- **消费者（C++ 后台线程 `acl_thread`）**：在后台持续从队列中取出任务，真正调用底层 ACL / HCCL C API 下发到 NPU 硬件流。

#### 2. 开关与默认值（`torch_npu/csrc/core/npu/register/OptionsManager.cpp:687-709`）
- `OptionsManager::GetTaskQueueEnable()` 默认返回 **`1`**（`0` 关闭、`1` 开启、`2` 空队列轮询优化）；
- 只有显式配置 `TASK_QUEUE_ENABLE=0` 或开启 `ASCEND_LAUNCH_BLOCKING=1` 时，才会关闭 TaskQueue。

#### 3. 队列结构与消费线程模型（`torch_npu/csrc/core/npu/NPUQueue.cpp:177, 926-963`）
- **队列按卡分配（per-device），不是按业务线程分配**：每张 NPU 卡对应一个全局 `default_streams[device_index].repo`（`Repository`，容量 `kQueueCapacity = 4096` 的环形缓冲区）；
- **每张卡只有 1 个后台消费线程**：`Repository::InitRepo(device_id)` 会为该卡拉起 **唯一 1 个 OS 消费线程 `acl_thread`**（入口函数 `StartConsume`）：
  ```cpp
  void StartConsume(Repository* repo, c10::DeviceIndex device_id) {
      SetThreadType(ThreadType::ACL_THREAD);
      SetThreadAffinity(device_id);
      c10_npu::SetDevice(device_id); // 永久绑定到这张 NPU 卡
      while (repo->GetStatus() != CAN_EXIT && repo->GetStatus() != ERROR_EXIT) {
          repo->Dequeue();           // eventfd 唤醒 -> ReadQueue() -> ExecFuncOpApi() 执行闭包
      }
  }
  ```
- **关键特征**：
  - 同一张卡上，**无论有多少个 Python 线程往里发任务，最终全都挤在这 1 个 `acl_thread(dev)` 线程里串行执行**；
  - 不同卡之间，**卡 0 的 `acl_thread(0)` 和卡 1 的 `acl_thread(1)` 是两个完全独立的 OS 线程**，彼此的线程局部存储（TLS）完全隔离。

#### 4. 任务派发与路由规则（`OpCommand.cpp:281-322` → `NPUStream.cpp:739-782`）
PTA 中所有 HCCL 通信接口（包括 `hcclGroupStart`、`hcclGroupEnd`、`HcclSend/Recv`、`HcclAllReduce` 等）都统一走 `OpCommand::RunOpApiV3`：
```cpp
void OpCommand::RunOpApiV3(const string &op_name, const PROC_FUNC &func,
                           bool sync, c10_npu::NPUStream *task_stream) {
    auto stream = c10_npu::getCurrentNPUStream();
    if (!stream.isSyncLaunchStream() &&
        c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
        // 1. 开启 TQ：打包成 EXECUTE_OPAPI_V2，device_index 固定传 -1！
        c10_npu::queue::QueueParas params(EXECUTE_OPAPI_V2, ...);
        c10_npu::enCurrentNPUStream(&params, -1, task_stream);
    } else {
        // 2. 关闭 TQ（TQ=0）：不入队，直接在当前 Python 调用线程同步执行！
        OpCommandImpl::RunOpApi(op_name, func);
    }
}
```
接着在 `enCurrentNPUStream` 中决定把任务塞进哪张卡的队列：
```cpp
void enCurrentNPUStream(void* cur_paras, c10::DeviceIndex device_index,
                        NPUStream *task_stream) {
    if (device_index == -1) {
        device_index = current_device(); // 关键路由依据：调用线程当前的 NPU 卡号！
    }
    // 投递到对应卡的唯一环形队列（由 acl_thread(device_index) 消费）
    default_streams[device_index].repo->Enqueue(cur_paras);
}
```
**这两段代码揭示了最核心的路由机制**：
- 只要 `TASK_QUEUE_ENABLE != 0`，**调用线程当时的 `current_device()` 直接决定了这条 HCCL API 会被送到哪个 OS 线程（`acl_thread`）执行**；
- 只要 `TASK_QUEUE_ENABLE == 0`，队列被绕过，**哪个 Python 线程调用，就在哪个线程里直接同步执行**。

#### 5. 为什么现有实现下 TaskQueue 与 HCCL Group 几乎只能“二选一”？

| 维度 | TaskQueue 的设计假设 | HCCL Group 的运行约束 | 冲突结果 |
| :--- | :--- | :--- | :--- |
| **任务独立性** | 假设队列里每条任务都是**独立、无状态的单算子**，可以逐条拆开异步入队 | `GroupStart → N 个算子 → GroupEnd` 是**跨算子的强状态事务**，不能拆散或插队 | 拆成 `N+2` 条任务入队后，事务边界彻底失控 |
| **卡号与线程关系** | **卡号决定线程**：`current_device()` 变了，就会路由到另一个 `acl_thread` | **同一组必须同线程**：Start、冷建域临时 End/Start、End 必须命中同一个 OS 线程的 TLS 栈 | 只要 Start 猜卡与张量真实卡不一致，1 个线程的操作被**拆散**到 2 个消费线程 → `ret=5` 死锁（问题 ①、③） |
| **多线程并发** | **多对一汇聚**：同卡上所有业务线程共享 1 个 `acl_thread` 顺序消费 | **严禁跨业务混入**：Group 窗口打开期间，同一线程内不能混入其他 PG/其他类型的通信 | 主线程 TP 与后台线程 PP 被**混进**同一消费线程，TP 算子误入 PP 组并重排 → 序列失配死锁（问题 ②） |

- **要保 TaskQueue（现有拆分入队架构）**：Group 的线程隔离与成对闭合语义就无法保证；
- **要保 HCCL Group 语义（如设 `TASK_QUEUE_ENABLE=0`）**：就只能放弃 TaskQueue 的异步下发优化。

**开启 vs 关闭 TaskQueue 下的“业务线程 → 实际执行线程”映射拓扑**：

```mermaid
flowchart LR
    subgraph M1["开启 TaskQueue：TASK_QUEUE_ENABLE=1/2（每卡 1 个共享后台线程）"]
        T1["Python 主线程 (TP)"] --> Q0["repo[dev 0] (4096 环形队列)"]
        T2["Python 后台线程 (PP)"] --> Q0
        Q0 --> C0["acl_thread(0) —— 2 个业务线程混进 1 个线程，共享 Group 栈"]
        T3["Python 单线程 (Start 猜卡 0，End 用张量卡 1)"] -->|"current_device=0"| Q0
        T3 -->|"tensor device=1"| Q1["repo[dev 1]"] --> C1["acl_thread(1) —— Start/End 被拆散到 2 个线程 -> ret=5"]
    end

    subgraph M2["关闭 TaskQueue：TASK_QUEUE_ENABLE=0（调用线程同步直调）"]
        T5["Python 主线程"] --> E5["主线程直接执行（独立 TLS）"]
        T6["Python 后台线程"] --> E6["后台线程直接执行（独立 TLS）"]
    end
```

---

### 2.2 HCCL Group（Coalescing）在 PTA 中的实现要点（简述）

HCCL Group 在 PTA 中的实现只需抓住以下 **3 个直接与 TaskQueue 冲突的环节**：

```text
dist.batch_isend_irecv (A2/A3, CANN>=9.0)
  -> _coalescing_manager(group, device=npu:rank)
     ├─ 1. group._start_coalescing(device) -> ProcessGroupHCCL::startCoalescing()  [跨 C++ 虚接口丢失 device.index()，只能猜卡并入队 hcclGroupStart]
     ├─ 2. 块内 isend/irecv -> pointToPoint() -> 若首次建域则 createHCCLComm()     [按张量真实卡 devices[0] 入队临时 GroupEnd/Start 与各通信算子]
     └─ 3. group._end_coalescing(device)   -> ProcessGroupHCCL::endCoalescing()    [按张量真实卡 devices[0] 裸调 SetDevice 并入队 hcclGroupEnd]
```

1. **入口丢卡号，只能猜卡提前发 `GroupStart`**：Python 侧 `_batch_isend_irecv`（`torch_npu/distributed/distributed_c10d.py:155-197`）其实已经拿到真实张量卡 `npu:rank`，但调用 PyTorch 原生 `c10d::ProcessGroup::startCoalescing(device)` 时只用 `device.type()` 找后端，调无参 `Backend::startCoalescing()` 时 **`device.index()` 被丢弃**。`ProcessGroupHCCL::startCoalescing()`（L7338）被迫靠猜卡（老方案 `global_rank % numNPUs`，PR `#49451~#49454` 改为 `current_device()`）并立刻把 `hcclGroupStart` 入队。
2. **一次 Group 被拆成多条独立任务逐条入队**：`startCoalescing()` 单独入队 `GroupStart`；首次冷建域 `createHCCLComm()`（L3432-3450）按张量真实卡 `devices[0]` 单独入队临时 `GroupEnd` / `GroupStart`；组内各通信算子（`pointToPoint` / `collectiveCoalesced` / `collective`，以及 `gather`/`scatter`/`alltoall` 内部循环）各自单独走 `RunOpApiV3` 入队；最后 `endCoalescing()` 再单独入队 `GroupEnd`。**只要猜的卡与张量卡不同，首次冷建域的临时 `GroupEnd` 就会立刻触发 `ret=5`**。
3. **`endCoalescing()` 副作用与空区域缺口**：非空分支（L7406）裸调 `SetDevice(device.index())`（无 RAII guard，会永久改写进程 `current_device()`）；空区域或仅含通用 `collective()` 的分支（L7362）不登记 `coalescedComm_`，直接按当前 `current_device()` 调 `groupEnd()`，进一步放大跨卡错配。

---

### 2.3 核心设计错位：三层状态作用域割裂

PTA 当前的 Group 状态分散在三个不同步的作用域中：
- **C++ 计数（`hcclActiveGroupCounter_`）**：属于**调用线程 TLS**；
- **PG 元数据（`coalescing_state_` / `coalescedDevice_` / `coalescedComm_`）**：属于 **PG 实例成员**（跨线程共享）；
- **HCCL 真实状态（`groupDepth` / `taskAppend`）**：落在 **TaskQueue 消费线程 TLS（`acl_thread`）**。

**本质冲突**：TaskQueue 在“调用线程”和“消费线程”之间既会**跨线程汇聚（多→1）**，也会**按卡劈裂（1→多）**，导致三层状态彻底错位。

---

### 2.4 历史演进与源头定性：为什么是 PTA 机制冲突，而非 HCCL 的问题？

#### 1. `startCoalescing()` 5 次 PR 历史演进因果表

| 时间 / PR | 代码改了什么 | 触发背景与真实因果 |
| :--- | :--- | :--- |
| **2026-01-06**<br>PR `!28831` (`0a6c1e6ed3`) | 新增 `startCoalescing()`，**不调 `set_device`**，直接走 `RunOpApiV3("hcclGroupStart")` 进 TaskQueue | 照搬上游 `ProcessGroupNCCL` 写法，但套进了 PTA 的 TaskQueue。当时旧版 HCCL 的 `groupDepth` 是**进程级全局变量**，所以 `Start` 进 0 卡线程、`End` 进 `rank` 卡线程也“碰巧能对上”，**架构冲突被掩盖了 4 个多月** |
| **2026-05-26**<br>PR `!36126` (`d09ccec547`) | 在 `startCoalescing()` 里加上 `set_index(getDeviceForRank(getRank()))` | **导火索**：该 PR 描述直接指出——*“HCCL 把一个计数变量的作用范围改成了线程内（TLS），暴露了线程混乱问题”*。HCCL 向 NCCL 对齐后，不调 `set_device` 落到 0 卡线程立刻报错；当时未解耦 TaskQueue，而是打了**第 1 个猜卡补丁**（按组内 `rank` 猜卡） |
| **2026-06-24**<br>PR `!39053` (`1db1f9e430`) | 改成 `set_index(getDeviceForRank(groupRanks()[getRank()]))` | 第 1 个补丁在**子通信域**炸了（子组内 `rank` ≠ 全局 `rank`，issues `#2455` / `#2429`）；于是打了**第 2 个猜卡补丁**（按全局 `rank % visible_devices` 猜卡） |
| **2026-11-12**<br>PR `!49451~#49454` | 改成 `boundDevice ? boundDevice->index() : c10_npu::current_device()` | 第 2 个补丁在**多机不等卡 / 偏移 / 反序绑卡**炸了（`global_rank % N` 依然算错卡）；于是打了**第 3 个猜卡补丁**，结果在**不传 `device_id` 且不调 `set_device` 的 PP 用例**上首轮又退回到了 0 卡线程（重演 `!36126` 之前的问题） |
| **2026-11-18 ~ 11-28**<br>字节 PP+TP 死锁 & 回退 `!49451~#49454` | 回退到 `!39053` 版本保 PP 用例 | 同时字节客户多线程 PP+TP 死锁证明：**就算卡号 100% 猜对了，只要还走每卡唯一的 `acl_thread` 拆条入队，多线程并发一样会把 TP 算子裹进 PP 组并重排死锁** |

#### 2. 为什么说源头是 PTA 的机制冲突，而不是 HCCL 的问题？

1. **HCCL 把 `groupDepth` 改成 `thread_local` 本身是合理的**：
   - 上游 NCCL 的 `ncclGroupDepth` 从设计之初就是 `thread_local`，否则多线程并发下进程级全局计数本身就不安全；
   - HCCL 这一次收敛**不是引入了 bug，而是撤掉了“进程级全局变量”的遮羞布**，让 PTA 早就存在的“把一个 Group 拆成多条任务扔给不同/共享 `acl_thread`”的问题浮出水面。
2. **在 PTA 现有架构下，“猜卡补丁”在数学上无解**：
   - 只要 `startCoalescing()` 还在拿到张量之前就立刻通过 TaskQueue 异步入队 `hcclGroupStart()`，它就**必须猜卡号**（因为 PyTorch 原生 `Backend::startCoalescing()` 无参不传 `device`）；
   - 而**没有任何一个猜卡公式**能同时满足“子通信域 + 多机不等卡 + 反序/偏移绑卡 + 不调 `set_device`”全部场景——所以 `!36126 → !39053 → !49451` 连续三轮修补必然按下葫芦浮起瓢。
3. **即便完全不涉及猜卡，多线程冲突也依然存在**：
   - 字节 PP+TP 死锁里卡号完全正确，但因为单卡只有 1 个 `acl_thread`，拆条入队导致主线程 TP 算子撞进后台线程未关闭的 PP Group，同样是 **TaskQueue 拆条入队 × HCCL Group** 的直接后果。

> **源头定性**：HCCL 改成线程局部计数只是“照妖镜”，真正从源头埋雷的是 `!28831` 把 HCCL Group 直接拆条塞进 per-device TaskQueue；后续 `!36126 → !39053 → !49451` 三次修补反复踩坑，本质都是试图用“猜卡补丁”去兜一个架构层面的机制冲突。

---

## 3. 三大问题逐一复盘与实测证据

### 3.1 问题一：多机多卡 / 非默认卡映射报错（PR `#49451`–`#49454` 原需求）

- **典型场景**：
  - 双机各可见 16 卡、每机仅启动 8 进程（节点 2 全局 rank 8~15，实际使用本地卡 0~7）；
  - 或单机可见 4 卡使用后两卡 `(2, 3)` / 反序绑卡 `(1, 0)` / 子通信域非连续映射。
- **失败机理（同线程按卡劈裂）**：
  - 老代码 `startCoalescing()` 按 `global_rank % visible_device_count` 推卡：例如双机节点 2 的 rank 8 算出 `8 % 16 = 8`（实际卡 0），反序测试的 rank 0 算出 `0 % 2 = 0`（实际卡 1）；
  - `hcclGroupStart()` 进入 **错误卡（如卡 0）的 `acl_thread`**；
  - 随后的首次建域 `createHCCLComm()` 或 `endCoalescing()` 按张量真实卡（如卡 1）下发 `hcclGroupEnd()`，落到 **卡 1 的 `acl_thread`**；
  - CANN 9.2 将 HCCL group 计数改为 `thread_local` 后，卡 1 线程的 `groupDepth == 0`，直接返回 `ret=5`：
    ```text
    [ERROR] HCCL: HcclGroupEnd: not in a group call. Didn't call HcclGroupStart before.
    [ERROR] APP : OpParamMaker.cpp:ExecFuncOpApi:684: "[PTA]:Custom hand fail! name=hcclGroupEnd, ret=5"
    [ERROR] APP : NPUQueue.cpp:ReadQueue:512: "device = 1, write_idx = 4, read_idx = 3, status = 1, ret = 5"
    ```

---

### 3.2 问题二：字节客户 PP 后台线程 + TP 主线程死锁（`PP叠加TP死锁问题分析`）

- **业务形态**：单进程内多线程并行——**主线程**执行 TP 域集合通信（AllReduce / AllGather），**后台线程**执行 PP 域的 `batch_isend_irecv`（进入 `_coalescing_manager`）。
- **失败机理（跨线程汇聚 + 组内重排 + 不对称捕获）**：

```mermaid
sequenceDiagram
    participant BG as rank0 后台线程 (PP组)
    participant Main as rank0 主线程 (TP组)
    participant Q as rank0 卡 0 唯一 acl_thread (TQ=1)
    participant Peers as ranks1~3 (无后台窗口)

    BG->>Q: Enqueue HcclGroupStart (pp[0])
    BG->>Q: Enqueue HcclSend (payload)
    Note over Q: acl_thread 上 groupDepth >= 1，后续算子全部被 taskAppend！
    Main->>Q: Enqueue TP AllReduce S (4KB)
    Main->>Q: Enqueue TP AllReduce L (1MB)
    Note over Main: Work 的 EndEvent 提前 record 到空流，主线程误以为完成继续跑
    BG->>Q: Enqueue HcclGroupEnd (pp[0])

    Note over Q: groupLaunch 按数据量重排：先发 L(1MB)，再发 S(4KB)！
    Note over Peers: 无窗口，按程序序先发 S(4KB)，再发 L(1MB)！
    Q--xPeers: TP 通信子第 1 个 op 尺寸失配 (1MB vs 4KB) → 永久互等死锁！
```

- **实测证据**（`matrix_bg_ar.py`，Ascend 910B2 × 8，CANN 9.1.0-T101 / 9.2.0-beta.2）：
  - **rank0 HCCL plog**：`taskAppend` 顺序为 `4KB (51.677.904) → 1MB (51.678.241)`，但 `HcclGroupEnd` 的 `groupLaunch` 实际下发顺序为 `1MB (52.180.380) → 4KB (52.184.539)`；而 `ranks1~3` 无窗口，已按 `4KB → 1MB` 下发；
  - **gdb 抓栈**：rank0 的 `acl_thread` 卡死在 `HcclGroupEnd → hcclStreamSynchronize`（连带堵死本卡整个 TaskQueue），ranks1~3 主线程卡死在 `npuSynchronizeDevice`；
  - **四格对照矩阵**：

    | Case | TP 程序序 | rank0 发起位置 | `TQ=1`（默认） | `TQ=0` |
    | :--- | :---: | :--- | :---: | :---: |
    | `bg_open_small_large` | S → L | 均在 PP 窗口内 | **死锁（stalled）** | **PASS（8/8）** |
    | `bg_open_large_small` | L → S | 均在 PP 窗口内 | PASS | PASS |
    | `bg_split_small_large` | S → L | S 在窗前、L 在窗内 | PASS | PASS |
    | `bg_closed_small_large` | S → L | 均在窗前 | PASS | PASS |

  - **关键澄清**：
    1. 并非“P2P 与 collective 混用必死”，而是 **跨线程误捕获（TQ=1） + 组内按数据量重排 + 仅部分 rank 被捕获（不对称）** 三条件同时成立导致死锁；
    2. CANN 侧已明确 [HcclGroupStart 约束文档](https://gitcode.com/cann/hcomm/blob/master/docs/zh/api_ref/comm_mgr_c/HcclGroupStart.md)：Group 区间内**不支持通信域管理、集合通信、点对点通信混用**；
    3. `TQ=0` 时 plog 证实后台线程（`tid 1207172`）与主线程（`tid 1204239`）各自内联执行，组内仅有 1 条 `HcclSend`，TP 严格按 `S → L` 直发，4 组全部 8/8 通过。

---

### 3.3 问题三：PP 用例 `test_stage.py` 与 `test_schedule_multiproc.py` 死锁

- **触发链条**：
  1. PR `#49451`–`#49454` 为解决 **问题 ①**，将 `startCoalescing()` 的选卡逻辑改为：
     ```cpp
     const auto boundDevice = getBoundDeviceId();
     const auto startDevice = boundDevice ? boundDevice->index() : c10_npu::current_device();
     ```
  2. `test_stage.py` 和 `test_schedule_multiproc.py` 继承自 PyTorch 原生 `MultiProcContinuousTest`，在 `_init_pg()` 初始化 HCCL 时**既未传 `device_id`，也未调用 `torch.npu.set_device(rank)`**，仅在创建模型/张量时指定 `device=torch.device("npu", self.rank)`；
  3. 于是每个新进程刚启动时：`boundDevice == nullopt`，`current_device() == 0`；
  4. 首次执行 `schedule.step()` → `dist.batch_isend_irecv()` → `_coalescing_manager(device=npu:rank)` → 跨 C++ 接口丢失 `device.index()` → `startCoalescing()` 在 **rank 1/2/3 上全部算出 `startDevice = 0`**，将 `hcclGroupStart()` 投递到 **0 卡 TaskQueue 线程**；
  5. 随后的 `createHCCLComm()` / `pointToPoint()` / `endCoalescing()` 均切到张量真实卡 **`rank` 卡 TaskQueue 线程**下发 `hcclGroupEnd()` → 首轮通信当场报 `HcclGroupEnd ret=5`，整组进程卡死直至 120s watchdog 超时。

- **实测抓包证据**（`179.174.1.2` `cxy-pta`，`torch_npu 2.10.0` + `cann_9.2.0` + `TASK_QUEUE_ENABLE=0` 注入调试打印运行全量 34 用例）：
  ```text
  [DEBUG startCoalescing] rank=0 boundDevice=-1 current_device=0 startDevice=0
  [DEBUG startCoalescing] rank=1 boundDevice=-1 current_device=0 startDevice=0   <-- rank=1 新进程第 1 次落到卡 0！
  [DEBUG endCoalescing]   rank=0 coalescedDevice=0 current_device_before_set=0
  [DEBUG endCoalescing]   rank=1 coalescedDevice=1 current_device_before_set=0   <-- 进 endCoalescing 时仍是 0，随后裸调 SetDevice(1)
  [DEBUG startCoalescing] rank=1 boundDevice=-1 current_device=1 startDevice=1   <-- 从第 2 次起才被永久改成 1
  ```
  全量统计证实：**每个非 0 卡常驻子进程都在且仅在第 1 次 `startCoalescing()` 时发生 `startDevice=0` vs `coalescedDevice=rank` 失配**（`rank=1` 出现 2 次、`rank=2` 1 次、`rank=3` 1 次）：
  - `TASK_QUEUE_ENABLE=0` 时，第 1 次失配因在同一主线程同步执行而“侥幸”通过，且 `endCoalescing()` 的裸 `SetDevice(rank)` 顺带把后续几千次调用的 `current_device` 永久改成了 `rank`，最终 **34/34 全过（38.7s）**；
  - `TASK_QUEUE_ENABLE=1/2`（默认）时，**就在这第 1 次失配时跨消费线程当场报错卡死**，根本走不到第 2 次。

- **之前自测未暴露的原因**：
  1. 老 CANN（9.1 beta）下 `HcclGroup` 计数未严格收敛到线程局部，容忍了跨线程错配；升级 **CANN 9.2** 后严格校验 `thread_local`，问题立即必现；
  2. PR `#49451`–`#49454` 自测用例 `test_hccl_coalescing_device.py` 在 worker 开头显式调用了 `torch.npu.set_device(device)`，未覆盖“不调 `set_device`、仅按 tensor 指定卡号”的上游测试模式。

---

### 3.4 深入剖析：为什么 GPU / NCCL 没有这三类问题？

PyTorch 上游的 `ProcessGroupNCCL::startCoalescing()` **同样拿不到 `device.index()`**，且 NCCL 内部在 `ncclGroupEnd()` 时**同样会对组内任务做重排/融合**，为什么 GPU/NCCL 上三大问题一个都不会发生？

#### （1）底层下发模型差异：为什么 GPU/CUDA 不需要 PTA 式的 TaskQueue？
- **GPU / CUDA 侧**：CUDA Runtime / Driver 的算子 Launch 路径极轻（主要是将参数写入用户态 pushbuffer / 硬件命令队列），Python 主线程直接同步调用 CUDA/NCCL API 本身就能做到微秒级返回、与 GPU 异步执行，因此 **PyTorch CUDA 侧不需要在 Host 端额外加一层“按卡分线程”的异步代理队列**。
- **NPU / PTA 侧**：早期 Ascend ACL / OpApi 算子下发在 Host 侧开销较重（含算子拼接、workspace 申请、ACL 接口调用等），PTA 为了把 Host 下发开销从 Python 主线程卸载出去、提升端到端流水并行度，在框架层引入了 **`NPUQueue`（TaskQueue）+ 每卡一个后台消费线程 `acl_thread`**。
- **本质代价**：引入“异步代理消费线程”后，**调用线程（Python Thread）与真正执行 HCCL API 的线程（`acl_thread`）分离了**，直接破坏了所有依赖 **OS 线程局部存储（TLS）** 的底层库语义——HCCL 的 Group 状态机恰好就是典型的 TLS 状态机。

#### （2）逐项拆解：NCCL 如何天然免疫三大问题？

1. **为什么免疫问题 ①（多机/反序/偏移绑卡）与问题 ③（不传 `device_id`、不调 `set_device`）？——“Group 边界与设备解耦，真实设备由张量与 Comm 携带”**
   - **`ProcessGroupNCCL::startCoalescing()` 完全不调 `cudaSetDevice()`，也不猜卡**：
     - 进入 `startCoalescing()` 时，即使上游 `c10d::ProcessGroup::startCoalescing(device)` 同样丢掉了 `device.index()`，PyTorch 也不需要猜测是哪张卡——只需在**当前 Python 调用线程**直接调用 `ncclGroupStart()`。
   - **`ncclGroupStart()` 与当前设备上下文无关**：
     - NCCL 的 `ncclGroupStart()` 只是在**当前调用线程**把 `thread_local int ncclGroupDepth` 递增（`++ncclGroupDepth`），不路由到其他线程，也完全不关心此时 `cudaGetDevice()` 是 0 还是 `rank`。
   - **真实卡号延后到具体通信算子由张量决定，且由 `ncclComm` 自身携带**：
     - 执行 `pointToPoint()` / `collectiveCoalesced()` 时，PyTorch 从张量 `tensors[0].device()` 拿到真实卡号（无论是反序 `cuda:1`、多机偏移卡，还是无 `set_device` 的 `cuda:rank`），用 `OptionalCUDAGuard` 切卡并将任务挂到**当前调用线程的 TLS 组链表**（每个 `ncclComm` 内部记录了自身的 `cudaDev`）。
     - 即使触发首次冷建域 `initNCCLComm()`，其内部临时调用的 `ncclGroupEnd()` / `ncclGroupStart()` 也仍在**同一个调用线程**执行，天然命中同一个 `ncclGroupDepth`，绝不会报 `not in a group call`。
   - **`ncclGroupEnd()` 在同一调用线程按每个 `comm->cudaDev` 自行切卡提交**：
     - 退出 `endCoalescing()` 时，仍在**同一个调用线程**执行 `ncclGroupEnd()`；NCCL 遍历本线程收集的组任务，内部按各 `comm->cudaDev` 切换 CUDA 设备并批量发射到对应 GPU 流，再将本线程 `ncclGroupDepth` 减回 0。
   - **结论**：只要 `Start`、组内算子、`End` 在**同一个 OS 线程**，哪怕 `startCoalescing()` 时没传 `device_id`、没调 `set_device`、多机反序绑卡，也 **100% 不可能跨线程失配**。

2. **为什么免疫问题 ②（字节客户 PP 后台线程 + TP 主线程并发死锁）？——“真 TLS 物理隔离，不存在跨线程汇聚”**
   - 需要强调：**NCCL 内部在 `ncclGroupEnd()` 生成执行计划时同样会对组内任务按通信量/拓扑做重排与融合**；GPU 不死锁**不是**因为 NCCL 不重排，而是因为**没有跨线程汇聚的 TaskQueue**！
   - 当 rank0 的**后台线程（tid B）**打开 PP 的 `_coalescing_manager` 时，只有 **tid B 的 `ncclGroupDepth`** 变为 1；
   - 同一时刻，**主线程（tid A）**发起 TP 的 `all_reduce(S)` 和 `all_reduce(L)`，在 tid A 上 **`ncclGroupDepth == 0`**，主线程完全感知不到 tid B 打开的窗口，直接按 `S → L` 程序序立即下发到 TP 流，与 `ranks1~3` 的序列严格一致；
   - 两个线程的 Group 状态机在 OS 线程层面**天然物理隔离**，不会发生“后台线程窗口把主线程 TP 算子裹挟进组 → 组内重排倒序 → 与对端序列失配”的死锁链条。

3. **为什么免疫空区域错配与 `Work::wait()` 事件提前完成？**
   - **空区域**：`ncclGroupStart()` 与 `ncclGroupEnd()` 始终在同一调用线程成对执行，空块内无任务时 `ncclGroupEnd()` 直接递减 `ncclGroupDepth` 并返回 `ncclSuccess`，不会跨队列报错或泄漏深度；
   - **事件时机**：`ncclGroupEnd()` 在调用线程同步将组内所有通信 kernel 真正提交到 CUDA stream 后，`endCoalescing()` 才执行 `cudaEventRecord(ncclEndEvent, ncclStream)`，不存在 PTA 中“被误捕获的 op 还没真正提交、`EndEvent` 却已提前 record 到空流导致 `Work::wait()` 假完成”的现象。

#### （3）GPU / NCCL 与 PTA / HCCL 机制对比图与总表

```mermaid
flowchart TB
    subgraph GPU["GPU / NCCL：调用线程直调（无跨线程代理）"]
        GA["主线程 tid A (TP) - ncclGroupDepth = 0"] -->|"S->L 直接下发"| GStreamTP["TP CUDA Stream"]
        GB["后台线程 tid B (PP) - ncclGroupDepth: 0->1->0"] -->|"Start 仅改 tid B TLS，Send/End 按 comm->cudaDev 提交"| GStreamPP["PP CUDA Stream"]
    end

    subgraph NPU["NPU / PTA (TQ=1)：拆成多条任务经 TaskQueue 代理执行"]
        NA["主线程 tid A (TP)"] -->|"按 current_device() 入队"| NQ0["卡 0 共享 TaskQueue - 唯一 acl_thread(0)"]
        NB["后台线程 tid B (PP)"] -->|"Start 猜错卡 -> 进卡 0 队列"| NQ0
        NB -.->|"算子/End 按张量进卡 rank 队列 -> ret=5 死锁"| NQr["卡 rank TaskQueue - acl_thread(rank)"]
        NQ0 -->|"多线程汇聚 -> 跨线程误裹挟 + 重排死锁"| HCCL["HCCL TLS Group 栈 (落在 acl_thread 上)"]
    end
```

| 对比维度 | GPU / NCCL（`ProcessGroupNCCL`） | NPU / HCCL（`ProcessGroupHCCL` + TaskQueue） |
| :--- | :--- | :--- |
| **执行线程** | 无跨线程代理队列；`Start`、算子、`End` **全部在发起线程同步直调** | `TQ=1/2` 时拆成多条异步任务，经 `enCurrentNPUStream` 投递到后台 `acl_thread` 消费线程 |
| **`startCoalescing()` 是否需要猜卡** | **不需要**：`ncclGroupStart()` 不依赖设备上下文，只递增本线程 `ncclGroupDepth` | **被迫猜卡**：`RunOpApiV3("hcclGroupStart")` 按 `current_device()` 路由队列，猜错即劈裂到错误卡线程 |
| **真实设备号来源** | 由通信算子的张量及 `ncclComm->cudaDev` 携带，`ncclGroupEnd()` 内部自行切卡 | `Start` 靠猜（`rank%N` 或 `current_device`），`createHCCLComm`/`End` 靠张量 `devices[0]`，两者可能不一致 |
| **多线程并发（PP + TP）** | 主线程与后台线程分属不同 OS 线程，TLS `ncclGroupDepth` **物理隔离**，绝不互扰 | 默认模式下多线程共用 1 个 per-device `acl_thread`，TLS 退化为“卡级共享”，导致跨线程误裹挟 + 重排死锁 |
| **空区域 / 异常 / 事件时机** | 同线程闭合，空块安全；`EndEvent` 在 `ncclGroupEnd` 提交后才 record | 跨队列失配或异常跳出易污染 `acl_thread` 的 `groupDepth`；被误捕获 op 的 `EndEvent` 会提前触发 |

---

## 4. 当前止血状态与后续评审方案对比

### 4.1 已落地的短期修复（现状）

为优先恢复 CI 与 PP 用例，已将 PR `#49451` / `#49452` / `#49453` / `#49454` 全量回退至 `v2.10.0` / `v2.11.0` / `v2.12.0` / `master`（恢复 `getDeviceForRank(groupRanks()[getRank()])` 推断，并移除依赖反序映射的 `test_hccl_coalescing_device.py`）：
- **当前遗留边界（需部门评审决定后续治理路线）**：
  1. **问题 ①**（多机卡数 > 局部进程数、偏移/反序绑卡的 coalescing 选卡错配）随回退重新处于未修复状态；
  2. **问题 ②**（字节 PP+TP 多线程跨 PG 误裹挟）当前仅靠 `TASK_QUEUE_ENABLE=0` 或业务改用单算子 `fused_isend_irecv` 规避，未在通用 `_coalescing_manager` 路径根治。

---

### 4.2 后续根治方向对比

> 以下方案**现阶段仅作为评审备选，均不实施代码修改**。

| 备选方案 | 核心思路 | 解① 多机/反序 | 解② 跨线程误裹挟 | 解③ PP无`set_device` | 性能影响 | 改动面与风险 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **方案 A：仅修 `startCoalescing` 选卡**（`boundDevice` 优先 + 兜底 `getDeviceForRank`） | 保持现有 TaskQueue 拆分结构，仅在未传 `device_id` 时回退老推断 | 部分解决（需显式传 `device_id`） | **不解决** | 解决 | 无影响 | 极小（~5 行）；治标不治本，无法解决多线程耦合 |
| **方案 B：调用线程直调（绕开 TaskQueue）**（历史方案 `d1d18a6f82`） | Group 期间切回调用线程内联执行（类似局部 `TQ=0`） | 解决 | 解决 | 解决 | 需排空前序 TaskQueue，存在 host bubble | **极大**（改 `OpCommand` + `ProcessGroupHCCL` >1600 行，排序与同步复杂度高） |
| **方案 C：原子整组入队（Atomic Group Bundle）+ TLS 录制（推荐评审重点）** | `startCoalescing()` 仅在调用线程 TLS 开启录制（不猜卡、不发 `GroupStart`）；组内算子录进本线程本 PG 的 `pending_ops`；`endCoalescing()` 拿到真实 `devices[0]` 后，将 `[GroupStart → ops → GroupEnd]` 打包为 **1 条不可分割的原子任务** 经 `RunOpApiV3` 入队 | **彻底解决** | **彻底解决** | **彻底解决** | **最优**：保留 `TQ=1/2` 异步流水，不需排空队列，且 `N+2` 次入队压缩为 **1 次** | 中等（仅改 `ProcessGroupHCCL`，不改 `OpCommand`；需重点评审张量保活、`Work` 生命周期与 `collective()` 路径覆盖） |
| **方案 D：接口替代 + 约束收敛** | 推动 P2P 场景统一使用单算子 `fused_isend_irecv`（原生 `HcclBatchSendRecv`，不走 `HcclGroupStart/End`），对外文档明确 `TQ=1` 下 `_coalescing_manager` 限制 | 仅覆盖 P2P | 仅覆盖 P2P | 仅覆盖 P2P | 无劣化 | 小；但无法覆盖用户直接调 `_coalescing_manager` 或 `gather`/`scatter`/`alltoall` 内部 Group 路径 |

---

### 4.3 建议下周评审重点拍板的 4 个议题

1. **架构定位**：是否确认将 **HCCL Group 边界与 TaskQueue 解耦**（从“拆成 N+2 条队列任务”收口为“单条原子任务”或“单算子接口”）作为长期统一方向，避免后续在 `startCoalescing` 选卡上反复打补丁？
2. **方案取舍**：在 **方案 C（原子整组入队）** 与 **方案 D（`fused_isend_irecv` 替代 + 方案 A 轻量兜底）** 之间，团队接受的改动范围、验证成本和合入节奏如何取舍？
3. **协同范围**：除 `startCoalescing`/`endCoalescing` 外，`gather`/`scatter`/`alltoall` 内部 3 处拆分入队的 `groupStart()...groupEnd()` 以及 `endCoalescing()` 裸调 `SetDevice()` 是否纳入同一期重构？
4. **验收门禁**：无论采用哪个长期方案，建议统一纳入 3 类自动化回归门禁（`TASK_QUEUE_ENABLE=1` + CANN 9.2）：
   - 多机/反序/偏移/子组绑卡（`test_hccl_coalescing_device.py`）
   - 跨线程/跨 PG 并发窗口（`matrix_bg_ar.py` 四格矩阵）
   - 无 `set_device` / 无 `device_id` 上游流水线用例（`test_stage.py`、`test_schedule_multiproc.py`）与空区域/异常退出回归
