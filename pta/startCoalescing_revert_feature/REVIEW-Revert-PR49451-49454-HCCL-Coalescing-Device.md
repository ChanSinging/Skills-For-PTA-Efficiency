# PR `#49451`–`#49454`（`startCoalescing` 选卡修改）回退评审

## 1. 回退对象

| 目标分支 | 原合入 PR / Commit | 回退分支 / Commit | 状态 |
| :--- | :--- | :--- | :--- |
| **`v2.10.0`** | `#49451` (`cbc35bd5ef`) | `revert_startCoalescing_device_2.10` (`3c4717c61c`) | 已推分支 |
| **`v2.11.0`** | `#49453` (`50a15e1e18`) | `revert_startCoalescing_device_2.11` (`03479ff9da` → 合入 `9263ca4ff9`) | 已合入并验证 |
| **`v2.12.0`** | `#49452` (`b0fed41aea`) | `revert_startCoalescing_device_2.12` (`0e04e6c908`) | 已推分支 |
| **`master`** | `#49454` (`f7611800fe`) | `revert_startCoalescing_device_master` (`0c09059ffa`) | 已推分支 |

回退内容（4 分支一致）：
- `torch_npu/csrc/distributed/ProcessGroupHCCL.cpp`：`startCoalescing()` 恢复为 `getDeviceForRank(static_cast<int>(groupRanks()[getRank()])).index()`；
- 删除 `test/distributed/test_hccl_coalescing_device.py`。

---

## 2. 回退与本版本先不做的核心原因（三点）

1. **本版本先不做根治，直接回退：根治改动量太大，当前版本不好大改**
   - 现有 `startCoalescing()` 靠猜卡无法同时兼顾“多机/反序绑卡”和“不调 `set_device` 的 PP 用例”；如果要从根本上把 `groupStart()` 延迟到通信算子或整组录制打包，需要在**每一个通信算子处都加 group 状态判断、走不同分支**，改动面大、回归风险高，本版本不适合大改，因此先回退恢复 CI，暂不做该需求。
   - 同时必须连带删除 `test/distributed/test_hccl_coalescing_device.py`：其中 `test_reversed_mapping` / `test_bound_overrides_current` 专门测试 `mapping=(1, 0)` 反序绑卡 + `TASK_QUEUE_ENABLE=1`，代码回退后必现 `ret=5` 死锁。

2. **PTA 的 `startCoalescing()` 设计之初就是对齐 NCCL（无 `set_device`），出问题本质只是因为 PTA 有 TaskQueue**
   - 上游 NCCL 的 `ProcessGroupNCCL::startCoalescing()` 本身没有 `set_device`（且 PyTorch `Backend::startCoalescing()` 无参不传 device）；PTA 有 TaskQueue（按 `current_device()` 路由到每卡消费线程），才衍生出选卡失配问题。
   - 原 PR `#49451`–`#49454` 将选卡改为 `boundDevice ? boundDevice : current_device()` 后，线上 CI 的 `test_stage.py` 和 `test_schedule_multiproc.py`（既不传 `device_id`、也不调 `set_device(rank)`，仅按 `npu:rank` 创建张量）在 **CANN 9.2 + 默认 `TASK_QUEUE_ENABLE=1`** 下必现 120s watchdog 死锁：非 0 卡首次进入 `startCoalescing()` 时 `current_device()==0`，`hcclGroupStart` 进了 0 卡消费线程，而建域 `createHCCLComm()` 与 `endCoalescing()` 按张量真卡把 `hcclGroupEnd` 扔进了 `rank` 卡消费线程，当场报 **`HcclGroupEnd: not in a group call (ret=5)`**。
   - **实测抓包证据**（`TASK_QUEUE_ENABLE=0` 下打点，34/34 全过；开 `TQ=1` 在第 1 次失配处当场死锁）：
     ```text
     [DEBUG startCoalescing] rank=1 boundDevice=-1 current_device=0 startDevice=0  # 首次落卡 0
     [DEBUG endCoalescing]   rank=1 coalescedDevice=1 current_device_before_set=0  # End 落卡 1，随后裸调 SetDevice(1)
     [DEBUG startCoalescing] rank=1 boundDevice=-1 current_device=1 startDevice=1  # 第 2 次起才变 1
     ```
   - **当初自测漏过原因**：① 老版 CANN（9.1 beta）未严格校验线程级计数，CANN 9.2 才必现；② 原自测用例在 worker 开头显式调了 `set_device(device)`，漏测了“不调 `set_device`”的上游测试模式。3.在a5上做测试。p2p的路径走了另一条

3. **HCCL 将 Group 计数从进程级切换成线程级也是为了对齐 NCCL**
   - 上游 NCCL 的 `ncclGroupDepth` 本身就是线程级（`thread_local`）；HCCL 对齐 NCCL 将计数变量的作用范围由进程级改为线程内，并非 HCCL 缺陷，只是撕掉了原来进程级全局变量的遮羞布，暴露了 PTA 在 TaskQueue 下的跨消费线程混乱。

---

## 3. 5 次 PR 历史演进因果表与源头定性

### 3.1 5 次 PR 历史演进因果表

| 时间 / PR | 关联 Issue | 代码改动 | 真实因果 |
| :--- | :--- | :--- | :--- |
| **2026-01-06**<br>PR `!28831` (`0a6c1e6ed3`) | — | 新增 `startCoalescing()`，对齐 NCCL 不调 `set_device`，直接走 `RunOpApiV3("hcclGroupStart")` 进 TaskQueue | 照搬 NCCL 写法套进 PTA TaskQueue；因旧版 HCCL 计数是进程级全局变量，跨消费线程被掩盖了 4 个多月 |
| **2026-05-26**<br>PR [#36123](https://gitcode.com/Ascend/pytorch/pull/36123)（`v2.10.0` `!36126`） | [#2355](https://gitcode.com/Ascend/pytorch/issues/2355) | 改为 `set_index(getDeviceForRank(getRank()))` | HCCL 将计数作用范围改为线程内，暴露 PTA 线程混乱报 `HcclGroupEnd: not in a group call.`；打了**第 1 个猜卡补丁**（调 `RunOpApiV3` 前加 `set_device`） |
| **2026-06-24**<br>PR [#39055](https://gitcode.com/Ascend/pytorch/pull/39055)（`v2.10.0` `!39053`） | [#2455](https://gitcode.com/Ascend/pytorch/issues/2455) | 改为 `set_index(getDeviceForRank(groupRanks()[getRank()]))` | 子通信域场景 `getDeviceForRank(getRank())` 推断错卡（已初始化报端口占用、未初始化报显存异常占用）；打了**第 2 个猜卡补丁**（按全局 rank 推断） |
| **2026-11-12**<br>PR `#49451`–`#49454` | — | 改为 `boundDevice ? boundDevice : current_device()` | 多机不等卡/偏移/反序绑卡下 `global_rank % visible_devices` 仍推断错卡；打了**第 3 个猜卡补丁**，结果打挂不调 `set_device` 的 PP 用例（重演 `#36123` 前的问题） |
| **2026-11-18 ~ 11-28**<br>字节 PP+TP 死锁 & 回退 `#49451`–`#49454` | — | 回退到 `#39055` / `!39053` 版本 | 字节多线程 PP+TP 死锁进一步证明：即使卡号 100% 猜对，拆条进单卡唯一 `acl_thread` 一样会跨线程误裹挟死锁 |

### 3.2 历史关键 PR 问题单记录（追溯依据）

- **PR [#36123](https://gitcode.com/Ascend/pytorch/pull/36123)**（`v2.10.0` 对应 `!36126`，Issue [#2355](https://gitcode.com/Ascend/pytorch/issues/2355)）：
  - **问题现象**：HCCL 报错 `HcclGroupEnd: not in a group call.`；
  - **原因分析**：HCCL 把计数变量的作用范围改成了线程内，暴露了 PTA 线程混乱问题。根因是调 `RunOpApiV3` 前没有做 `set_device`，修改方案是在调用前加 `set_device`（`getDeviceForRank(getRank())`）。
- **PR [#39055](https://gitcode.com/Ascend/pytorch/pull/39055)**（`v2.10.0` 对应 `!39053`，Issue [#2455](https://gitcode.com/Ascend/pytorch/issues/2455)）：
  - **问题现象**：子通信域场景，报端口被占用，或者出现异常显存占用；
  - **原因分析**：原来的 `getDeviceForRank(getRank())` 推断在子通信域中可能出现推断错误——如果推断出的错误 device 已初始化则报端口被占用，未初始化则会有显存异常占用，因此改成按全局 rank 推断正确的 device（`getDeviceForRank(groupRanks()[getRank()])`）。

### 3.3 源头定性：是 PTA 机制冲突

1. **HCCL 改线程级是合理对齐**：对齐 NCCL 的 `thread_local` 语义，只是把 PTA 原先的跨消费线程混乱暴露出来。
2. **现有架构下“猜卡补丁”数学上无解**：只要 `startCoalescing()` 在拿到张量前就走 TaskQueue 异步入队 `hcclGroupStart()`，就必须猜卡；没有任何公式能同时覆盖“子通信域 + 多机不等卡 + 偏移/反序绑卡 + 不调 `set_device`”，因此 `#36123 → #39055 → #49451` 必然按下葫芦浮起瓢。
3. **不涉及猜卡时多线程冲突依然存在**：字节 PP+TP 死锁中卡号完全正确，仍因单卡唯一 `acl_thread` 拆条入队导致主线程 TP 算子撞进后台线程 PP Group 死锁。

---

## 4. 深层根因：TaskQueue 与 HCCL Group 机制耦合

### 4.1 两个关键机制确认（源码 + 实测 TID 实证）

1. **同一 rank 进程内 `set_device` 切不同卡，是不是在不同线程上下发？**
   - **开启 TaskQueue（`TASK_QUEUE_ENABLE=1/2`，默认）时：是的，明确在不同 OS 线程上下发**；关闭 `TASK_QUEUE_ENABLE=0` 时仍在当前 Python 调用线程直发。
   - **源码机制**：
     - `NPUStream.cpp:70, 260-262`：按 `device_id` 维护独立数组 `default_streams[C10_COMPILE_TIME_MAX_NPUS]`，每初始化一张卡就调用 `default_streams[device_id].repo->InitRepo(device_id)`；
     - `NPUQueue.cpp:926-963`：`InitRepo(device_id)` 为该卡创建独立环形队列（容量 4096）并 `std::thread(StartConsume, this, device_id)` 启动 **1 个专属后台消费线程 `acl_thread`**（绑定 `SetDevice(device_id)`），因此同一 rank 进程用到卡 0 和卡 1 时存在 `acl_thread(0)` 与 `acl_thread(1)` 两个独立 OS 线程；
     - `OpCommand.cpp:281-297` → `NPUStream.cpp:739-776`：所有 HCCL 调用走 `RunOpApiV3` 固定传 `device_index = -1` 调 `enCurrentNPUStream`，按调用线程当时的 **`current_device()`** 压入 `default_streams[device_index].repo`——因此 `set_device(0)` 由 `acl_thread(0)` 下发，`set_device(1)` 由 `acl_thread(1)` 下发。

2. **HCCL 线程粒度的 `HcclGroupStart/End` 校验，这个线程是不是 TaskQueue 的下发线程？**
   - **是的**。HCCL 内部 `thread_local` 计数 `groupDepth` 校验的是**真正调用 `HcclGroupStart()` / `HcclGroupEnd()` C API 的那个 OS 线程**——开启 TaskQueue 时就是 **TaskQueue 后台消费（下发）线程 `acl_thread`**（`StartConsume → Dequeue → ReadQueue → ExecFuncOpApi → customHandler()`），关闭 `TASK_QUEUE_ENABLE=0` 时才是 Python 调用线程本身。
   - **实测 plog TID 铁证**（`plog-2833011_20261105120600506.log`）：
     ```text
     [ERROR] HCCL(2833011,python): [coll_comm_res_c_adpt.cc:792] [2833057]HcclGroupEnd: not in a group call. Didn't call HcclGroupStart before.
     [ERROR] APP(2833011,python):  2833057 OpParamMaker.cpp:ExecFuncOpApi:684: "[PTA]:Custom hand fail! name=hcclGroupEnd, ret=5"
     [ERROR] APP(2833011,python):  2833057 NPUQueue.cpp:ReadQueue:512: "[PTA]:---Thread---281471297057184: device = 1, write_idx = 4, read_idx = 3, status = 1, ret = 5"
     ```
     三行 **PID 均为 `2833011`**、**TID 均为 `2833057`**：第 3 行证明 `2833057` 是 `device = 1` 的 TaskQueue 下发线程（`NPUQueue.cpp:ReadQueue`），第 2 行证明它执行了 `hcclGroupEnd` 回调，第 1 行证明 HCCL 校验失败的正是这同一个 TaskQueue 下发线程。

### 4.2 拆条入队必然引发的两类死锁与对照验证

- **HCCL Group 约束（CANN 9.2）**：每个 OS 线程维护私有 `thread_local` 计数 `groupDepth`（`GroupStart` 本线程 `+1`，`GroupEnd` 本线程 `-1` 并打包提交；本线程 `groupDepth==0` 调 `GroupEnd` 直接报 `ret=5`，且组内禁止混入其他线程/其他 PG 的通信）。
- **把一次 Group 拆成 `Start + N个算子 + End` 逐条扔进 TaskQueue，必然触发两类死锁**：
  1. **拆散（1 个业务线程 → 2 个 `acl_thread`）**：`Start` 猜错卡把 `+1` 加在 A 卡线程，算子/`End` 按张量真卡去 B 卡线程扣 `-1` → B 卡报 `ret=5` 罢工死锁，A 卡 `groupDepth` 泄漏（对应**多机/反序绑卡问题**与 **PP 用例死锁**）。
  2. **混一起（2 个业务线程 → 1 个 `acl_thread`）**：单卡只有 1 个 `acl_thread`，后台线程开 PP Group 窗口期间，主线程发来的 TP `AllReduce` 被塞进同一线程误入 PP 组并按数据量重排（大包先于小包）→ 与对端序列失配死锁（对应**字节 PP+TP 死锁**）。
- **对照验证**：① 关 **`TASK_QUEUE_ENABLE=0`** 后所有 HCCL 调用在发起线程同步直调，上述三类问题全部消失；② **GPU / NCCL** 无 Host 侧 TaskQueue，且 `ncclGroupStart()` 与设备无关、真实卡号由张量/`comm->cudaDev` 携带，因此三类问题均不存在。

### 4.3 典型实例：`start` 与 `end` 设备对不上的完整过程

从过往实测中精选两个对称案例，直观展示**无论用老公式还是新公式，只要 `startCoalescing()` 靠猜卡就必然出现 `Start` 与 `End` 跨线程失配**：

#### 实例 1（老公式 `rank % visible_devices` 失效）：单机反序绑卡 `(1, 0)` / 双机 16 卡可见跑 8 进程
- **条件**：模拟双机卡用不满的情况，0号机是前八卡，1号机是前八卡，但是可见 2 卡（`N=2`），`rank 0` 实际绑卡与张量都在 **`npu:1`**（`rank 1` 在 `npu:0`），执行 `dist.batch_isend_irecv`（同理：双机每机可见 16 卡、每机启 8 进程时，节点 2 的 `global_rank=8` 实际用 `npu:0`，老公式却算出 `8 % 16 = 8`）。
- **`rank 0` 执行过程（CANN 9.2 + `TASK_QUEUE_ENABLE=1`）**：

| 步骤 | 代码位置 | 选出的 device | 实际执行的线程 | `acl_thread(0).groupDepth` | `acl_thread(1).groupDepth` | 结果 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1. `startCoalescing()` | `ProcessGroupHCCL.cpp:7347` | `0 % 2 = 0`（**错**） | `acl_thread(0)` | `0 → 1`（泄漏） | `0` | Start 进卡 0 线程 |
| 2. 首个 `isend(t on npu:1)` 建域 / `endCoalescing()` | `createHCCLComm()` / `endCoalescing()` | 张量真卡 `1` | `acl_thread(1)`（TID `2833057`） | 仍为 `1` | **`0`** → 调 `HcclGroupEnd` | **当场报 `ret=5`（`not in a group call`），卡 1 队列 `ERROR_EXIT`，多卡死锁** |

#### 实例 2（原 PR 新公式 `current_device()` 失效，本次直接触发回退）：PP 用例 `test_schedule_multiproc.py`
- **条件**：2 卡 / 4 卡跑 `ScheduleTest` / `CustomSchedulesTest`，`init_process_group("hccl")` 未传 `device_id`、未调 `set_device(rank)`，仅将张量创建在 `npu:rank`。
- **`rank 1`（张量真卡 `npu:1`）首轮执行过程（CANN 9.2 + `TASK_QUEUE_ENABLE=1`）**：

| 步骤 | 代码位置 | 选出的 device | 实际执行的线程 | `acl_thread(0).groupDepth` | `acl_thread(1).groupDepth` | 结果 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1. `startCoalescing()` | `ProcessGroupHCCL.cpp`（`#49451`） | `boundDevice` 为空 → 默认 `current_device() = 0`（**错**） | `acl_thread(0)` | `0 → 1`（泄漏） | `0` | Start 进卡 0 线程（抓包 `startDevice=0`） |
| 2. 首个 `irecv/isend(t on npu:1)` 建域 / `endCoalescing()` | `createHCCLComm()` / `endCoalescing()` | 张量真卡 `1` | `acl_thread(1)` | 仍为 `1` | **`0`** → 调 `HcclGroupEnd` | **当场报 `ret=5`，卡 1 队列停摆，120s watchdog 超时死锁** |

> **对照结论**：实例 1 用 `rank % N` 错把 `npu:1` 猜成 `0`，实例 2 用 `current_device()` 同样错把 `npu:1` 猜成 `0`；两者最终都在 `acl_thread(1)` 上以完全相同的 `HcclGroupEnd ret=5` 死锁收场。

---

## 5. 回退验证与影响面

- **验证结果**（`v2.11.0` 合入回退 `9263ca4ff9` 后的 `20261128.1` 日包，CANN 9.2 + 默认 TaskQueue + `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7`）：
  - `test_stage.py`：**OK**（6 pass + 1 原有 skip；去掉 skip 实测 7/7 全过，22.8s）
  - `test_schedule_multiproc.py`：**27/27 全过**（17.2s）
  - Ascend 日志（16 份）：`HcclGroupStart/End` 报错 **0 条**
- **回退后影响面与临时规避**：
  - **恢复正常**：单机默认映射、社区 PP 用例；
  - **不受影响**：A5 上 `dist.batch_isend_irecv`（走原生单算子 `hcclBatchIsendIrecv`，不进 `_coalescing_manager`）；
  - **重新回到未修复态**：多机可见卡数 > 局部进程数、偏移/反序绑卡走 `_coalescing_manager` 场景。临时规避：① 用 `ASCEND_RT_VISIBLE_DEVICES` 保证可见卡数与局部进程数一致且顺序映射；② P2P 改用单算子 `fused_isend_irecv`；③ 应急设 `TASK_QUEUE_ENABLE=0`。

---
