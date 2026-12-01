# RFC：修复 HCCL Coalescing 的设备选择（最小修复）

| 项目 | 内容 |
| --- | --- |
| 版本 | v1.3，2026-11-10；回退 v1.1/v1.2 的空区域配对与通用 `collective()` 登记，仅保留 `startCoalescing()` 的三行设备选择修改；回退后未重新编译/复跑 |
| 修复基线 | `e359c57fc4`；最终工作区 = 基线 + `startCoalescing()` 三行修改（等价于 `9cb3b9a3fe` 的最小修复；HEAD 仍为 `71f1cb3c89`，回退未提交） |
| 范围 | 仅 `startCoalescing()` 的设备选择；不包含空区域 End 队列配对，也不包含通用 `collective()` 的 coalescing 元数据登记 |
| 决策 | 调用线程统一执行方案已实现并回退（`d1d18a6f82` → `3f8813b2e6`）；v1.1 空区域配对与 v1.2 登记调整均已回退；空区域 End 跟随调用线程 current device，作为已知限制 |

## 1. 背景与问题

原始 `startCoalescing()` 在收到通信 tensor 前，用 `groupRanks()[getRank()]` 得到全局 rank，再调用 `getDeviceForRank()`，按 `global_rank % visible_device_count` 推断设备。它能支持部分默认映射，但不等于本进程实际使用的设备。

典型场景是双机各可见 16 卡、每机仅启动 8 个进程：第二节点全局 rank 为 8～15，实际使用本地设备 0～7，原逻辑却选到 8～15。单机两进程使用后部卡或反序设备，也能构造同类映射错误。

GroupStart 与实际通信、首次建域临时 GroupEnd、最终 GroupEnd 的设备上下文可能不同。用户原始场景报告了 `HcclGroupEnd: not in a group call. Didn't call HcclGroupStart before.`。**映射错误可从源码确定，是否触发该 HCCL 报错还取决于实际运行版本和下发路径，必须分别记录。**

`groupStart()`/`groupEnd()` 经 `OpCommand::RunOpApiV3()` 取调用线程当前 NPU 设备的 current stream；TaskQueue 开启时，`hcclGroupStart`/`hcclGroupEnd` 被投递到该设备的任务队列，HCCL 的线程本地 Group 深度也随队列执行上下文记录。本次三行修复只解决 Start 设备选择；`endCoalescing()` 在“无已登记操作”（空区域）分支仍直接 `groupEnd()`，设备上下文来自调用线程的 ambient current device，而不一定是 `startCoalescing()` 选择的设备。v1.1 曾补充该分支的 Start/End 配对，但按最小修复范围已在 v1.3 回退；因此空区域仍是已知限制（见 2.2、3.6）。第4.1节的日志中 `device = 1`、`ret = 5` 的 GroupEnd 报错属于原始设备选择错误路径的实测证据。

此外，只有 `pointToPoint()` 与 `collectiveCoalesced()` 会登记 `coalescedComm_`/`coalescedDevice_`。`collective()` 是 broadcast、reduce、allgather、alltoall、gather 等通用集合通信的公共模板，不登记这些元数据；仅包含这些算子的 coalescing 区域会被 `endCoalescing()` 当作空区域：只执行 `groupEnd()`、返回 `nullptr`，不产生分组 Work。本次最小修复不为这些算子补充登记，也不额外处理空区域的 End 设备；通用集合通信的分组 Work 语义与空区域 End 队列配对均作为已知边界保留。

## 2. 修复方案

调用线程统一执行方案（`d1d18a6f82`）已回退（`3f8813b2e6`），当前方案不改变 Group 的下发线程，只修正 `startCoalescing()` 的设备选择（2.1）。v1.1 的空区域 Start/End 配对与通用集合通信登记均已在 v1.3 回退；空区域边界见 2.2。

### 2.1 设备选择

在现有 `c10_npu::OptionalNPUGuard npuGuard` 之后，仅替换设备选择：

```cpp
// Visible device count may exceed local process count; use the actual local device.
const auto boundDevice = getBoundDeviceId();
const auto startDevice = boundDevice ? boundDevice->index() : c10_npu::current_device();
npuGuard.set_index(startDevice);
```

优先选择 PG 已绑定的设备；未绑定时使用调用线程当前 NPU。`groupStart()` 的时机和后续执行链保持原样，RAII guard 沿用原有行为。最终工作区相对原始基线仅改一个文件：新增 3 行设备选择代码（另替换 1 行注释），删除 2 行；不再包含其他改动。

本次改变设备选择，不改变任何 rank。不能把该补丁解释为自动推断未来 tensor 的设备，或统一所有 stream 的执行线程。

修正选择的逻辑。例如未绑定 PG、global rank=0、可见2卡、tensor/current 都为 npu:1 时：原始代码算出 `0 % 2 = 0`（错误），预期 device index 为 `1`，修复代码读取 `current_device() = 1`（符合预期）；rank 始终为0。

### 2.2 未纳入本次修复：空区域 End 的队列配对（已知限制）

v1.1 曾在 v1.0 设备选择之上补充空区域在 Start 设备队列上闭合：`startCoalescing()` 记录 `coalescedStartDevice_`，`endCoalescing()` 在 `coalescedComm_ == nullptr` 分支先 `SetDevice(coalescedStartDevice_)` 再 `groupEnd()`。该成员、记录与 End 侧切设备逻辑已在 v1.3 全部回退；当前工作区与基线 `e359c57fc4` 相比，仅保留 2.1 的三行设备选择修改。

因此空区域（`coalescedComm_ == nullptr`）的行为是：

- `startCoalescing()` 在 bound/current 设备上 `groupStart()`；
- `endCoalescing()` 直接 `groupEnd()`，使用调用线程当时的 ambient current device；
- 若 End 时 current 与 Start 设备不同，End 会投递到另一设备的任务队列，该队列的 HCCL 线程本地 Group 深度为 0，可能报 `HcclGroupEnd: not in a group call`；即使未报错，Start 设备队列上的 Group 也未闭合，后续普通集合通信可能滞留在 Group 中直至超时。

该限制影响两类区域：

- 真正为空的 coalescing 区域；
- 仅包含 broadcast、reduce、allgather、alltoall、gather 等不登记 `coalescedComm_` 的通用集合通信区域。

非空区域（P2P、`*_coalesced` 快路径）不受影响：`endCoalescing()` 在 `groupEnd()` 前会按 `coalescedDevice_` 切回 tensor 设备（基线已有逻辑），Start 选择修正后与该设备一致。

`_coalescing_manager` 的 Python 快路径只覆盖 all_reduce、all_gather_into_tensor、reduce_scatter_tensor（走 `collectiveCoalesced()`，原本已登记）；broadcast、reduce、allgather、alltoall、gather 等仍逐个进入 `collective()`，不登记 `coalescedComm_`。sync 模式依赖各算子自身 Work；async 模式下 `cm.works` 为空，调用方需自行等待单个 Work 或同步设备。

`test_empty` 保留为诊断用例，默认跳过，需 `HCCL_TEST_DIAGNOSTICS=1` 显式运行；在 Ascend950DT + CANN 9.2.0 上预期复现上述失败。

## 3. 场景p2p用例：原始、预期与修复后的 device index

用例文件：`test/distributed/test_hccl_coalescing_device.py`。以下映射以逻辑可见设备编号表示，与 A2/A3/A5 的 rank 分配无关。

**每个 case 均明确给出三个值：原始代码选出的 device index、预期 device index、最终修复代码选出的 device index，并注明原始结果是否错误。**以下按每个 rank 列出同一输入下的源码计算，设备索引 `k` 均表示逻辑设备 `npu:k`：

- `r = groupRanks()[getRank()]` 为全局 rank，`N` 为本机可见设备数；原始代码选 `r % N`。
- **预期结果**以该进程实际通信 tensor 的设备为准。
- 修复代码：有绑定设备时选 `boundDevice->index()`，否则选 `current_device()`。
- 以下是设备选择的计算对照；是否触发报错、通信数值是否正确，分别见第4章实测结果。rank 值本身没有改变。

### 3.1 未绑定 PG：原始结果、预期结果与修复结果

| 场景 | 输入：全局 rank / N / current | 原始代码算出的 device index | 预期 device index | 修复代码选出的 device index | 对照结论 |
| --- | --- | --- | --- | --- | --- |
| 标准映射，rank0 | r=0，N=2，current=0 | 0 % 2 = 0 → npu:0 | npu:0 | current_device() = 0 → npu:0 | 原始与修复均正确 |
| 标准映射，rank1 | r=1，N=2，current=1 | 1 % 2 = 1 → npu:1 | npu:1 | current_device() = 1 → npu:1 | 原始与修复均正确 |
| 反序映射，rank0 | r=0，N=2，current=1 | 0 % 2 = 0 → npu:0 | npu:1 | current_device() = 1 → npu:1 | 将错误的0修正为1 |
| 反序映射，rank1 | r=1，N=2，current=0 | 1 % 2 = 1 → npu:1 | npu:0 | current_device() = 0 → npu:0 | 将错误的1修正为0 |
| 可见4卡、仅用后两卡，rank0 | r=0，N=4，current=2 | 0 % 4 = 0 → npu:0 | npu:2 | current_device() = 2 → npu:2 | 将错误的0修正为2 |
| 可见4卡、仅用后两卡，rank1 | r=1，N=4，current=3 | 1 % 4 = 1 → npu:1 | npu:3 | current_device() = 3 → npu:3 | 将错误的1修正为3 |
| 非连续映射，rank0 | r=0，N=4，current=0 | 0 % 4 = 0 → npu:0 | npu:0 | current_device() = 0 → npu:0 | 该 rank 原本正确，保持不变 |
| 非连续映射，rank1 | r=1，N=4，current=2 | 1 % 4 = 1 → npu:1 | npu:2 | current_device() = 2 → npu:2 | 仅该 rank 错配，修正为2 |
| 原始后部卡场景，rank0 | r=0，N=16，current=14 | 0 % 16 = 0 → npu:0 | npu:14 | current_device() = 14 → npu:14 | 计算符合预期；16卡场景未实测 |
| 原始后部卡场景，rank1 | r=1，N=16，current=15 | 1 % 16 = 1 → npu:1 | npu:15 | current_device() = 15 → npu:15 | 计算符合预期；16卡场景未实测 |

### 3.2 绑定 PG 与默认组创建子组

绑定反序场景中，PG 的绑定设备、current 和 tensor 设备一致。子组场景由默认组创建成员 `[1,3]`，组内 rank 为 `[0,1]`，实际 tensor 分别在设备 `[2,0]`；不在子组内再次切分通信域。

| 场景 | 输入条件 | 原始代码算出的 device index | 预期 device index | 修复代码选出的 device index | 对照结论 |
| --- | --- | --- | --- | --- | --- |
| 绑定反序，rank0 | r=0，N=4，bound=1，current=1 | 0 % 4 = 0 → npu:0 | npu:1 | boundDevice->index() = 1 → npu:1 | 将错误的0修正为1 |
| 绑定反序，rank1 | r=1，N=4，bound=0，current=0 | 1 % 4 = 1 → npu:1 | npu:0 | boundDevice->index() = 0 → npu:0 | 将错误的1修正为0 |
| 子组 rank0，全局 rank1 | groupRanks()[0]=1，N=4，无绑定，current=2 | 1 % 4 = 1 → npu:1 | npu:2 | current_device() = 2 → npu:2 | 将错误的1修正为2 |
| 子组 rank1，全局 rank3 | groupRanks()[1]=3，N=4，无绑定，current=0 | 3 % 4 = 3 → npu:3 | npu:0 | current_device() = 0 → npu:0 | 将错误的3修正为0 |

子组的全局 rank 获取正确，问题在于它无法直接推断设备；简单改用组内 rank 0/1，同样不能得到预期设备2/0。绑定后再把 current 切到其它设备的诊断场景，另见第3.4节。

### 3.3 双机各可见16卡、每机启动8进程

假设每个节点的实际 tensor/current 设备均为本地0～7，PG 未绑定。第一节点全局 rank 0～7 的原始结果与预期一致；第二节点逐 rank 的计算如下：

| 第二节点全局 rank | 原始代码算出的 device index | 预期 device index（local rank对应设备） | 修复代码选出的 device index |
| --- | --- | --- | --- |
| 8 | 8 % 16 = 8 → npu:8 | npu:0 | current_device() = 0 → npu:0 |
| 9 | 9 % 16 = 9 → npu:9 | npu:1 | current_device() = 1 → npu:1 |
| 10 | 10 % 16 = 10 → npu:10 | npu:2 | current_device() = 2 → npu:2 |
| 11 | 11 % 16 = 11 → npu:11 | npu:3 | current_device() = 3 → npu:3 |
| 12 | 12 % 16 = 12 → npu:12 | npu:4 | current_device() = 4 → npu:4 |
| 13 | 13 % 16 = 13 → npu:13 | npu:5 | current_device() = 5 → npu:5 |
| 14 | 14 % 16 = 14 → npu:14 | npu:6 | current_device() = 6 → npu:6 |
| 15 | 15 % 16 = 15 → npu:15 | npu:7 | current_device() = 7 → npu:7 |

这是设计场景的源码计算对照，本轮没有双机16卡环境的实测结果。

### 3.4 用例执行与检查

第3.1～3.3节的映射场景由 `test_mappings` 与 `test_subgroup` 覆盖，每个映射执行 `MAPPING_OPS = ("p2p", "allreduce")` 两种算子；`test_empty` 单独执行空区域，作为已知限制默认跳过（需 `HCCL_TEST_DIAGNOSTICS=1`）。“绑定设备优先”由 `test_bound_overrides_current` 覆盖，同为诊断方法。第3.5节的环形场景合并为 `test_ring_reproducers`，默认跳过，在 Ascend950DT 上触发多 peer 合并 P2P 的已知限制（见 3.5.1），不计入通过项。每项运行三轮，数据随轮次变化，第一轮覆盖冷建域，后续轮次覆盖复用。P2P 检查接收内容，AllReduce 检查逐元素求和，空区域检查后续普通集合通信的数值（诊断运行时预期复现失败）。

用例沿用现有 `_coalescing_manager`，AllReduce 覆盖其既有 coalesced 路径（用例构造与结果详见 3.7）。数据分配完成后再设置进入区域时的设备，避免 tensor 工厂掩盖测试条件。这里保留显式设备同步，验收设备选择及最终数值；空区域的 End 队列配对不在本次修复范围，见 3.6 的已知限制说明。

### 3.5 P2P 专项：反序的目的与标准映射复现条件

反序仅用于构造两卡即可运行的最小错配，不是触发问题的必要条件。判断本次设备选择问题的条件是 `global_rank % visible_device_count != tensor.device.index`。

单机、单个 torchrun agent 的标准映射为 global rank = local rank = device index。此时 rank0 的旧计算始终是 `0 % N = 0`，预期和修复选择也都是0，不能用它复现本次设备索引错误；它用于正常路径回归。物理卡号不连续也不必然错配，例如只暴露物理卡2/5后，进程内仍按逻辑0/1编号，旧计算可与预期一致。

以下继续按全局 rank 顺序列出 device index；修复列均以 current 与实际 tensor 设备一致、PG 未绑定为前提：

| P2P 场景 | 全局 rank / 可见卡数 | 原始 device index | 预期 device index | 修复 device index | 目的与验证状态 |
| --- | --- | --- | --- | --- | --- |
| 两进程标准映射 | [0,1] / N=2 | [0,1] | [0,1] | [0,1] | 正常对照，已有实测 |
| 顺序使用后部卡，无反序 | [0,1] / N=4 | [0,1] | [2,3] | [2,3] | 已实测原始P2P失败、修复通过；可用 --device-offset=2 复现 |
| 非连续设备，仅一个进程错配 | [0,1] / N=4 | [0,1] | [0,2] | [0,2] | 保持rank0正常，验证rank1的修正；修复版已有实测 |
| 四进程标准环形 | [0,1,2,3] / N=4 | [0,1,2,3] | [0,1,2,3] | [0,1,2,3] | 新增正常对照；send/recv是不同peer；在 Ascend950DT 上属合并多 peer P2P 已知限制，详见 3.5.1 |
| 三进程顺序偏移环形，无反序 | [0,1,2] / N=4 | [0,1,2] | [1,2,3] | [1,2,3] | 新增多peer错配；三个rank的旧索引都错误；在 Ascend950DT 上同样见 3.5.1 |
| 子组按组内rank正常绑卡 | 成员全局[1,3] / N=4 | [1,3] | [0,1] | [0,1] | 组内rank0/1使用设备0/1；默认组设备映射为[2,0,3,1]；`test_subgroup` 已实测通过 |
| 两个agent各一个进程，均按LOCAL_RANK绑卡 | agent0的r=0；agent1的r=1；各N=2 | [0,1] | [0,0]，分属两个agent的可见设备空间 | [0,0] | 无反序、无offset，模拟全局rank偏移；待实测 |

新增自动化入口为 `test_ring_reproducers`（四进程标准环、三进程偏移环）与 `test_subgroup`（子组映射）。环形用例只作正常对照和错误映射检查，在 Ascend950DT 上触发 3.5.1 的已知限制；子组由默认组创建，不在子组内再次切分通信域。

#### 3.5.1 Ascend950DT 多 peer 合并 P2P 环形限制

在 Ascend950DT + CANN 9.2.0 上，合并区域内的成对、星形 P2P 可以完成；环形 send/recv 稳定触发 `WorkHCCL(..., OpType=COALESCED)` watchdog 超时，无环链形偶发挂起。相同拓扑改用非合并 `batch_isend_irecv`（原生 `hcclBatchIsendIrecv`）通过。原因是合并路径在每个 P2P op 前后嵌套一层 `HcclGroupStart/End`，环形拓扑下 GroupEnd 等待对端匹配形成循环等待。该问题独立于设备选择修复；`test_ring_reproducers` 默认跳过，仅用于复现。

### 3.6 空区域：已知限制与诊断用例

v1.3 未包含空区域 End 的设备配对。`test_empty` 以“PG 绑定设备0、调用线程 current=1”进入 `_coalescing_manager(device=0)`，用于复现该限制，默认跳过，需 `HCCL_TEST_DIAGNOSTICS=1`。

| 用例 | 区域内容 | 当前（最小修复）行为 | 预期 |
| --- | --- | --- | --- |
| `test_empty` | 空 | End 在 current=1 的队列下发，Start 的 Group 未闭合 | 在 Ascend950DT + CANN 9.2.0 上预期报 `hcclGroupEnd` 或后续普通 all_reduce 超时 |

`operator="empty"` 不分配通信 tensor，退出上下文后断言 `cm.works` 为空；随后把 current 切回设备0，执行一次普通 `all_reduce` 并同步检查结果。若 End 被投递到设备1的队列，设备0队列上的 Group 深度仍为1，这次普通 `all_reduce` 会一直滞留在 Group 中直至超时或挂起。

v1.1 曾在该分支按 Start 设备重新 `SetDevice` 后 `groupEnd()`，并在 Ascend950DT 上实测通过；该修复已在 v1.3 回退。因此空区域当前是已知限制，不作为设备选择修复的准入项；仅包含通用集合通信的区域同样受影响（见 2.2）。

### 3.7 AllReduce 合并用例

AllReduce 是 `_coalescing_manager` 的 Python 快路径算子之一。区域内的每个 `dist.all_reduce` 先被记录，区域结束时管理器调用 `group.allreduce_coalesced()`，再由 `_end_coalescing(device)` 返回分组 Work。因此该用例验证的是**既有 coalesced 快路径**在本次最小设备选择修改下没有回归，不涉及通用 `collective()` 路径，也不依赖空区域配对（v1.3 已回退）。

#### 3.7.1 未绑定 PG：错误、预期与修复后的 device index

下表沿用 3.1 的映射。`预期` 以实际参与 all_reduce 的 tensor 设备为准，`修复后` 为 `current_device()`；rank 本身不变，表中变化的是错误选出的逻辑设备号。

| 场景 | 输入：全局 rank / N / current | 错误 device index（原始代码） | 预期 device index | 修复后 device index | 对照结论 |
| --- | --- | --- | --- | --- | --- |
| 标准映射，rank0 | r=0，N=2，current=0 | 0 % 2 = 0 → npu:0 | npu:0 | current_device() = 0 → npu:0 | 原始与修复均正确 |
| 标准映射，rank1 | r=1，N=2，current=1 | 1 % 2 = 1 → npu:1 | npu:1 | current_device() = 1 → npu:1 | 原始与修复均正确 |
| 反序映射，rank0 | r=0，N=2，current=1 | 0 % 2 = 0 → npu:0（错误） | npu:1 | current_device() = 1 → npu:1 | 错误设备由 npu:0 修正为 npu:1 |
| 反序映射，rank1 | r=1，N=2，current=0 | 1 % 2 = 1 → npu:1（错误） | npu:0 | current_device() = 0 → npu:0 | 错误设备由 npu:1 修正为 npu:0 |
| 可见4卡、仅用后两卡，rank0 | r=0，N=4，current=2 | 0 % 4 = 0 → npu:0（错误） | npu:2 | current_device() = 2 → npu:2 | 错误设备由 npu:0 修正为 npu:2 |
| 可见4卡、仅用后两卡，rank1 | r=1，N=4，current=3 | 1 % 4 = 1 → npu:1（错误） | npu:3 | current_device() = 3 → npu:3 | 错误设备由 npu:1 修正为 npu:3 |
| 非连续映射，rank0 | r=0，N=4，current=0 | 0 % 4 = 0 → npu:0 | npu:0 | current_device() = 0 → npu:0 | 该 rank 原本正确，保持不变 |
| 非连续映射，rank1 | r=1，N=4，current=2 | 1 % 4 = 1 → npu:1（错误） | npu:2 | current_device() = 2 → npu:2 | 仅该 rank 错配，由 npu:1 修正为 npu:2 |
| 原始后部卡场景，rank0 | r=0，N=16，current=14 | 0 % 16 = 0 → npu:0（错误） | npu:14 | current_device() = 14 → npu:14 | 计算符合预期；16卡场景未实测 |
| 原始后部卡场景，rank1 | r=1，N=16，current=15 | 1 % 16 = 1 → npu:1（错误） | npu:15 | current_device() = 15 → npu:15 | 计算符合预期；16卡场景未实测 |

上表沿用 3.1 的设计取值（N=2/4/16）。本轮 8 卡 Ascend950DT 上，`test_mappings` 的 `last` 子用例实际使用逻辑设备 6/7（N=8），其余映射用例的可见卡数也为 8；绝对设备号随环境变化，但每行的错误、预期与修复对应关系不变。

#### 3.7.2 绑定 PG 与子组：两类正交场景

绑定 PG 指 `init_process_group(..., device_id=device)`，子组指 `dist.new_group(ranks=[1,3])`；两者正交，不是“绑定的子组”。下表前两行来自 `test_mappings` 的 `bound` 子用例（绑定、非子组），后两行来自 `test_subgroup`（未绑定、子组）。AllReduce 在这两类用例中都会执行，设备选择对应 3.2：

| 场景 | 输入条件 | 错误 device index（原始代码） | 预期 device index | 修复后 device index | 对照结论 |
| --- | --- | --- | --- | --- | --- |
| 绑定反序，rank0 | r=0，N=4，bound=1，current=1 | 0 % 4 = 0 → npu:0（错误） | npu:1 | boundDevice->index() = 1 → npu:1 | 错误设备由 npu:0 修正为 npu:1 |
| 绑定反序，rank1 | r=1，N=4，bound=0，current=0 | 1 % 4 = 1 → npu:1（错误） | npu:0 | boundDevice->index() = 0 → npu:0 | 错误设备由 npu:1 修正为 npu:0 |
| 子组 rank0，全局 rank1 | groupRanks()[0]=1，N=4，无绑定，current=2 | 1 % 4 = 1 → npu:1（错误） | npu:2 | current_device() = 2 → npu:2 | 按全局 rank 算错，修正为 npu:2 |
| 子组 rank1，全局 rank3 | groupRanks()[1]=3，N=4，无绑定，current=0 | 3 % 4 = 3 → npu:3（错误） | npu:0 | current_device() = 0 → npu:0 | 按全局 rank 算错，修正为 npu:0 |

#### 3.7.3 用例构造与断言

| 项目 | 内容 | 代码位置 |
| --- | --- | --- |
| 执行入口 | `MAPPING_OPS = ("p2p", "allreduce")`；`test_mappings` / `test_subgroup` 通过 `_ops()` 各执行一次 | 15、97-100 行 |
| 每 rank 数据 | 2 个 `int32[32]` tensor；第 i 个元素为 `iteration * size + group_rank + 1 + i` | 20-23 行 |
| 区域内调用 | `_coalescing_manager(group=group, device=device, async_ops=True)` 内对两个 tensor 各调用一次同步 `dist.all_reduce(tensor, group=group)`；未使用 `async_op` | 26-32 行 |
| 轮次 | 3 轮，数据随轮次变化；第 0 轮覆盖首次建域 | 75-76 行 |
| 完成与断言 | 等待 `cm.works` 中所有 Work，`set_device(device)` 后 `npu.synchronize()`；第 i 个 tensor 的期望值为 `size * (iteration * size + i) + size * (size + 1) // 2`，`rtol=0, atol=0` | 44-57 行 |
| 设备选择 | tensor 先分配，再设置进入区域的 current device，避免 tensor 工厂掩盖入口设备；AllReduce 不参与 `test_bound_overrides_current` 的 `different_current` 诊断，该诊断只运行 P2P | 24-25 行 |

#### 3.7.4 C++ 路径与实测结果

`allreduce_coalesced()`（`ProcessGroupHCCL.cpp:5551-5558`）进入 `collectiveCoalesced()`（`ProcessGroupHCCL.cpp:4781`）；后者在 `CoalActive` 时登记 `CoalColl`、`coalescedDevice_` 和 `coalescedComm_`（`ProcessGroupHCCL.cpp:4817-4837`）。`_coalescing_manager` 的快路径只捕获 all_reduce、all_gather_into_tensor、reduce_scatter_tensor 三类；同一区域混用不同类型会被拒绝。

| 场景 | 原始版 | 最小修复（非空路径与 v1.0 相同） |
| --- | --- | --- |
| 反序映射（CANN 9.2，见 4.1） | GroupEnd 路径异常 | 三轮逐元素求和通过 |
| 标准映射（CANN 9.2） | 通过 | 通过，无回归 |
| 子组（CANN 9.2，补进程同步后） | — | P2P、AllReduce 三轮通过 |
| Ascend950DT（2026-11-10） | 未重跑原始版 | v1.1 构建下映射用例中的 AllReduce 子用例全部通过；v1.3 回退只涉及空区域分支，AllReduce 非空路径与其一致。回退后未重新编译/复跑 |

上述构建产物与哈希属于 v1.2 历史构建，不适用于回退后的工作区；v1.3 回退后尚未重新编译，转测前需重新构建并记录新的 SHA256。

覆盖边界：

- 16 卡后部映射由 `test_mappings` 的 `last` 子用例在 16 卡主机上覆盖 `(14,15)`；当前 8 卡环境不执行。
- 双机脚本 `hccl_coalescing_device_multinode.py` 只做 `isend`/`irecv`，不包含 AllReduce；跨机 AllReduce 未实测。
- 空区域与仅含通用集合通信的区域属于已知限制，`test_empty` 默认跳过（见 2.2、3.6）。
- 只使用 `ReduceOp.SUM` 和同步调用；不覆盖同一区域混合算子类型、不同 reduce op、异步单算子 Work 语义。用例以分组 Work 完成后的最终数值为准，不扩展 3.6 之外的 Work 生命周期结论。

## 4. 修复前后对照方法与证据

原始版使用 `e359c57fc4` 的 rank 取模逻辑；修复版为当前工作区（基线 + `startCoalescing()` 三行设备选择，等价于 v1.0 简单修复）。v1.1 的空区域配对与 v1.2 的登记调整均已回退，不在最终方案内。第4.1节的 v1.0 A/B 直接对应当前非空路径；回退后尚未重新编译/复跑，源码与构建产物需在转测前重新记录。两版使用同一个测试文件、相同可见设备、启动参数和环境变量，每次独立进程运行。

日志记录全局 rank、组内 rank、local rank、可见卡数、原始推断设备、tensor/current device、绑定状态、Torch/PTA 版本与包路径；完整报告同时记录实际加载的 CANN/HCCL 库路径。不能只根据 `latest` 软链接认定运行版本。

```bash
# 在本轮实际复现的 CANN 9.2 环境下运行
source /home/cxy/cann_9.2.0/cann/set_env.sh
# 原始版与修复版分别指定各自包路径，其他参数保持一致；每种算子独立启动
ASCEND_RT_VISIBLE_DEVICES=2,3 TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 ASCEND_LAUNCH_BLOCKING=0 PYTHONPATH=<variant-package>:$PYTHONPATH timeout -k 10 120 torchrun --standalone --nnodes=1 --nproc_per_node=2 test/distributed/test_hccl_coalescing_device.py --reverse --operator=p2p --iterations=3
```

将 `--operator` 分别设为 `p2p`、`allreduce`、`empty`；`empty` 用于复现空区域已知限制（当前最小修复下预期失败）。去掉 `--reverse` 为标准映射，将可见设备改为 `4,5,6,7` 并换为 `--device-offset=2`，为四卡可见、只使用后两卡的场景。完整 unittest 默认包含非连续、绑定、子组用例；空区域、绑定+current 诊断和环形用例默认跳过，可用 `HCCL_TEST_DIAGNOSTICS=1` 显式运行。

### 4.1 已复现的修复前后对照

CANN 9.2.0-beta.2 下，设置物理可见设备 `2,3`、两进程，逻辑设备反序映射为 rank0→npu:1、rank1→npu:0。原始推断为 rank0→npu:0、rank1→npu:1；修复后按 current 选到实际设备。其余参数相同：`TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 ASCEND_LAUNCH_BLOCKING=0`。

下表的索引对均按 `[rank0, rank1]` 排列；计算对照与实测运行结果同时列出：

| 同一反序用例 | 原始代码算出的 device index | 预期 device index | 修复代码选出的 device index | 原始版实测结果 | 修复版实测结果 |
| --- | --- | --- | --- | --- | --- |
| P2P | [0 % 2, 1 % 2] = [0, 1]（错误） | [1, 0] | current_device = [1, 0]（符合预期） | 首次通信建域路径报 hcclGroupEnd 错误 | 三轮数值检查通过 |
| AllReduce | [0 % 2, 1 % 2] = [0, 1]（错误） | [1, 0] | current_device = [1, 0]（符合预期） | GroupEnd 路径异常 | 三轮逐元素求和检查通过 |

P2P 原始版日志文件 `/root/ascend/log/debug/plog/plog-2833011_20261105120600506.log` 的前三行如下（保留完整日志前缀）：

```text
[ERROR] HCCL(2833011,python):2026-11-05-12:06:00.424.892 [coll_comm_res_c_adpt.cc:792] [2833057]HcclGroupEnd: not in a group call. Didn't call HcclGroupStart before.
[ERROR] APP(2833011,python):2026-11-05-12:06:00.424.911 2833057 OpParamMaker.cpp:ExecFuncOpApi:684: "[PTA]:Custom hand fail! name=hcclGroupEnd, ret=5"
[ERROR] APP(2833011,python):2026-11-05-12:06:00.424.933 2833057 NPUQueue.cpp:ReadQueue:512: "[PTA]:---Thread---281471297057184: device = 1, write_idx = 4, read_idx = 3, status = 1, ret = 5"
```

日志直接确认：线程 `2833057` 在逻辑设备 `1` 的任务队列中执行 GroupEnd 时没有活动 Group，并返回 `ret=5`。Start 选择了设备 `0` 的判断来自原始源码和本次 rank0→npu:1 的脚本映射；该错误日志本身没有记录 Start 的执行行。

对应 Python 栈位于第一次 `dist.isend()`，当前工作算子为 `hcclGroupEnd`；说明仅检查 Python 最终退出位置不足以定位，需要结合首次建域的临时 End 路径及底层日志。

标准映射下，CANN 9.2 的原始版和修复版 P2P、AllReduce 均通过，未观察到该映射的回归。四卡可见、使用逻辑设备 2/3 的原始 P2P 同样复现 GroupEnd 错误；修复版后部卡、非连续映射、反序绑定设备的 P2P、AllReduce 均通过。子组用例首轮存在测试进程生命周期问题：非成员退出过早关闭 rank0 的 TCPStore；补充进程同步后，P2P、AllReduce 三轮通过。

此前默认 CANN 9.1 beta 环境下，标准、反序、后部卡的原始版和修复版 P2P、AllReduce 均通过。这些是参考结果，不能把源码映射错误写成所有运行版本必然报错。原始 16 卡及双机场景须单独验收，少卡映射实验不能代替全部业务场景。

补充场景取得的修复版结果为：后部卡、非连续映射、绑定反序、子组各覆盖 P2P、AllReduce 两种算子，连同标准和反序场景，共 12 个算子/映射组合，每项三轮。部分结果来自测试生命周期修正后的单项复验，不能表述为最终完整测试文件一次全绿。16 卡原始用例因环境卡数不足跳过，双机场景未执行。v1.1 曾在 Ascend950DT 上复跑完整文件（8 通过、2 跳过、2 失败，失败项为环形用例），并完成空区域 A/B；v1.3 已回退空区域配对，该汇总不再代表当前工作区。当前最小修复未重新编译/复跑；非空路径与 v1.0 一致，空区域与环形用例按已知限制处理。

以上对照对应当前最小修复的非空路径（与 v1.0 简单修复一致）。v1.1 曾在 `endCoalescing()` 空区域分支补充 `SetDevice(coalescedStartDevice_)`，并在 Ascend950DT 上通过；v1.3 按最小修复范围回退了该改动——回退后该路径恢复为原始行为，属于已知限制（见 2.2、3.6）。通用集合通信登记同样不在最终方案内。回退后尚未重新编译/复跑，转测前需重编并按第 4 章命令复验映射用例。
