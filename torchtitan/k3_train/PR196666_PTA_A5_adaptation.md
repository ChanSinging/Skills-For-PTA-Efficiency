**PyTorch #196666：PTA 源码适配、torch_npu wheel 交付与 A5 验收评审**

检视日期：2026-10-22。范围是 Ascend/pytorch 源码与正式 torch_npu 包。本文提供实施设计和验收脚本，不把未经 A5 编译、执行的设计称为已完成适配。

**结论**

适配的主要落点是 ProcessGroupHCCL 的 c10d Backend 接口，核心是实现真实的 split 能力、Options 复制、全局 rank 映射、独立子 communicator/stream 和初始化生命周期。上游 PP 的有向边规划可以复用，不需要为正式包额外维护一份 Python 调度器替代实现。

建议先实现满足 split_group 语义的独立 HCCL 建组路径，再单独优化为 HcclCreateSubCommConfig。c10d 的“split”描述进程组语义，并不要求所有后端必须调用类似 ncclCommSplit 的底层原语。用独立 rendezvous 创建真正独立的子域，可以作为完整的 Backend::split 实现；把 supports_splitting 改成 True 而不实现该契约则不可以。

HCCL 已有子通信域创建 API，PTA 也有封装。准确的缺口是当前 PTA 没有接好上游 c10d split 契约，且 HCCL 快速子域 API 有使用约束，不能把“存在底层 API”直接等同于“任意 PP 父组可以原地嵌套切分”。

**一、源码基线与证据**

| 对象 | 本次检视基线 | 说明 |
| --- | --- | --- |
| PyTorch PR | [#196666](https://github.com/pytorch/pytorch/pull/196666) | 7 个变更文件；逐项检视实现、测试及最终讨论 |
| PR 最终 head | `5972df80db8f129a58f9d9e43eb832fde7334528` | 用于逐行检视 |
| 实际落地主线提交 | [a5387012216f9aa654cf18d7119d754bce5c9cd3](https://github.com/pytorch/pytorch/commit/a5387012216f9aa654cf18d7119d754bce5c9cd3) | 2026-09-22 22:32 UTC，ghstack 落地；该提交的 `_p2p.py` 与 PR 最终 head 一致 |
| PTA master | [d5d764e5fea6c16245949d0e0b6a010b9e295008](https://github.com/Ascend/pytorch/commit/d5d764e5fea6c16245949d0e0b6a010b9e295008) | 2026-10-22 检视时的主线快照 |
| torch 版本范围 | PTA `version.txt` 列出 2.13/2.14/2.15/2.16 | 表示该源码树支持的构建目标；不表示任一旧 wheel 已含本特性 |

ghstack 的 PR 页面可能显示 closed 且普通 merged 字段为 false；本次另外检索到了上面的实际主线提交，不能据普通 merged 字段断言该 PR 未落地。也不要把 PR 的临时 merge 测试提交 `04a05a...` 当作正式移植基线。

本次还核查到 release/2.15 已存在相关 `_p2p.py` helper，但与该 PR 原始版本并非完全相同。实施时应固定 PyTorch 实际 git commit、头文件和 Python 实现，不只看 `torch.__version__` 的数字。

**二、PR 解决的问题与不变量**

一个物理 PP rank 在 Interleaved/虚拟流水线中持有多个逻辑 stage。不同逻辑边若共享一个 communicator 的提交顺序，不同 rank 的调度快慢可能把本来独立的通信耦合为等待环。仅按整个流水线的 forward/backward 各建一个组，仍没有隔离不同物理边。

该 PR 根据最终的 stage→PP-group-rank 映射，把每一个实际使用的物理有向边 `(source_group_rank, destination_group_rank)` 放到独立 child process group 中。方向是通信组的身份；同一对物理 rank 的两个方向使用不同 child。多个逻辑边映射到同一物理有向边时复用同一个 child。

| 布局，PP=4 | stage→物理 rank | 实际物理无向边 | 全局 directed children 数 | split rounds |
| --- | --- | --- | --- | --- |
| 普通流水线 | `(0,1,2,3)` | 0–1、1–2、2–3 | 6 | 4 |
| VPP=2 loop | `(0,1,2,3,0,1,2,3)` | 上述三边及 3–0 | 8 | 4 |
| V 布局 | `(0,1,2,3,3,2,1,0)` | 0–1、1–2、2–3 | 6 | 4 |

V 布局的 3→3 使用本地交接，不创建 child。不会凭空建立 3–0 环回边。PP=8、VPP=2 的 loop 有 16 个全局 directed children，但每个 rank 只持有与自己相邻的 4 个，不是每卡持有 16 个。

PP4/VPP2 的确定性轮次为：

| 轮次 | 本轮有向边 |
| --- | --- |
| 0 | `(0,1)`、`(2,3)` |
| 1 | `(1,0)`、`(3,2)` |
| 2 | `(0,3)`、`(1,2)` |
| 3 | `(3,0)`、`(2,1)` |

同一轮内每个 rank 最多属于一个 split。所有父组成员按相同顺序参与每次 split；本轮不属于任何 child 的 rank 返回 NON_GROUP_MEMBER。这里的参与范围是父 PP 组，不应扩大到 WORLD。

PR 还要求：最终布局确定后才建组；所有本地虚拟 stage 共享同一个 map；先初始化 parent，再建 child、预连实际 P2P 路径；metadata 也路由到相同有向 child；P2P 初始化状态与 metadata 重推断分别管理；混合 backend 的过滤必须保持有效的 default backend；child 继承所选 parent backend 的 timeout。

独立 communicator 仍不能取消必要的提交顺序。上游 `_batch_p2p` 会按 group 名称确定性提交跨组操作，并在所有操作发出后等待；验证不能故意使用后端不支持的任意跨组 launch 顺序，再把失败归为本 PR 的缺陷。

目前只根据相邻逻辑 stage 推导通信边。任意长距离 skip connector 需要另行推导完整 connector 集合，不能遇到缺失 child 就退回 parent。

**三、PR 的 7 个文件怎样分工**

| 上游文件 | 实际职责 | 对 PTA 的意义 |
| --- | --- | --- |
| `torch/distributed/config.py` | `pipeline_per_edge_p2p`，默认 false；环境变量 `TORCH_DISTRIBUTED_PIPELINE_PER_EDGE_P2P` | 由配套 PyTorch 提供，PTA 不应伪造开关实现 |
| `torch/distributed/pipelining/_p2p.py` | 映射校验、物理边匹配、split、缓存、preconnect | 可直接复用；明确检查后端 supports_splitting |
| `torch/distributed/pipelining/schedules.py` | 最终布局校验、统一建组时序、共享 map、独立初始化状态 | 包验收应覆盖 single/multi-stage 调度 |
| `torch/distributed/pipelining/stage.py` | 为发送、接收及 metadata 选择 directed child | 需要真实 HCCL children 与正确的 global/group rank 转换 |
| `test_schedule.py` | 单测映射、轮次、cache、timeout、fake、初始化状态 | 结构单测不能替代 HCCL 实通信 |
| `test_schedule_multiproc.py` | 数值、非 WORLD 子组、混合 backend、V 布局、复用 | 原上游多进程用例的装饰器不含 HCCL，需要 PTA 化 |
| `test_stage.py` | 接收/发送选择 child 的行为 | 检查算子真正拿到 child，而非只有一个字典 |

`pipeline_per_direction_p2p` 是早期修订中的名字。最终语义和配置是 per-edge；不要把它实现成只有两个覆盖全流水线的组。

**四、当前 PTA 的真实缺口**

[ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp) 中，HCCL 继承 c10d::Backend，已有 supportsCoalescing、send/recv、batch_isend_irecv 和 Python options 属性。但是本次快照未实现下面的 split 路径：

| c10d 入口 | 当前检视结果 | 正式适配要求 |
| --- | --- | --- |
| `supportsSplitting()` | 未 override，继承默认 false | 完整契约实现后再返回 true |
| `split(store, ranks, opts)` | 未 override | 返回正确的子 Backend 或 nullptr |
| `getBackendOptions()` | 有 `getOptions()`，但它不是该虚函数 | 返回真实 HCCL Options 的基类指针 |
| `Options::clone()` | 派生 Options 未提供保留动态类型的 clone | 避免父/子配置别名及 slicing |
| `isInitialized()` | 未为 HCCL 延迟建 communicator 定义状态 | 如实反映当前设备上的 parent communicator 是否准备好 |
| `eagerConnectSingleDevice()` | 没有 HCCL 对应实现 | 为 child 在执行前准备实际设备资源，或提供等效的明确初始化路径 |

上游 `_build_p2p_edge_groups` 会在调用 split_group 前检查 supports_splitting。该检查不是可以删除的冗余检查。删掉后还会继续遇到 getBackendOptions/split 的基类错误，或者创建了身份/stream 不独立的假 child。

**五、最容易漏掉的 C++/Python 边界**

现有 Python 工厂 [`torch_npu/_init/registry/distributed.py`](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/torch_npu/_init/registry/distributed.py) 会设置 HCCL Options 的 timeout、global_ranks_in_group、group_id，然后构造 ProcessGroupHCCL。

原生 split_group 通过 ProcessGroup::splitGroup 调用 Backend::split，**不会调用上述 Python 工厂**。因此新增 C++ split 必须自己完成等价的元数据设置，不能依赖原 new_group 的 Python 入口。

特别检查以下内容：

- PTA Options 另有 `vector<uint32_t> global_ranks_in_group`，上游基类也有同名元数据。不能只更新基类字段而留下 HCCL 实际读取的派生字段过期；应明确统一或同步两者。
- 上游设置的是 group_name/group_desc，PTA 又有 group_id。child 不能复制并继续使用 parent 的 group_id。生成规则应包含父组身份和 child 身份，在成员间一致，满足 HCCL 名称长度要求。
- **child 的 global_ranks_in_group 不能留空。** 当前 HCCL 用空数组判断默认组，并可能执行 `global_ = this`。即使 split 包含 WORLD 的全部成员，也应为 child 写入完整非空列表，避免 child 被误判成默认组。
- HCCL 构造函数虽然会复制 Options，但它不能修复在构造前已经写进 parent Options 的错误。必须在 split 修改元数据之前保证派生 Options 独立。
- 独立 communicator 不应复用 parent 的 communicator/cache/event 状态；child 的 Work、watchdog 和异常清理也必须归属 child。

建议为“全成员 split 两次后，parent 继续 all_reduce”增加专门回归，而不只测试一个二卡 child 是否能收发。

**六、推荐的第一阶段：原生 Backend::split + 独立 HCCL 初始化**

这是对正式 wheel 的首选实现策略，不需要 monkeypatch dist.split_group，也不需要在 Python 层用 new_group 代替 split。

1. 固定包含本 PR 与所需 c10d API 的 PyTorch 基线。审查实际安装头文件中的 Backend/Options/ProcessGroup 接口。
2. 在 HCCL Options 实现保留具体类型的 clone；新增 getBackendOptions；需要时增加编译期特性检测，确保 PTA 其他构建目标仍能编译。
3. split 校验 parent-local ranks 的范围、唯一性，保留输入顺序。当前 rank 不在本 child 中时返回 nullptr；本方案不需要对无关 WORLD rank 发起额外 collective。
4. child rank 是当前 parent rank 在 ranks 列表中的位置。child 全局成员列表应是按相同顺序取 `parent.groupRanks()[r]` 的结果。
5. 设置 child 的 group_id、group_name、group_desc、两层全局 rank 元数据；保留 HCCL 配置及优先级等有效选项，并明确 timeout 优先级。
6. 使用 c10d 传入的 **child PrefixStore**。不能把它替换成无 child 前缀的 parent/root Store。对于会阻塞 get 或需要独立连接状态的初始化，保守方案是保留前缀并使用独立 Store 连接；对 TCPStore、FileStore 及测试 Store 分别验证支持情况。
7. 用 child Store 和 child-rank/size 创建全新的 HCCL communicator。可以复用现有 root-info 建组底座，但不能因此绕进未经验证的“从全局快速派生”分支；需要明确的初始化策略选择。
8. 在 split 返回前为实际 NPU device 完成明确的 eager 初始化，设置 group 元数据应早于初始化，以免 communicator 名称仍带着 parent 身份。
9. 为独立 isend/irecv 与批量 P2P 的真实资源建立 readiness 契约。完成 communicator 初始化和实际路径 preconnection；不能把一个 Python 对象存在视为底层资源已准备好。
10. 返回真实 Backend，由上游 c10d 完成 ProcessGroup 注册、rank 映射与 teardown 管理。

设备应来自实际绑定设备或 parent 已使用的设备，不能用 PP group rank 推算 NPU device index。在非 WORLD 子组里，group rank 0 可能对应 global rank 2、local device 2。

该方案的启动成本可能高于专用子域派生，但它能先覆盖任意合法 PP parent，适合先建立功能和生命周期基线。steady-state 不应反复建组。

**七、为什么不建议第一版直接套 HcclCreateSubCommConfig**

PTA 已有 [`HCCLComm::createSubHcclComm`](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/torch_npu/csrc/distributed/HCCLUtils.cpp)，ProcessGroupHCCL 中也已有 createHCCLCommSub 路径。CANN 9.2 文档列出 Ascend 950PR/950DT 支持这一 API。

但 [CANN API 约束](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/commlib/hcclug/docs/zh/api_ref/comm_mgr_c/HcclCommInitRootInfo.md) 仍包括：只能从全局通信域生成子域，不能从子域继续嵌套切分；非成员有单独的参数约定；同一子域成员传入的配置和成员信息必须一致。实际部署的 CANN 版本仍要核对。

PyTorch 的 PP parent 可能已经是 DeviceMesh 上的子组。因此，把该 parent 的 HcclComm 原样交给这个 API，不能满足通用 split_group 契约。

第二阶段如启用该优化，需要说明：

- 如何把 parent-local ranks 转换到真实 root communicator 的 rank 空间；root 不一定与当前 parent 是同一个域。
- 如何满足底层 API 对参与者的要求，同时保持 Python split_group 只要求 parent 成员参与的契约，避免偷偷引入 WORLD collective。
- 如何处理反向 round 中的 `[1,0]` 等顺序，保证 PyTorch child rank 与实际 HCCL rank 一致；不能未经验证就排序输入。
- 当没有显式 hcclCommName 时，subCommId 必须在 root 域内唯一。当前 P2P 派生代码存在仅按 devicesKey 生成 subCommId 的路径；不同 child 可能具有同样的本地 pair key。是否形成真实冲突还取决于名称配置，不能直接断言是现网 bug，但正式适配必须消除这种身份歧义。
- 当前部分 root-info 子域路径被标为 experimental，且有恢复模式限制。把它作为默认公开 Backend 能力之前需要独立完成兼容性验证。

“HCCL 支持子域 API”和“当前 PTA 可直接启用 PR”是两层不同结论。

**八、A5 特有的 P2P 路径检查**

当前 PTA `torch_npu/distributed/distributed_c10d.py` 对 A5 的 batch_isend_irecv 可以进入 HcclBatchSendRecv 路径。C++ `batch_isend_irecv_inner` 走 collective communicator。

独立 isend/irecv 在 P2P buffer 等条件满足时，则通过 `getKeySendRecv` 使用 pair communicator；否则可能使用默认 communicator。二者并不天然共享一个初始化边界。上游 runtime `_batch_p2p` 对纯发送、纯接收会调用独立 isend/irecv；mixed batch 才走批量 API。

多 communicator 的 A5 单机测试还应核对 HCCL socket 端口配置；当前 PTA 的 PP 测试已专门设置端口范围以避免 EI0020 绑定冲突。验收脚本记录已有环境值，不替平台自动覆盖网络配置。

所以必须同时验证：parent all_reduce、child batch 单元素预连、child raw send/recv、后续真实 payload 和 metadata。只有一次 batch 预连通过，不能证明 raw 路径不会在训练执行或图捕获时首次初始化。

还要检查配置中的 hccl_buffer_name：当前后端可能因此跨 group 复用 stream。若 child 虽然有独立 communicator，却被强制放到共同的串行 stream/共享 buffer 上，进度隔离和重叠收益仍需重新验证。对无法安全支持的配置应明确拒绝或限定，而不是静默宣称已经隔离。

`TORCH_DISTRIBUTED_DEBUG=DETAIL` 下需单独回归。上游 Wrapper 已有 split 能力转发，但 PTA A5 batch 路径另有 unwrap 逻辑；不能用 INFO 下成功代替 DETAIL 下测试。

**九、建议修改的 PTA 文件**

| 文件 | 第一阶段建议 |
| --- | --- |
| `torch_npu/csrc/distributed/ProcessGroupHCCL.hpp` | Options clone、getBackendOptions、supportsSplitting、split、初始化状态/设备准备契约及所需内部状态 |
| `torch_npu/csrc/distributed/ProcessGroupHCCL.cpp` | 有序成员映射、独立 Options 与 group_id、child Store、真实独立初始化、eager readiness、失败清理 |
| c10d 兼容性头文件/构建特性检查 | 如果主线继续兼容缺少相关虚函数的 PyTorch，按实际 API 能力保护声明与实现，不伪造运行时支持 |
| `torch_npu/_init/registry/distributed.py` | 对照原工厂的元数据设置，必要时整理公共约定；原生 split 本身不依赖 Python 工厂 |
| `torch_npu/csrc/distributed/Init.cpp` | 通常不必重新绑定 supports_splitting；上游 Backend 属性调用虚函数即可。新增用户可见 Options 时才加相应绑定 |
| `HCCLUtils.hpp/.cpp` | 现有封装可复用；专用快速子域派生作为第二阶段，不要求第一版扩张全部底层接口 |
| 新增 `test/distributed/test_split_group.py` | c10d/HCCL 契约测试：顺序、非成员、Options、子组、重复 split、销毁 |
| `test/distributed/pipelining/test_schedule.py` | 对应上游 P2PEdgeGroupTest 的结构行为及 NPU 适用调整 |
| `test/distributed/pipelining/test_stage.py` | runtime/metadata 的 directed child 选择 |
| `test/distributed/pipelining/test_schedule_multiproc.py` | 增加 HCCL 版 PerEdgeScheduleTest，不能保留仅 NCCL/XCCL 的跳过条件 |

当前 PTA 已有 `test_sub_comm_derivation.py`，但它以 new_group 和 ROOTINFO_SUBCOMM_ENABLE 验证已有底层派生路径，不等于实现或覆盖了 dist.split_group。现有 PTA 的 schedule_multiproc 文件也没有上游新增 PerEdgeScheduleTest，因此仅执行原有文件无法宣告本 PR 验收通过。

如果配套 torch 缺少上游 _p2p/schedules/stage 及 c10d C++ 接口，应先使用包含这些代码的 torch 或移植所需上游基础，再构建 PTA。单独发布 torch_npu 不会替旧 torch 补齐这部分上游实现。

**十、正式验收矩阵**

| 层次 | 场景 | 验收标准 |
| --- | --- | --- |
| 编译/API | 目标 torch 的 Backend split/Options 接口 | C++ override 生效，真实 supports_splitting 为 true；不靠 Python 覆写属性 |
| 基础 split | 两卡正向 `[0,1]` 与反向 `[1,0]` | child 顺序、rank/size、全局映射正确；不同组身份独立 |
| 非成员 | 4 卡仅 split `[0,1]`；V 布局中只含中间 pair 的 round | 非成员返回 NON_GROUP_MEMBER，无多余建域或挂死 |
| 子组 split | 8 卡的 `[0,2,4,6]` 与 `[1,3,5,7]` PP parents | PP parent-local、global、local device 三个空间不混用；没有新增 WORLD 同步 |
| 有序 collective | child all_gather/broadcast 等 | 验证真正通信 rank 顺序，而不只是 Python 注册表顺序 |
| Options | 自定义 parent timeout、高优先级、hccl_config、两次全成员 split | child 配置正确，parent 在创建和使用 child 后保持原值并可继续通信 |
| 初始化 | lazy parent；static/dynamic/manual/traced | parent 初始化先于 split；实际 raw/batch 路径在执行前准备 |
| P2P 正确性 | 单独和批量；FP32/BF16/INT32；小消息与大 payload | 逐元素比较，不以 wait 返回作为成功标准；等待后直接消费结果检查流依赖 |
| Metadata | send/recv_object_list，use_batch true/false | 子组内长度与内容一致，未回到 parent 流量 |
| PP 数值 | 1F1B、Interleaved1F1B、V；PP2/4/8，VPP2 | 全模型 reference 的 output/loss/全部本地梯度/参数更新通过；虚拟 stage 共享 map |
| 生命周期 | 连续步骤、eval↔train、重复创建销毁、销毁 child 后用 parent | 不重复建组、不使用已销毁句柄；资源回收；metadata 重推断不误重建 P2P |
| 异常 | child 建组/预连失败，部分对象已创建 | 错误明确，已创建资源进入可控清理；不带着不完整 map 继续运行 |
| 调试 | INFO 与 DETAIL；同步定位开关开/关 | Wrapper 和 A5 batch 都能正确路由；正式压力测试恢复异步模式 |
| 集成/性能 | FSDP/DP 通信并行，进度 skew，冷启动/稳定态分开 | 无依赖环；记录建组耗时、稳定态通信时间、HBM、stream/线程/连接数；不承诺必然提速 |
| 图模式 | 若 wheel 声明支持 NPUGraph/捕获 | 完成独立捕获/回放测试；eager 通过不等于 capture 通过 |

单次两卡 send/recv 成功远不足以覆盖该 PR。最有区分度的是“4/8 卡 + VPP2 + 非 WORLD 子组 + 双向 P2P + 连续步骤”。

多版本 CI 可以在旧 torch 缺 API 时明确跳过新增特性测试，但目标功能构建不能因 HCCL 未实现而跳过，再把整批测试记作通过。

**十一、随附验收脚本与运行顺序**

`verify_pr196666_a5.py` 是独立验收工具，不修改包、替换 split 或复制调度器。它会实际调用安装包中的实现。

| 参数 | 含义 |
| --- | --- |
| `--suite probe` | 输出版本、git commit、后端能力、配置与接口存在性；PROBE COMPLETE 不表示适配通过 |
| `--suite edges --factory native` | 直接调用 dist.split_group，隔离验证 PTA 后端，尚不依赖 PP 的 builder |
| `--suite edges --factory pr` | 使用已安装 torch 的 _build_p2p_edge_groups 和 preconnect；检查缓存、超时、方向、raw/batch/metadata |
| `--suite pipeline --factory pr` | 开启真实 per-edge，检查 full-model reference 的 output/loss/全部本地梯度和 SGD 更新 |
| `--suite pipeline --factory shared` | 保持共享组的对照实验 |
| `--pp-size 4` 配 8 个进程 | 构建交错的非 WORLD PP parents，以检验 rank 转换 |
| `--dynamic` | 不给 stage 输入输出模板，测试动态 metadata 推断 |

先在与源码目录分开的安装验证目录中运行，以免源码树遮蔽新 wheel。每个命令单独启动一个 torchrun 作业。

```bash
# 1. 能力探测
python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
  verify_pr196666_a5.py --suite probe

# 2. 后端原生 split：原生通信与批量通信都覆盖
python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  verify_pr196666_a5.py --suite edges --factory native --topology v

# 3. 原 PR builder，含反向 child 和进度 skew
python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  verify_pr196666_a5.py --suite edges --factory pr --topology loop \
  --dtype bfloat16 --iterations 100

# 4. 两个独立 PP parent，每个 PP4，global rank 与 group rank 不同
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  verify_pr196666_a5.py --suite edges --factory pr --pp-size 4 --topology loop

# 5. 普通 1F1B 的前反向与更新
python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  verify_pr196666_a5.py --suite pipeline --schedule 1f1b --topology chain

# 6. Interleaved1F1B、VPP2 的前反向与更新
python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  verify_pr196666_a5.py --suite pipeline --schedule interleaved --topology loop

# 7. V 调度，含同 rank 转折
python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  verify_pr196666_a5.py --suite pipeline --schedule dualpipev --topology v

# 8. 非 WORLD PP + 动态 metadata + BF16
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  verify_pr196666_a5.py --suite pipeline --schedule interleaved \
  --pp-size 4 --dynamic --dtype bfloat16
```

脚本故意拒绝不支持 native split 的后端，不把失败改成共享组重试。A5 上应同时查看 HCCL OBSERVABILITY 中的 communicator 名称与 raw/batch stream ID；不能只看 Python child 对象数量。

脚本不替代上表中的 all_gather 顺序、Options 可写隔离、eval↔train、反复销毁和故障注入 UT，也不替代 FSDP/NPUGraph 专项验收。其压力阶段检查正确性，含数值读回同步，不能直接拿耗时当作带宽 benchmark。

**十二、wheel 构建与发布要求**

以已经安装配套 torch 2.16 构建为例，当前 PTA 的构建入口是 `ci/build.sh`，不是仓库根目录的 build.sh：

```bash
# 在 PTA checkout 根目录，并已准备好目标 torch、编译依赖及 CANN 环境
source /usr/local/Ascend/cann/set_env.sh
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c \
  'import torch; print(torch.__version__, torch.version.git_version)'

TORCH_DEVICE_BACKEND_AUTOLOAD=0 bash ci/build.sh --python=3.11 --torch=2.16.0
```

`--torch` 应与实际构建目标匹配；2.15 构建则选相应参数和实际 torch。不能只更改输出版本号，继续链接另一版本的 PyTorch 头文件与库。PTA 当前同时支持多个源码构建目标，新增虚函数应有兼容策略，至少做旧版本构建回归。

在干净运行环境安装新 whl 后，离开源码目录验证：

```bash
# 将路径替换成此次生成的唯一 wheel
python3 -m pip install --no-deps --force-reinstall /absolute/path/to/torch_npu.whl
cd /tmp
python3 -c 'import torch, torch_npu; print(torch.__version__, torch.version.git_version); print(torch_npu.__version__, torch_npu.__file__)'
```

发布记录至少包含：PTA commit、torch commit/version、Python/ABI、CANN/驱动固件、A5 型号、构建命令、wheel 校验值、2/4/8P 测试清单与实际通过/跳过/失败数。测试必须验证新安装包的路径，避免一直在源码树上测试而误认为发布 wheel 已包含适配。

**十三、建议分两次合入**

第一次合入补齐原生 Backend split 契约、独立初始化及基础/PP 验收；以可证明的正确性为目标，保留上游默认关闭开关。第二次再优化 HCCL 专用派生及预连接成本，并单独说明支持范围、恢复/图模式限制与收益。不要把底层快速子域的限制带进第一个通用 split 实现，再只用 WORLD 两卡用例验收。

粗略规划估计：若现有建组底座可直接复用，第一阶段源码、UT 与 A5 的 2/4/8P 回归通常需要若干人日到一两周；具体取决于跨版本 ABI、设备资源与异常/图模式验收范围。这是工程规划估计，不是当前已有实现的工期承诺。

**十四、本次实际验证边界**

已完成：PR 七文件与依赖路径审查；PTA 后端、工厂、已有子域测试与构建入口审查；验收脚本 45 组拓扑与原 PR 算法一致性检查；真实 CPU 单 stage 1F1B 三步 loss、梯度与 SGD 更新对比；Python 3.11 语法检查。

本地多进程 Gloo 初始化被执行环境网络权限阻止，未获得实通信测试结果。未在此环境编译 torch_npu C++、生成 wheel 或执行 A5/HCCL。因而不能把本次离线检查记作 PTA 原生适配或 A5 验收通过。

**主要源码链接**

- [PR 实际落地提交](https://github.com/pytorch/pytorch/commit/a5387012216f9aa654cf18d7119d754bce5c9cd3)
- [PR 的 _p2p.py](https://github.com/pytorch/pytorch/blob/a5387012216f9aa654cf18d7119d754bce5c9cd3/torch/distributed/pipelining/_p2p.py)
- [上游 distributed_c10d.py](https://github.com/pytorch/pytorch/blob/a5387012216f9aa654cf18d7119d754bce5c9cd3/torch/distributed/distributed_c10d.py)
- [上游 Backend.hpp](https://github.com/pytorch/pytorch/blob/a5387012216f9aa654cf18d7119d754bce5c9cd3/torch/csrc/distributed/c10d/Backend.hpp)
- [上游 ProcessGroup.cpp](https://github.com/pytorch/pytorch/blob/a5387012216f9aa654cf18d7119d754bce5c9cd3/torch/csrc/distributed/c10d/ProcessGroup.cpp)
- [配套 Store 隔离 PR #196665](https://github.com/pytorch/pytorch/pull/196665)
- [后续初始化清理 PR #197488](https://github.com/pytorch/pytorch/pull/197488)
- [PTA ProcessGroupHCCL.hpp](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp)
- [PTA ProcessGroupHCCL.cpp](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp)
- [PTA HCCLUtils.cpp](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/torch_npu/csrc/distributed/HCCLUtils.cpp)
- [PTA Python backend 工厂](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/torch_npu/_init/registry/distributed.py)
- [PTA A5 batch P2P 入口](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/torch_npu/distributed/distributed_c10d.py)
- [PTA 原有子通信域派生测试](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/test/distributed/test_sub_comm_derivation.py)
- [PTA 源码构建说明](https://github.com/Ascend/pytorch/blob/d5d764e5fea6c16245949d0e0b6a010b9e295008/docs/zh/installation_guide/building_from_source.md)
- [CANN 9.2 HCCL API 文档，含 HcclCreateSubCommConfig 章节](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/commlib/hcclug/docs/zh/api_ref/comm_mgr_c/HcclCommInitRootInfo.md)
