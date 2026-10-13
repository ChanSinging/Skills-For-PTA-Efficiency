### 核心并行更新对应 PR（对应 PPT 第 1 页）

以下逐项对应 PPT「核心并行更新」，同时列出关键配套修复。范围固定为 2.14→2.15 RC4；同一 PR 可以支撑多个更新点，不能按表格出现次数统计新增功能。PR 的提交 SHA、原始标题与 revert/reland 轨迹见附录 F。

| 领域 | 对应更新点 | PR（可直接打开） | 版本/性质说明 |
| --- | --- | --- | --- |
| FSDP2 | 梯度/归约精度分离与显式 grad_dtype | [#194434](https://github.com/pytorch/pytorch/pull/194434)、[#197504](https://github.com/pytorch/pytorch/pull/197504) | 新增精度语义，#197504 是通用 autograd 配套 |
| FSDP2 | 延后梯度 upcast，混合 dtype reduce-scatter copy-in/打包 | [#198668](https://github.com/pytorch/pytorch/pull/198668) | 新增实现与性能优化，CUDA 融合路径单列 |
| FSDP2 | 逐参数 mixed precision policy | [#196626](https://github.com/pytorch/pytorch/pull/196626) | 新增参数级策略覆盖 |
| FSDP2 | 手动 finalize_backward / 梯度累积收尾 | [#196640](https://github.com/pytorch/pytorch/pull/196640) | 新增 API，revert 后已 reland |
| FSDP2 | 异步收尾与 GradientReductionHandle.wait | [#196724](https://github.com/pytorch/pytorch/pull/196724) | 新增异步 API |
| FSDP2 | 跨 reshard 保留 unsharded storage | [#198417](https://github.com/pytorch/pytorch/pull/198417) | 新增可选内存策略 |
| FSDP2 | 清理 deferred all-gather state，增强 PTA 私有补丁兼容风险 | [#196460](https://github.com/pytorch/pytorch/pull/196460)、[#196724](https://github.com/pytorch/pytorch/pull/196724) | 上游生命周期/结构变化，PTA 需修私有补丁 |
| FSDP2 | reduce-scatter 输出 consumer-stream 保活、all-reduce hook 保活 | [#193686](https://github.com/pytorch/pytorch/pull/193686)、[#198804](https://github.com/pytorch/pytorch/pull/198804) | 生命周期修复，两 PR 分别对应前后两项 |
| FSDP2 | 推理 unshard、singleton 除法分配、pending all-gather 入设备流、单卡 byte 拷贝 | [#197327](https://github.com/pytorch/pytorch/pull/197327)、[#196348](https://github.com/pytorch/pytorch/pull/196348)、[#199677](https://github.com/pytorch/pytorch/pull/199677)、[#199733](https://github.com/pytorch/pytorch/pull/199733) | 四项修复，按描述顺序对应 PR |
| DDP | 调用方手动 backward finalization | [#196651](https://github.com/pytorch/pytorch/pull/196651) | 新增调度接口 |
| DDP | bucket-to-grad 批量 _foreach_copy_ 写回 | [#190524](https://github.com/pytorch/pytorch/pull/190524) | 性能优化及复制路径变化 |
| DDP | 反向按需分配 reducer bucket | [#199110](https://github.com/pytorch/pytorch/pull/199110) | 新增 lazy_bucket_allocation |
| 流水并行 PP | 外层梯度累积 | [#196641](https://github.com/pytorch/pytorch/pull/196641) | 新增 schedule 能力，revert 后已 reland |
| 流水并行 PP | 错峰 FSDP unshard 与前瞻 | [#196706](https://github.com/pytorch/pytorch/pull/196706) | 新增调度优化 |
| 流水并行 PP | 归约发起与等待分离、延后 FSDP gradient reduction wait | [#196725](https://github.com/pytorch/pytorch/pull/196725) | 新增 REDUCE/WAIT 调度 |
| 流水并行 PP | 显式 WAIT_SEND_F/B 与 outstanding-send 预算 | [#196726](https://github.com/pytorch/pytorch/pull/196726)、[#196727](https://github.com/pytorch/pytorch/pull/196727) | 新增动作和发送预算，按描述顺序对应 PR |
| 流水并行 PP | 激活存活期分析、发送完成后释放前向输出 | [#196464](https://github.com/pytorch/pytorch/pull/196464)、[#196963](https://github.com/pytorch/pytorch/pull/196963) | 调度/生命周期优化，按描述顺序对应 PR |
| 流水并行 PP | 按需接收缓冲区与 scoped stage forward context | [#196463](https://github.com/pytorch/pytorch/pull/196463)、[#196462](https://github.com/pytorch/pytorch/pull/196462) | 前述激活优化的配套实现 |
| 流水并行 PP | 按 stage placement 推导定向 P2P 组、简化通信初始化 | [#196666](https://github.com/pytorch/pytorch/pull/196666)、[#197488](https://github.com/pytorch/pytorch/pull/197488) | 通信组织的配套变化 |
| DTensor / TP | 保留 zero-size op，避免各 rank 捕获不同图 | [#195641](https://github.com/pytorch/pytorch/pull/195641) | 空 shard 图捕获修复 |
| DTensor / TP | SymInt 尾部 rank 分片长度钳制为可空 | [#198168](https://github.com/pytorch/pytorch/pull/198168) | 非均匀/符号分片修复 |
| DTensor / TP | unbind 改为 single-dim sharding strategy | [#198536](https://github.com/pytorch/pytorch/pull/198536) | 策略与 view 语义修复 |
| 上下文并行 CP | 按 BlockMask 实际 Q/KV block size 创建 CP mask | [#198250](https://github.com/pytorch/pytorch/pull/198250) | FlexCP 修复，非默认/非方形块，保留整除条件 |
| 上下文并行 CP | FlexCP + load balance + AOT FX；BlockMask pytree leaf | [#188766](https://github.com/pytorch/pytorch/pull/188766) | 两项修复在同一 PR，非新 CP 算法 |
| EP / TokenSwitch | layout 必填、expert-major、布局感知输出/梯度分配 | [#187784](https://github.com/pytorch/pytorch/pull/187784) | 新增布局扩展，既有 flat autograd 不重复计新增 |
| EP / TokenSwitch | flat 自动分配 topk_idx 显式 int64 | [#195985](https://github.com/pytorch/pytorch/pull/195985) | 2.15 中途回归修复，非首次支持 int64 |
| EP / TokenSwitch | 可选 NCCL window 零拷贝 dispatch/combine | [#187785](https://github.com/pytorch/pytorch/pull/187785) | 新增 CUDA/NCCL fast path，普通指针回退保留 |
| EP / TokenSwitch | NCCLDevCommManager singleton 跨 DSO 共享 | [#193942](https://github.com/pytorch/pytorch/pull/193942) | 链接/注册可见性修复，与对称内存共用 |
| Checkpoint / DCP | FsspecReader/Writer 公开，暴露 cache_staged_state_dict 支持 async_save | [#188698](https://github.com/pytorch/pytorch/pull/188698) | API 扩展，revert 后已 reland，不等于 NPU D2H 已认证 |


### 通信与容错更新对应 PR（对应 PPT 第 2 页）

覆盖 Backend/Work、PG、functional collective、对称内存 S1–S11、transport TR1–TR6，以及诊断、Elastic 和通信 hooks。设备专属优化与通用接口分别标注。源码影响和 NPU 验收条件沿用 §3.5、§4.3–4.4，不把列出 PR 等同于 NPU 已支持。

| 领域 | 对应更新点 | PR（可直接打开） | 版本/性质说明 |
| --- | --- | --- | --- |
| Backend / Work | isInitialized 与 split 父 backend 初始化检查 | [#195758](https://github.com/pytorch/pytorch/pull/195758) | 新增公共查询契约及消费者 |
| Backend / Work | startTimeEstimate/endTimeEstimate 泛化到 Backend/PyBackend/NCCL2 | [#192854](https://github.com/pytorch/pytorch/pull/192854) | 已有估时能力的公共契约扩展 |
| Backend / Work | 通用 completion/abort hooks、外置 backend FR 接入 | [#192233](https://github.com/pytorch/pytorch/pull/192233) | 新增公共链路，非 HCCL 自有 FR 的首次出现 |
| Backend / Work | completionKey 与 Work 生命周期解耦、NCCL2 completion shared state | [#194830](https://github.com/pytorch/pytorch/pull/194830)、[#194831](https://github.com/pytorch/pytorch/pull/194831) | 两项配套生命周期变化 |
| Backend / Work | 释放无用 functional Work result | [#193239](https://github.com/pytorch/pytorch/pull/193239) | Work 结果保活/释放修复，非新增通信原语 |
| PG / 初始化 | NCCL 默认切换 NCCL2，保留 nccl-legacy | [#192281](https://github.com/pytorch/pytorch/pull/192281) | 默认路由变化，revert 后已 reland |
| PG / 初始化 | NCCL2 eager communicator 初始化、先绑定 local device/rank | [#192895](https://github.com/pytorch/pytorch/pull/192895)、[#193237](https://github.com/pytorch/pytorch/pull/193237) | 默认化的初始化时序配套 |
| PG / 初始化 | 显式 Options.lazy_init | [#200291](https://github.com/pytorch/pytorch/pull/200291)、[#200020](https://github.com/pytorch/pytorch/pull/200020) | #200020 原始 PR，#200291 回移植进入 release/2.15 RC4 |
| PG / 容错 | DeviceMesh.abort | [#189655](https://github.com/pytorch/pytorch/pull/189655) | 新增消费者，公共 abort 基础为既有接口 |
| PG / 容错 | shrink/grow 快路径、nonblocking split/shrink 子通信器初始化等待 | [#199240](https://github.com/pytorch/pytorch/pull/199240)、[#199263](https://github.com/pytorch/pytorch/pull/199263) | 重配置后续增强，非首次引入 reconfigure |
| PG / split | 父 backend 匹配与初始化验证 | [#197568](https://github.com/pytorch/pytorch/pull/197568)、[#195758](https://github.com/pytorch/pytorch/pull/195758) | 两项正确性收紧 |
| PG / split | Store clone/连接隔离职责改由 backend 承担 | [#196665](https://github.com/pytorch/pytorch/pull/196665) | 公共所有权契约变化 |
| PG / 扩展 | Python overrides 转发 supportsReconfigure/handle/reconfigure | [#198251](https://github.com/pytorch/pytorch/pull/198251) | 新增 PyProcessGroup trampoline |
| PG / 扩展 | setBackend 重用时避免解引用不存在的 backend | [#195536](https://github.com/pytorch/pytorch/pull/195536) | 多 backend 路由正确性修复 |
| Functional | 批量 wait_tensors，共享 Work 去重及 P2P 结果关联 | [#193892](https://github.com/pytorch/pytorch/pull/193892) | 新增批量 API 和关联语义 |
| Functional | wait_tensors 注册 autograd，修复 coalesced collective 梯度归零 | [#196077](https://github.com/pytorch/pytorch/pull/196077) | 新增 API 的后续梯度回归修复 |
| Functional | all_reduce / coalesced 更多 ReduceOp，MIN/MAX tie/NaN 与 PREMUL 对象入口 | [#190942](https://github.com/pytorch/pytorch/pull/190942)、[#193868](https://github.com/pytorch/pytorch/pull/193868) | 单输出/多输出扩展；保持 PREMUL 反向因子限制 |
| Functional / object | all_gather_object 改用两次 all_gather_single | [#196185](https://github.com/pytorch/pytorch/pull/196185) | 入口路由变化，revert 后已 reland |
| 对称内存 S1 | 就绪检测解除旧 enable 缓存依赖、XPU implicit MemPool | [#193115](https://github.com/pytorch/pytorch/pull/193115)、[#197065](https://github.com/pytorch/pytorch/pull/197065) | 通用发现改造和设备扩展，按顺序对应 PR |
| 对称内存 S2 | 按 PG/device 的 GroupStreamGuard 跨流串行化 | [#195947](https://github.com/pytorch/pytorch/pull/195947) | 新增 CUDA 路径 guard，revert 后已 reland |
| 对称内存 S3 | StoreExchange 序号按 PG/Store 隔离 | [#196350](https://github.com/pytorch/pytorch/pull/196350) | 多组 bootstrap 正确性修复 |
| 对称内存 S4 | CUDA multicast barrier、multicast rendezvous 共识回退/清理 | [#192861](https://github.com/pytorch/pytorch/pull/192861)、[#195596](https://github.com/pytorch/pytorch/pull/195596) | 设备 fast path 与失败回滚修复 |
| 对称内存 S5 | CUDA 清理跨 backend 同步、AllocationRef 析构不抛异常 | [#198306](https://github.com/pytorch/pytorch/pull/198306)、[#196003](https://github.com/pytorch/pytorch/pull/196003) | 资源生命周期与故障降级 |
| 对称内存 S6 | NVSHMEM 对象 barrier/put_signal/wait_signal | [#192579](https://github.com/pytorch/pytorch/pull/192579) | 新增仅 P2P 可达 peer 的信号实现，网络 NYI |
| 对称内存 S7 | NVSHMEM signal pad 清零/发布竞态 | [#196546](https://github.com/pytorch/pytorch/pull/196546) | 分配和首次信号正确性修复 |
| 对称内存 S8 | NVSHMEM A2AV shared-memory/offset 竞态与 3.7.2 tile API | [#192300](https://github.com/pytorch/pytorch/pull/192300)、[#194279](https://github.com/pytorch/pytorch/pull/194279) | kernel 正确性及版本适配，按顺序对应 PR |
| 对称内存 S9 | NCCL host-side CFT 端点查询与硬件栈测试门控 | [#191685](https://github.com/pytorch/pytorch/pull/191685)、[#194299](https://github.com/pytorch/pytorch/pull/194299) | NCCL/CUDA/硬件条件能力及测试门控 |
| 对称内存 S10 | 共享 devicecomm registry 跨 DSO 可见性 | [#193942](https://github.com/pytorch/pytorch/pull/193942) | 与 EP 同一 PR，不重复计数 |
| 对称内存 S11 | ROCm >=7.14 amd_smi build-time 依赖 | [#192520](https://github.com/pytorch/pytorch/pull/192520) | AMD 构建变化，非 NPU 通用 gap |
| transport TR1 | 公共单边 read/write、registry/entry point、NIXL 实现 | [#195643](https://github.com/pytorch/pytorch/pull/195643)、[#197032](https://github.com/pytorch/pytorch/pull/197032) | 独立 transport 新增，非 HCCL PG 自动承接 |
| transport TR2 | Store/rank 连接 bootstrap | [#198889](https://github.com/pytorch/pytorch/pull/198889) | 新增连接引导，内存 descriptor 仍由应用交换 |
| transport TR3 | 版本化 descriptor、memory/view/alias 注册生命周期 | [#195643](https://github.com/pytorch/pytorch/pull/195643)、[#197032](https://github.com/pytorch/pytorch/pull/197032) | 公共 API 及 NIXL 新增实现，不另造 PR |
| transport TR4 | 异步 Work/wait_all、timeout/cancellation 和 DMA 保活 | [#195643](https://github.com/pytorch/pytorch/pull/195643)、[#197032](https://github.com/pytorch/pytorch/pull/197032) | 公共 API 及 NIXL 新增实现，不等于取消 DMA |
| transport TR5 | CUDA stream read/write、排序与 capture/replay | [#198918](https://github.com/pytorch/pytorch/pull/198918) | CUDA/Linux 条件的新增流桥 |
| transport TR6 | 可重试 close/close_async 生命周期及状态注释 | [#197032](https://github.com/pytorch/pytorch/pull/197032)、[#198890](https://github.com/pytorch/pytorch/pull/198890) | #197032 实现，#198890 注释说明，不能算第二个新功能 |
| 诊断 / HealthCheck | abort hook 置健康状态，控制面与跨 rank 后端 FR dump 联动 | [#199092](https://github.com/pytorch/pytorch/pull/199092) | 新增链路，HCCL 仍需公共 hook 接入 |
| 诊断 / FR | 后端 attach/完成竞态及跨 rank op/ANY_SOURCE/非均匀 A2A 解析 | [#192233](https://github.com/pytorch/pytorch/pull/192233)、[#192858](https://github.com/pytorch/pytorch/pull/192858) | 公共 FR 功能与后续修复，非新增 HCCL 原语 |
| 诊断 / FR | Python 3.15 get_type_hints 公共 typing API | [#197320](https://github.com/pytorch/pytorch/pull/197320) | 离线分析工具兼容性修复 |
| 诊断 / watchdog | Pure-Python watchdog，CPU timer 与 CUDA stream 监测 | [#192075](https://github.com/pytorch/pytorch/pull/192075) | 新增工具，CUDA stream 路径需 NPU 独立适配 |
| 后端扩展 / nccl4py | 新增后端、重构和 extended-backend 接入 | [#191703](https://github.com/pytorch/pytorch/pull/191703)、[#196331](https://github.com/pytorch/pytorch/pull/196331)、[#198000](https://github.com/pytorch/pytorch/pull/198000) | 三步演进，仍是 CUDA/NCCL 具体实现 |
| Elastic | rendezvous CAS 失败后的可配置随机退避 | [#185930](https://github.com/pytorch/pytorch/pull/185930) | 并发 rendezvous 增强 |
| Elastic | ErrorHandler 传 fn_name 与记录 entrypoint 成功 | [#194269](https://github.com/pytorch/pytorch/pull/194269)、[#194746](https://github.com/pytorch/pytorch/pull/194746) | 两项记录增强，按顺序对应 PR |
| DDP 通信 hook | 量化 hook Future 等待与显式 all-gather output buffer | [#192281](https://github.com/pytorch/pytorch/pull/192281) | 包含在 NCCL2 默认化 PR 中，不是新量化算法 |

## 附录 F：PPT 更新对应 PR、提交证据与版本边界

本次索引覆盖 **29 项核心并行映射、43 项通信/容错映射**，合计 **96 个去重 PR**（包括既有基础、来源/回移植与已撤回项，不等于新增功能数）。本地完整提取 `v2.14.0..v2.15.0-rc4` 的 **3,129 条提交**，按 commit subject/Pull-Request 标记逐项匹配，另核对两项 2.14 基础。只把固定提交包含的实现记作 RC4 能力；不以当前 main 或 PR 页面最新 diff 代替 RC4。

**回移植关系：** lazy_init 的原始 PR 为 [#200020](https://github.com/pytorch/pytorch/pull/200020)，release/2.15 回移植为 [#200291](https://github.com/pytorch/pytorch/pull/200291)。RC4 提交 `621d26e6776` 的正文包含原始 PR 和 cherry-pick 来源，GitHub 回移植页面也明确标出 release/2.15；两者是同一项能力。

**历史及撤回边界：**

| 领域 | 对应更新点 | PR（可直接打开） | 版本/性质说明 |
| --- | --- | --- | --- |
| 既有基础 | Backend/ProcessGroup 重配置接口及 NCCL2 reconfigure | [#186298](https://github.com/pytorch/pytorch/pull/186298)、[#189359](https://github.com/pytorch/pytorch/pull/189359) | 两个 PR 均已进入 2.14，不计作 2.15 新增 |
| 已撤回 | parameter-contiguous all_gather_offset | [#187642](https://github.com/pytorch/pytorch/pull/187642)、[#195516](https://github.com/pytorch/pytorch/pull/195516) | RC4 前已 revert，不列保留能力 |
| 已撤回 | 对称内存操作接入 distributed watchdog | [#193834](https://github.com/pytorch/pytorch/pull/193834) | RC4 前已 revert；独立 Python watchdog #192075 保留 |

CP 轮转、负载均衡、自定义分片框架，以及 flat TokenSwitch 原有自动微分，按 §4.1/4.2 的 2.14 代码基础处理。HCCL/NPUSHMEM 的历史 gap 和本地未提交 PTA 补丁没有可列作上游 2.15 新增的 PR，仍按附录 B/E 说明。

### 附录F：PR 原始标题与固定提交索引

| PR | 本地落地主提交标题 | 固定基线内状态 | 提交证据（按实现/revert/reland 顺序） |
| --- | --- | --- | --- |
| [#185930](https://github.com/pytorch/pytorch/pull/185930) | [Elastic][Distributed] Add configurable randomized backoff after failed rendezvous state writes | RC4 包含该提交 | [bb63328c063](https://github.com/pytorch/pytorch/commit/bb63328c063ab885f62f554fd3a35603432ee7eb) |
| [#186298](https://github.com/pytorch/pytorch/pull/186298) | c10d: add reconfigure fault-tolerance interfaces to Backend and ProcessGroup | 2.14 既有基础 | [3716c38ab15](https://github.com/pytorch/pytorch/commit/3716c38ab157b3a2e9625ab22f6eb8e9671b8cd7) |
| [#187642](https://github.com/pytorch/pytorch/pull/187642) | Add parameter-contiguous all-gather (symm_mem.all_gather_offset) | RC4 前已撤回 | [748dc51db9d](https://github.com/pytorch/pytorch/commit/748dc51db9dd19a621b6dda3d88b48dfe5e8274d)<br>revert [805f673869b](https://github.com/pytorch/pytorch/commit/805f673869b572d01224f34ebf287e8a18f244fa) |
| [#187784](https://github.com/pytorch/pytorch/pull/187784) | [TokenSwitch] Add expert-major dispatch layout | RC4 包含该提交 | [e6774e7932d](https://github.com/pytorch/pytorch/commit/e6774e7932d50ee8f1e1bf1b0138dc4ac1c3b206) |
| [#187785](https://github.com/pytorch/pytorch/pull/187785) | [TokenSwitch] Add symmetric-memory zero-copy dispatch/combine | RC4 包含该提交 | [10a2f3aa6ab](https://github.com/pytorch/pytorch/commit/10a2f3aa6abef3a84ad0ba37007fbce4d4681a6b) |
| [#188698](https://github.com/pytorch/pytorch/pull/188698) | Make Fsspec filesystem checkpointing public and exposing cache_staged_state_dict to enable async save | revert 后已 reland，RC4 保留 | [9a9b93ace47](https://github.com/pytorch/pytorch/commit/9a9b93ace472ef1e329f7bbef1f45a0f89f8dc1b)<br>revert [67148e2b813](https://github.com/pytorch/pytorch/commit/67148e2b81383e620af0518666619b65080e29e4)<br>[91a0edaa2da](https://github.com/pytorch/pytorch/commit/91a0edaa2dabeabc8883d722c6055d772ba48a71) |
| [#188766](https://github.com/pytorch/pytorch/pull/188766) | [CP] Fix FlexCP + load balancing enabled + aot_fx_trace issue | RC4 包含该提交 | [53126a784b3](https://github.com/pytorch/pytorch/commit/53126a784b3327da0a681a42d1613420967af2a2) |
| [#189359](https://github.com/pytorch/pytorch/pull/189359) | [c10d][nccl2] Add fault tolerance (reconfigure) support with backend-agnostic tests | 2.14 既有基础 | [2d8b81a2ec1](https://github.com/pytorch/pytorch/commit/2d8b81a2ec1e0b1dbd3da7a31b715198c0ff23c3) |
| [#189655](https://github.com/pytorch/pytorch/pull/189655) | [distributed] Add DeviceMesh.abort() API | RC4 包含该提交 | [5711f1a4586](https://github.com/pytorch/pytorch/commit/5711f1a4586cb0a3dbb3d67538df814db48f94f4) |
| [#190524](https://github.com/pytorch/pytorch/pull/190524) | [c10d] Batch DDP reducer bucket-to-grad copy-out with _foreach_copy_ | RC4 包含该提交 | [8fa740aad04](https://github.com/pytorch/pytorch/commit/8fa740aad0437568cbe424b1f1759b09ecc242ca) |
| [#190942](https://github.com/pytorch/pytorch/pull/190942) | Add more ops support for functional all_reduce | RC4 包含该提交 | [83296c3e43e](https://github.com/pytorch/pytorch/commit/83296c3e43ed02cef6184ba879f6a7f08886338f) |
| [#191685](https://github.com/pytorch/pytorch/pull/191685) | [c10d][CFT] Expose NCCL CFT logical endpoints from symmetric memory | RC4 包含该提交 | [23986a7f3c3](https://github.com/pytorch/pytorch/commit/23986a7f3c31d7c36ee0bf2dcb20405cd2d28801) |
| [#191703](https://github.com/pytorch/pytorch/pull/191703) | Add nccl4py c10d backend | RC4 包含该提交 | [8a1fcefd884](https://github.com/pytorch/pytorch/commit/8a1fcefd8841eab17100298cf3d998e7a1a8300a) |
| [#192075](https://github.com/pytorch/pytorch/pull/192075) | Add a Pure-Python c10d watchdog | RC4 包含该提交 | [256a7d6d077](https://github.com/pytorch/pytorch/commit/256a7d6d077d1a10f86069056246554e440cc92f) |
| [#192233](https://github.com/pytorch/pytorch/pull/192233) | [c10d] Flight recorder for backends without native support, and dump it on failure | RC4 包含该提交 | [884470b7e3b](https://github.com/pytorch/pytorch/commit/884470b7e3b92dd5188ebe68b2b06831609f171f) |
| [#192281](https://github.com/pytorch/pytorch/pull/192281) | [c10d] Make nccl2 the default NCCL backend | revert 后已 reland，RC4 保留 | [4078ac41bdf](https://github.com/pytorch/pytorch/commit/4078ac41bdf75d5da306a8214384bfa54c85c4b6)<br>revert [5e2a477a0a5](https://github.com/pytorch/pytorch/commit/5e2a477a0a564e5d4870ba74f4d309d80cbed2b2)<br>[e632bee7b8c](https://github.com/pytorch/pytorch/commit/e632bee7b8c7e590b70bf70283dde89dc451c855) |
| [#192300](https://github.com/pytorch/pytorch/pull/192300) | [SymmMem] Fix out-of-bounds shared memory write in NVSHMEM allToAllV_2d | RC4 包含该提交 | [315aa3a084e](https://github.com/pytorch/pytorch/commit/315aa3a084eb615eefc13c8d48e7a7c6cff3af61) |
| [#192520](https://github.com/pytorch/pytorch/pull/192520) | [ROCm] Add amd_smi as a build time dependency on ROCm 7.14 and after | RC4 包含该提交 | [29731aef943](https://github.com/pytorch/pytorch/commit/29731aef9432c1bf3a57ad42131d9d5f955c2410) |
| [#192579](https://github.com/pytorch/pytorch/pull/192579) | [symm_mem] Implement NVSHMEM signaling APIs | RC4 包含该提交 | [2149f51cf4f](https://github.com/pytorch/pytorch/commit/2149f51cf4f80d0a2d98d250610d2bcf175102f7) |
| [#192854](https://github.com/pytorch/pytorch/pull/192854) | c10d: support collective time estimation in nccl2 | RC4 包含该提交 | [a9a233224fc](https://github.com/pytorch/pytorch/commit/a9a233224fc23fe39bb917a83e32dee8cdfdbd69) |
| [#192858](https://github.com/pytorch/pytorch/pull/192858) | [c10d] Fix flight recorder attach for the default nccl name, and a completion race | RC4 包含该提交 | [a3af108f098](https://github.com/pytorch/pytorch/commit/a3af108f09801873db6204d2eecaddf27e875a45) |
| [#192861](https://github.com/pytorch/pytorch/pull/192861) | c10d/symm_mem: use multimem in CUDA barrier | RC4 包含该提交 | [8b5ec6266b0](https://github.com/pytorch/pytorch/commit/8b5ec6266b028f64fd3bc4b8df3eeffee8d48173) |
| [#192895](https://github.com/pytorch/pytorch/pull/192895) | c10d: initialize nccl2 communicators eagerly | RC4 包含该提交 | [5ad9b8adb58](https://github.com/pytorch/pytorch/commit/5ad9b8adb58904fa51d72bb483f93b8514080068) |
| [#193115](https://github.com/pytorch/pytorch/pull/193115) | Make is_symm_mem_enabled_for_group() not require deprecated enable_symm_mem_for_group() | RC4 包含该提交 | [35b14a9f2e0](https://github.com/pytorch/pytorch/commit/35b14a9f2e0ea67680929967f505f6a723cb3381) |
| [#193237](https://github.com/pytorch/pytorch/pull/193237) | [c10d] Bind local rank before eager NCCL2 initialization | RC4 包含该提交 | [05b558d4e79](https://github.com/pytorch/pytorch/commit/05b558d4e79ea7a049dbc351a9067f0bf2a63faf) |
| [#193239](https://github.com/pytorch/pytorch/pull/193239) | [c10d] Release unused functional Work results | RC4 包含该提交 | [4310195f8a7](https://github.com/pytorch/pytorch/commit/4310195f8a7c4a8bc462b56a073c70fc9c9bbf64) |
| [#193686](https://github.com/pytorch/pytorch/pull/193686) | [FSDP2] Record the consumer stream on the reduce-scatter output when a backend frees eagerly | RC4 包含该提交 | [2756fe2e8ad](https://github.com/pytorch/pytorch/commit/2756fe2e8ad44fb3259e5e3e260ed4e18bddb5b4) |
| [#193834](https://github.com/pytorch/pytorch/pull/193834) | Wire symmetric memory operations to the distributed watchdog | RC4 前已撤回 | [6dd4bb66b6b](https://github.com/pytorch/pytorch/commit/6dd4bb66b6b5dbff7d0cf8ab6bebe2c738c62505)<br>revert [f5965d37971](https://github.com/pytorch/pytorch/commit/f5965d379713a37b515acd3f19a0bdbf165645b7) |
| [#193868](https://github.com/pytorch/pytorch/pull/193868) | Add more ops support for functional all_reduce_coalesced | RC4 包含该提交 | [d90134f0827](https://github.com/pytorch/pytorch/commit/d90134f08279a253552db6ee766628a93c0dd137) |
| [#193892](https://github.com/pytorch/pytorch/pull/193892) | Introduce batched `wait_tensors` api for coalescing multi-output functional collectives | RC4 包含该提交 | [9c603a799ad](https://github.com/pytorch/pytorch/commit/9c603a799add5df0195762d18f320b8bf00e848f) |
| [#193942](https://github.com/pytorch/pytorch/pull/193942) | Share `NCCLDevCommManager` singleton across DSOs | RC4 包含该提交 | [1b6b0f68714](https://github.com/pytorch/pytorch/commit/1b6b0f6871493507f38132c9bb88524a2816ee02) |
| [#194269](https://github.com/pytorch/pytorch/pull/194269) | [torchelastic] Thread entrypoint fn_name through ErrorHandler | RC4 包含该提交 | [253cf538c3c](https://github.com/pytorch/pytorch/commit/253cf538c3c24ce8739308d9caf4c2a07f5045d6) |
| [#194279](https://github.com/pytorch/pytorch/pull/194279) | [NVSHMEM] Bumped the nvshmem version to 3.7.2 | RC4 包含该提交 | [a289c1d4676](https://github.com/pytorch/pytorch/commit/a289c1d46762e8651c98deb2e7252a92b39b35cc) |
| [#194299](https://github.com/pytorch/pytorch/pull/194299) | [c10d] Gate NCCL CFT tests on CFT-capable GPU/driver/CUDA stacks | RC4 包含该提交 | [26b9ddd7f8a](https://github.com/pytorch/pytorch/commit/26b9ddd7f8a46a15067a7cdc789623f3cdee2cb1) |
| [#194434](https://github.com/pytorch/pytorch/pull/194434) | [FSDP2] Separate sharded and unsharded gradient dtypes | RC4 包含该提交 | [38d3f6fd0d6](https://github.com/pytorch/pytorch/commit/38d3f6fd0d6e7ea5b68ee3854e1033ff08a5c92c) |
| [#194746](https://github.com/pytorch/pytorch/pull/194746) | [torchelastic] Record entrypoint success in ErrorHandler | RC4 包含该提交 | [4fa6d10084e](https://github.com/pytorch/pytorch/commit/4fa6d10084ed086525328086fbaa8c30f794eda5) |
| [#194830](https://github.com/pytorch/pytorch/pull/194830) | [c10d] Decouple completion hooks from Work lifetime | RC4 包含该提交 | [5420ec4a4de](https://github.com/pytorch/pytorch/commit/5420ec4a4dea57e51d1e3b879db17ded50230d14) |
| [#194831](https://github.com/pytorch/pytorch/pull/194831) | [c10d] Move NCCL2 completion data into shared state | RC4 包含该提交 | [aa043e73c79](https://github.com/pytorch/pytorch/commit/aa043e73c7934c4fc39992464a1c475049a4b436) |
| [#195516](https://github.com/pytorch/pytorch/pull/195516) | [SymmMem] Also use `get_window_offset` in `all_gather_offset` | RC4 前已撤回 | [33ab10fbb0a](https://github.com/pytorch/pytorch/commit/33ab10fbb0a2a46defd9b4d6925fabc5f49c60e7)<br>revert [ffd2bfa51a5](https://github.com/pytorch/pytorch/commit/ffd2bfa51a5381c0bf43b4a329946a0b745665f1) |
| [#195536](https://github.com/pytorch/pytorch/pull/195536) | Do not dereference the absent backend when reusing one in setBackend | RC4 包含该提交 | [00ea4089643](https://github.com/pytorch/pytorch/commit/00ea408964339969e3a6e87025b0cfdec8905e73) |
| [#195596](https://github.com/pytorch/pytorch/pull/195596) | [symm_mem] Fix multicast rendezvous cleanup | RC4 包含该提交 | [fd23f0c97b4](https://github.com/pytorch/pytorch/commit/fd23f0c97b4688e450d13a100a28bec5e3221528) |
| [#195641](https://github.com/pytorch/pytorch/pull/195641) | [dtensor] Preserve zero-size ops during graph capture | RC4 包含该提交 | [e0a0522fcf6](https://github.com/pytorch/pytorch/commit/e0a0522fcf65335c41180b565229d82a7a036851) |
| [#195643](https://github.com/pytorch/pytorch/pull/195643) | Add Python distributed transport registry | RC4 包含该提交 | [3c48edca209](https://github.com/pytorch/pytorch/commit/3c48edca20965471ced698e0ade523d6c9ac3923) |
| [#195758](https://github.com/pytorch/pytorch/pull/195758) | [distributed] Validate the parent backend before split_group | RC4 包含该提交 | [e8430bed0fd](https://github.com/pytorch/pytorch/commit/e8430bed0fd5e742b51c1164b8cc8f5da7a038ea) |
| [#195947](https://github.com/pytorch/pytorch/pull/195947) | [symm_mem]: Add per-PG stream serialization for ops | revert 后已 reland，RC4 保留 | [f330d96c262](https://github.com/pytorch/pytorch/commit/f330d96c2625d36f0b45166515175a32cd41d3a9)<br>revert [78adf9bba83](https://github.com/pytorch/pytorch/commit/78adf9bba83ad59c973dfb000c5e29e0752a04cf)<br>[cd3a23a69e3](https://github.com/pytorch/pytorch/commit/cd3a23a69e366d1c77f0c14d69da2c0f038706c9) |
| [#195985](https://github.com/pytorch/pytorch/pull/195985) | [TokenSwitch] Hold `topk_idx` in `torch.int64` | RC4 包含该提交 | [1444a820223](https://github.com/pytorch/pytorch/commit/1444a820223be3c5b27914ba733ba76d2e7961ef) |
| [#196003](https://github.com/pytorch/pytorch/pull/196003) | [symm_mem] Don't throw from AllocationRef destructor | RC4 包含该提交 | [69465889df3](https://github.com/pytorch/pytorch/commit/69465889df3652d30e76a251b59eb87ad25f261b) |
| [#196077](https://github.com/pytorch/pytorch/pull/196077) | Register autograd for wait_tensors to fix zeroed coalesced collective grads | RC4 包含该提交 | [3bedf52efa5](https://github.com/pytorch/pytorch/commit/3bedf52efa586e30adff35746049d0bb99e2bd53) |
| [#196185](https://github.com/pytorch/pytorch/pull/196185) | replace all_gather with all_gather_single to implement all_gather_object | revert 后已 reland，RC4 保留 | [f04c503db43](https://github.com/pytorch/pytorch/commit/f04c503db43785c96eed9340d0bdd6d8a53333a1)<br>revert [e547995f0f7](https://github.com/pytorch/pytorch/commit/e547995f0f7a1a71b9d0e001398b0f5c3ce0787b)<br>[d80e6241ea9](https://github.com/pytorch/pytorch/commit/d80e6241ea9ac0c86e41ee2d209b804b2805c03a) |
| [#196331](https://github.com/pytorch/pytorch/pull/196331) | [c10d] [PyBackend] NCCL4Py backend refactor and requested changes | RC4 包含该提交 | [15a754ff01f](https://github.com/pytorch/pytorch/commit/15a754ff01fcd3854709f4d388f0a7ffb3bb93db) |
| [#196348](https://github.com/pytorch/pytorch/pull/196348) | [FSDP2] Avoid division-by-one allocation for singleton shards | RC4 包含该提交 | [6911c3f96e7](https://github.com/pytorch/pytorch/commit/6911c3f96e75fee5a8b5e394ebecf1b52ad4a073) |
| [#196350](https://github.com/pytorch/pytorch/pull/196350) | symm_mem: Scope the StoreExchange sequence counter to the process group | RC4 包含该提交 | [3f9d4ad6ac8](https://github.com/pytorch/pytorch/commit/3f9d4ad6ac8283e5ea3b660942c642678cd7fd94) |
| [#196460](https://github.com/pytorch/pytorch/pull/196460) | [FSDP] Clear deferred all-gather state after backward | RC4 包含该提交 | [a046a49d51e](https://github.com/pytorch/pytorch/commit/a046a49d51ee234eada20e50e7355e6c09ede4bf) |
| [#196462](https://github.com/pytorch/pytorch/pull/196462) | [pipelining] Expose scoped stage forward context | RC4 包含该提交 | [ff7b2397ae6](https://github.com/pytorch/pytorch/commit/ff7b2397ae6cdb8dd085fd1f9248ba4bb06165b3) |
| [#196463](https://github.com/pytorch/pytorch/pull/196463) | [pipelining] Allocate receive buffers just in time | RC4 包含该提交 | [6f8b7008e7a](https://github.com/pytorch/pytorch/commit/6f8b7008e7a4a66f428296141b243bc30b4ea348) |
| [#196464](https://github.com/pytorch/pytorch/pull/196464) | [pipelining] Analyze pipeline activation liveness from schedules | RC4 包含该提交 | [319fa4b168c](https://github.com/pytorch/pytorch/commit/319fa4b168c2b68b4bf00ddbabcecde16344cde1) |
| [#196546](https://github.com/pytorch/pytorch/pull/196546) | [SymmMem] Fix signal pad zeroing race in NVSHMEM allocator | RC4 包含该提交 | [d232af7b2f8](https://github.com/pytorch/pytorch/commit/d232af7b2f8cf7630961bf80fe42a3a36f268db2) |
| [#196626](https://github.com/pytorch/pytorch/pull/196626) | [fsdp2][mp] per-param mixed_precision policy | RC4 包含该提交 | [0fbc42e05ed](https://github.com/pytorch/pytorch/commit/0fbc42e05edb6a418b1ef124530767eead77e337) |
| [#196640](https://github.com/pytorch/pytorch/pull/196640) | [FSDP2] Add gradient accumulation finalization API | revert 后已 reland，RC4 保留 | [19f854690fd](https://github.com/pytorch/pytorch/commit/19f854690fd3fdf73b6d9a17bfb469a9517059a5)<br>revert [3b6c63e7f3f](https://github.com/pytorch/pytorch/commit/3b6c63e7f3f189dd2861fe9fdad313bc24c1ffd8)<br>[c08a32bf7be](https://github.com/pytorch/pytorch/commit/c08a32bf7be1ed42696659654f15d0818c508d6a) |
| [#196641](https://github.com/pytorch/pytorch/pull/196641) | [Pipeline] Support outer gradient accumulation | revert 后已 reland，RC4 保留 | [affe28881a3](https://github.com/pytorch/pytorch/commit/affe28881a3c514048f1244406c69fad69e54a96)<br>revert [7d9f39f49ec](https://github.com/pytorch/pytorch/commit/7d9f39f49ec74cddc08ad352b375e2bdc2d65bbd)<br>[8f8b6f9b466](https://github.com/pytorch/pytorch/commit/8f8b6f9b4668e8f4ba676384b605752e8b0bd6d4) |
| [#196651](https://github.com/pytorch/pytorch/pull/196651) | [PyTorch][DDP] Add caller-controlled backward finalization | RC4 包含该提交 | [2e00868157c](https://github.com/pytorch/pytorch/commit/2e00868157c8128d04075e60c96356b952981182) |
| [#196665](https://github.com/pytorch/pytorch/pull/196665) | [c10d] Let backends own split Store isolation | RC4 包含该提交 | [7fc7f64d66f](https://github.com/pytorch/pytorch/commit/7fc7f64d66f6f49c5c4164b2ad2d8259b52259db) |
| [#196666](https://github.com/pytorch/pytorch/pull/196666) | [pipelining] Derive directed P2P groups from stage placement | RC4 包含该提交 | [a5387012216](https://github.com/pytorch/pytorch/commit/a5387012216f9aa654cf18d7119d754bce5c9cd3) |
| [#196706](https://github.com/pytorch/pytorch/pull/196706) | [pipelining] Stagger FSDP unshards across schedule compute | RC4 包含该提交 | [773e64528de](https://github.com/pytorch/pytorch/commit/773e64528dece0f792551b0d2c4607ab24136d24) |
| [#196724](https://github.com/pytorch/pytorch/pull/196724) | [FSDP2] Support asynchronous gradient finalization | RC4 包含该提交 | [8a945307eb6](https://github.com/pytorch/pytorch/commit/8a945307eb640b5495b7d1d2f9c3c15211d5bde2) |
| [#196725](https://github.com/pytorch/pytorch/pull/196725) | [Pipeline] Defer FSDP gradient reduction waits | RC4 包含该提交 | [0993a6c6693](https://github.com/pytorch/pytorch/commit/0993a6c66933eecdcfddbdc79a80f702067bc367) |
| [#196726](https://github.com/pytorch/pytorch/pull/196726) | [Pipeline] Add explicit send wait actions | RC4 包含该提交 | [b56e72b78f9](https://github.com/pytorch/pytorch/commit/b56e72b78f9db0c4b376d474fd7db2a7eb0057ca) |
| [#196727](https://github.com/pytorch/pytorch/pull/196727) | [Pipeline] Enforce an outstanding send budget | RC4 包含该提交 | [38cca96300d](https://github.com/pytorch/pytorch/commit/38cca96300da024842405ecefa081e4761254922) |
| [#196963](https://github.com/pytorch/pytorch/pull/196963) | [Pipeline] Release forward outputs after sends complete | RC4 包含该提交 | [3e4e742a98a](https://github.com/pytorch/pytorch/commit/3e4e742a98ad43267eb5c5d128b53a9df9386d13) |
| [#197032](https://github.com/pytorch/pytorch/pull/197032) | Add NIXL distributed transport | RC4 包含该提交 | [fc070dcc5b6](https://github.com/pytorch/pytorch/commit/fc070dcc5b62bcaea5d08e7f9fe94aa604178614) |
| [#197065](https://github.com/pytorch/pytorch/pull/197065) | [xpu][symm_mem] Enable SymmetricMemory MemPool on XPU | RC4 包含该提交 | [6b5c7ad1812](https://github.com/pytorch/pytorch/commit/6b5c7ad181277ba21aa48b1dc03786ab95f68ad4) |
| [#197320](https://github.com/pytorch/pytorch/pull/197320) | [3.15] Use public typing API in flight_recorder | RC4 包含该提交 | [d29a406c79b](https://github.com/pytorch/pytorch/commit/d29a406c79bac3835942e5404aa05a8a0a405c77) |
| [#197327](https://github.com/pytorch/pytorch/pull/197327) | [FSDP2] fix crash during unsharding in inference mode | RC4 包含该提交 | [529cbcaf157](https://github.com/pytorch/pytorch/commit/529cbcaf1575cd70a53fe533176281536bf687fe) |
| [#197488](https://github.com/pytorch/pytorch/pull/197488) | [pipelining] Simplify pipeline communication initialization | RC4 包含该提交 | [b67b9bdc37f](https://github.com/pytorch/pytorch/commit/b67b9bdc37f6ac9114b5335e19cde7f5f182e57d) |
| [#197504](https://github.com/pytorch/pytorch/pull/197504) | [autograd] Expose explicit grad_dtype configuration | RC4 包含该提交 | [5f709017675](https://github.com/pytorch/pytorch/commit/5f7090176755fe897ac6d52bc850ed083f5baa6b) |
| [#197568](https://github.com/pytorch/pytorch/pull/197568) | [c10d] Split only from compatible parent backends | RC4 包含该提交 | [f7040532a05](https://github.com/pytorch/pytorch/commit/f7040532a0501875b0e3d2787866d9a992353920) |
| [#198000](https://github.com/pytorch/pytorch/pull/198000) | [c10d] [NCCL4PyBackend] Migrate NCCL4PyBackend to extended backend | RC4 包含该提交 | [9d65c413857](https://github.com/pytorch/pytorch/commit/9d65c413857a1591f14348fc43c2dd54c009757d) |
| [#198168](https://github.com/pytorch/pytorch/pull/198168) | [DTensor] Clamp SymInt _select_split_tensor so leftover ranks can be empty | RC4 包含该提交 | [44d1e74ad6a](https://github.com/pytorch/pytorch/commit/44d1e74ad6a837107dba15beafd91426ae76b6ba) |
| [#198250](https://github.com/pytorch/pytorch/pull/198250) | [CP]Use the actual block mask block size when creating CP mask | RC4 包含该提交 | [f5ea2cde407](https://github.com/pytorch/pytorch/commit/f5ea2cde4074c49ee0cc4ca99c68ad0032232ced) |
| [#198251](https://github.com/pytorch/pytorch/pull/198251) | Forward PyProcessGroup reconfiguration through Python overrides | RC4 包含该提交 | [2263c4d06db](https://github.com/pytorch/pytorch/commit/2263c4d06db3f3d3e87b58c78cc14cc3a9149d44) |
| [#198306](https://github.com/pytorch/pytorch/pull/198306) | [symm_mem] Synchronize CUDA cleanup across backends | RC4 包含该提交 | [58a7a86d1c0](https://github.com/pytorch/pytorch/commit/58a7a86d1c0dc0f5ac8e185cbe41022b3b472787) |
| [#198417](https://github.com/pytorch/pytorch/pull/198417) | [fsdp2] Optionally keep unsharded storage across reshard | RC4 包含该提交 | [5c8e488ce74](https://github.com/pytorch/pytorch/commit/5c8e488ce746c6b97dee744a9e4ff3fca17071a1) |
| [#198536](https://github.com/pytorch/pytorch/pull/198536) | [DTensor] Migrate unbind sharding propagation to single-dim strategy | RC4 包含该提交 | [6b3fa57db87](https://github.com/pytorch/pytorch/commit/6b3fa57db8784a1dcd50663df1336c90977d3f2f) |
| [#198668](https://github.com/pytorch/pytorch/pull/198668) | [FSDP2] Defer gradient upcasts to the reduce-scatter copy-in | RC4 包含该提交 | [ff18741848a](https://github.com/pytorch/pytorch/commit/ff18741848a0b46898cdb5160e7cb3e16ad54aed) |
| [#198804](https://github.com/pytorch/pytorch/pull/198804) | [FSDP2] Keep the reduce-scatter output alive for the all-reduce hook | RC4 包含该提交 | [23a4b025790](https://github.com/pytorch/pytorch/commit/23a4b025790dec5b0a40e637a288fac09134f560) |
| [#198889](https://github.com/pytorch/pytorch/pull/198889) | Bootstrap transports from a Store and rank | RC4 包含该提交 | [d9055d37c6f](https://github.com/pytorch/pytorch/commit/d9055d37c6faab5e986f3d5622bc8a9f1d3ad000) |
| [#198890](https://github.com/pytorch/pytorch/pull/198890) | Comment NIXL transport lifecycle states | RC4 包含该提交 | [42c892a1eef](https://github.com/pytorch/pytorch/commit/42c892a1eef5dd839d7bc8e64bd96dfebcfa1b0e) |
| [#198918](https://github.com/pytorch/pytorch/pull/198918) | Add CUDA stream transport operations | RC4 包含该提交 | [7da85ca47b7](https://github.com/pytorch/pytorch/commit/7da85ca47b7aec4f5dc133d856bb8ec5fc5b36c1) |
| [#199092](https://github.com/pytorch/pytorch/pull/199092) | Add NCCL2 debug server health checks | RC4 包含该提交 | [c672d465390](https://github.com/pytorch/pytorch/commit/c672d465390c5ec14c27e9bf1aeb214caa2c44d2) |
| [#199110](https://github.com/pytorch/pytorch/pull/199110) | [detailed][DDP] Lazy allocate reducer buckets in backward | RC4 包含该提交 | [a44c4cfbe72](https://github.com/pytorch/pytorch/commit/a44c4cfbe72b9ae172d2908f736e537dc2dc7e94) |
| [#199240](https://github.com/pytorch/pytorch/pull/199240) | [c10d][nccl2] Port torchcomms shrink/grow reconfigure fast path | RC4 包含该提交 | [b3cd2731522](https://github.com/pytorch/pytorch/commit/b3cd2731522cfdaf2beb3d26966b0b614956d5db) |
| [#199263](https://github.com/pytorch/pytorch/pull/199263) | [c10d][nccl2] Wait for nonblocking split/shrink child initialization | RC4 包含该提交 | [89492c102ed](https://github.com/pytorch/pytorch/commit/89492c102edbb5378e03b660810a6640a4c9d462) |
| [#199677](https://github.com/pytorch/pytorch/pull/199677) | [FSDP2] Join pending all-gather with device stream | RC4 包含该提交 | [6fb6ef21931](https://github.com/pytorch/pytorch/commit/6fb6ef21931fa1be2b171f5f5542730663afcf86) |
| [#199733](https://github.com/pytorch/pytorch/pull/199733) | [FSDP2] Copy byte payloads bytewise in the single-rank all-gather path | RC4 包含该提交 | [4adc5dee904](https://github.com/pytorch/pytorch/commit/4adc5dee90432ca3c13a9386e7732fdd08f054e1) |
| [#200020](https://github.com/pytorch/pytorch/pull/200020) | 原始 lazy_init PR，经 [#200291](https://github.com/pytorch/pytorch/pull/200291) 回移植 | 来源 PR，勿与回移植重复计数 | [621d26e6776](https://github.com/pytorch/pytorch/commit/621d26e6776)（回移植） |
| [#200291](https://github.com/pytorch/pytorch/pull/200291) | [c10d] nccl2: add ProcessGroupNCCL.Options.lazy_init | RC4 包含该提交 | [621d26e6776](https://github.com/pytorch/pytorch/commit/621d26e677698ce76ff3ee8ca8a28fe535d0aae9) |

核查方法：本地 `git log <2.14 SHA>..<RC4 SHA>` 提取提交与 PR 标记，`git show --name-only` 核对实现落点，`git log -S` 查接口引入/移除。关键 PR 页面另核对 CP、HealthCheck、wait_tensors、NIXL、NCCL2 默认化及 lazy_init 回移植。表中 SHA 证据可以直接打开；页面打不开时仍可按本地对象复查，不宣称已经执行 PR 的硬件测试。