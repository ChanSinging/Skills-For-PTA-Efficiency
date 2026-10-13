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