# Kimi K3 在 Ascend A5 上的训练调试总结

整理日期：2026-10-27  
覆盖范围：本轮对话中的 A5 FlexAttention/Inductor 前置验证、K3 模型迁移、KDA 适配、PP/FSDP API 兼容、元数据通信、性能优化、Interleaved1F1B 尝试，以及后续 2.15/2.16 环境迁移记录。

本文汇总用户提供的日志与反馈，并核对了当前存档的补丁脚本。后续 2.15/2.16 结果补充自 2026-10-23 的《K3_PP_Debug_Summary_Torch_2.15_2.16.md》。本文不代表对 2026-10-27 最新上游代码重新完成了适配或验收。

## 1. 已取得的结果

本次问题并非单一 Triton 版本引起，而是模型仓、PyTorch、torch_npu、Triton-Ascend、第三方 KDA 实现之间存在多层接口与设备支持差距。

调试路径可以概括为：

1. 修复 Triton 包缺失与命名空间残留，恢复 Inductor 导入。
2. 逐项处理 NPU lowering、scheduler 和模板接口与上游 PyTorch 的差异。
3. 将 K3 中依赖 CUDA/CuTE 的 short-conv 与 KDA 路径接到 NPU 可执行实现。
4. 以 reference 路径先跑通小模型，再引入 native 分块计算和经过自测准入的 FLA-NPU 融合路径。
5. 适配 K3 stage 与旧 PP/FSDP 的前向缓存和梯度收尾契约。
6. 为 PP 元数据收发增加可观测性，并尝试非 batch object P2P 路径。
7. 在后续 2.15/2.16 环境中继续补齐编译接口、依赖和融合验证记录，获得短训跑通记录。

| 事项 | 已确认结果 | 证据边界 |
| --- | --- | --- |
| 2.14 前置 BlockMask 验证 | 修复后编译、执行通过 | 不等于 FlexAttention 前反向全部通过 |
| 初期 NPU KDA reference | 自测通过，并支持后续 K3 小模型 PP 调试 | 调试参考实现，不是高性能 KDA 内核 |
| hybrid native | 用户报告 dense、packed、all-empty 的输出及 7 个输入梯度对比通过；随后训练持续推进 | 最初 short-conv 测试独立失败，不能把前面几个 PASS 当作整套自测完成 |
| 早期 hybrid 训练 | 稳态日志由约 109–110 秒/step 改善到约 75 秒/step；TPS 从约 19 到约 27 | 是两段训练日志的表观改善，不是严格控制变量的算子基准 |
| 后续 torch 2.16 | 存档记录明确出现 backend=fused，并完成 10 步训练及进程组销毁 | 有明确证据的该轮实际 schedule 为 1F1B |
| 后续 torch 2.15 | 修复编译兼容和验证指纹后，用户确认完整跑通 | 最终步数、吞吐、实际 schedule 未在最后补齐 |
| 真正的多虚拟 stage Interleaved1F1B | 已处理构造参数与局部优化器分组问题 | 本记录没有完整的最终交错训练验收证据 |
| PP per-edge / 原生 split_group | 已分析能力缺口并提供验收脚本与适配设计 | 尚无本次完成 PTA C++ 实现、编包并在 A5 验收通过的证据 |

“loss 下降”“grad_norm 有限”“短训结束”说明训练能够推进，不能单独替代完整模型梯度、参数更新与长期收敛验证。

## 2. 环境和模型规模

### 2.1 早期 A5 环境

| 项目 | 对话中的实际信息 |
| --- | --- |
| 架构 | aarch64 |
| Python | 3.11.4，解释器位于 /usr/local/python3.11.4/bin/python3 |
| PyTorch | 2.14.0+cpu |
| torch_npu | 2.14.0 |
| CANN 路径 | /usr/local/Ascend/cann-9.2.0 |
| Triton-Ascend | 3.2.2，后切换到 3.6.0 |
| upstream Triton | 一度未安装，之后 pip list 显示 3.5.0 |
| 初期项目目录 | /home/cxy/titian/llama3，后为 /home/cxy/titian/k3 |
| 启动方式 | python -m torch.distributed.run，2/4/8 个进程 |

`torch==...+cpu` 不能据此解释为无法使用 NPU。NPU 能力由匹配的 torch_npu 扩展接入，应同时核对实际导入路径、构建提交和设备执行结果。

### 2.2 后续迁移环境

以下信息来自后续已存档的 2.15/2.16 调试记录：

| 项目 | 2.15 环境 | 2.16 环境 |
| --- | --- | --- |
| torch | 2.15.0.dev20261005+cpu | 2.16.0.dev20261019+cpu |
| torch_npu | 2.15.0.dev20261005+gitd5d764e | 2.16.0.dev20261019+git64969cc |
| Python | /root/miniconda3/envs/pt2.15/bin/python | /root/miniconda3/envs/cxy_2.15/bin/python |
| 项目目录 | /home/cxy/titian/k3_org_2.15 | /home/cxy/titian/k3_org |
| NPU 名称 | 日志显示 Ascend950DT_9582 | 日志显示 Ascend950DT_9582 |
| FLA 目标依赖 | flash-linear-attention / fla-core 0.5.2；FLA-NPU A5 26.10.0+main.dev7e39f96 | 同一适配所列目标依赖，实际安装以本机记录为准 |

环境名不是版本证据。名为 `cxy_2.15` 的环境实际安装了 torch 2.16，曾造成版本判断错误。裸 `torchrun` 的 shebang 也可能指向其他解释器。

### 2.3 不同阶段的模型不能混为一谈

- 最早验证使用 ToyFlexAttnLayer，hidden_dim=512、heads=8。
- 中途 OOM 来自 llama3 训练路径，输入 hidden_dim=4096，不能直接归为后面的小型 K3 debug 模型问题。
- K3 debug 日志报告总参数 23,585,008，active parameters 18,342,128，属于小模型调试配置。
- 小模型显存只有几百 MiB、计算利用率较低，不能据此判断完整规模 K3 的显存需求或吞吐。

## 3. 主要调试时间线

| 阶段 | 关键现象 | 处理与结论 |
| --- | --- | --- |
| 10 月 15 日，导入阶段 | triton.backends.compiler 不存在 | 排查发行包缺失及 namespace 残留 |
| 10 月 15 日，Test 1 | make_reduction 不接受 strict_sum | 定位 torch 与 NPU lowering 的参数契约差异 |
| 10 月 15 日，Test 2 | NPUCombinedScheduling 缺少 NVIDIA 调度属性 | 定位继承上游 CUDA 新方法后的初始化差异 |
| 10 月 15 日，进一步执行 | flex forward 内 SIGSEGV，rank0 exitcode=-11 | 已是 native 崩溃，尚未进入 PP Test 3 |
| 10 月 15 日，换包后 | Triton-Ascend 3.6.0 使编译推进，但继续出现 scheduler 错误 | 升级包不能替代接口适配 |
| 10 月 15 日，训练阶段 | seq_len=256 仍 OOM | 需要分析完整训练状态与设备占用 |
| 10 月 16–17 日 | Interleaved PP 初始化超时；K3 main 连续缺少 API | 分开处理通信现象和版本接口问题 |
| 10 月 17 日，KDA | CuTE short-conv 明确要求 CUDA tensor | 原有设备实现不支持 NPU，需替换计算后端 |
| 10 月 17–19 日 | reference 自测通过，开始整合 K3 PP | 单算子通过不代表多进程训练已适配 |
| 10 月 19 日，PP 初始化 | recv_object_list 等待约十分钟后 EI0006 | 增加 metadata 跟踪，尝试非 batch object P2P |
| 10 月 19 日，继续推进 | manual FSDP API、前向 cache API 缺失 | 保留旧运行时真实梯度归约及缓存生命周期 |
| 10 月 19 日，训练推进 | reference 路径约 109–110 秒/step | 识别为功能调通，性能仍不足 |
| 10 月 19 日，hybrid | native KDA 多项通过，short-conv oracle 比较失败 | 独立修正验证基准，未把失败吞掉 |
| 10 月 19 日，hybrid 训练 | 后续约 75 秒/step、TPS≈27 | 明显改善，但仍不是高效融合基线 |
| 10 月 20 日 | Interleaved 构造参数 max_active_stages 不兼容 | 包装构造及重新 lowering 调度动作 |
| 10 月 20 日 | Muon pattern 在某个 model part 无匹配参数 | 放宽每 part 限制，保留参数覆盖校验 |
| 10 月 21–23 日，后续迁移 | 2.15/2.16 再现编译、数据、融合准入问题 | 逐版本适配，最终取得短训跑通记录 |
| 10 月 22–27 日，能力梳理 | per-edge / splitting 是否支持、是否曾实测报错 | 区分源码分析、预期错误与用户实际日志 |

## 4. 前置验证：Triton、Inductor 与 FlexAttention

### 4.1 Triton 导入失败

最早错误：

~~~text
ModuleNotFoundError: No module named 'triton.backends.compiler'
~~~

环境检查同时显示：

- triton 发行包未安装；
- triton-ascend 3.2.2 声明依赖 triton==3.5.0；
- import triton 得到 namespace package，loader=None、file=None、version=None；
- triton/backends/compiler.py 不存在。

这组证据首先指向包内容不完整，不能以“import triton 没抛错”认定安装正常。后续 pip list 同时显示 triton 3.5.0 和 triton_ascend 3.2.2，也不能只根据这两个版本数字判断冲突；应核对该发行方式的依赖和文件归属。

pip check 还发现 torchvision 0.24.0 要求 torch 2.9.0，实际却是 torch 2.14；这为后面 torchvision 扩展加载失败提供了明确的版本不一致背景。其他 plotly、colorlog、OpenTelemetry 等缺依赖或冲突，应按实际触发路径分别处理。

### 4.2 strict_sum 与 reduction 接口

BlockMask 构建内部触发 aten.sum.dim_IntList：

~~~text
create_block_mask
  → _convert_mask_to_block_mask
  → mask.sum(...)
  → LoweringException
TypeError: make_reduction() got an unexpected keyword argument 'strict_sum'
~~~

此时失败发生在 NPU lowering 的接口匹配，不是 PP 调度或 HCCL 收发。

后续环境还出现名称为 `strict_reduction` 的相近问题。两者应按实际提交和调用签名分别记录，不能把它们写成一个可以无条件删除的参数。

### 4.3 NPUCombinedScheduling 继承 CUDA 新方法

先后出现：

~~~text
AttributeError: 'NPUCombinedScheduling' object has no attribute '_nv_universal_gemm_scheduling'
AttributeError: 'types.SimpleNamespace' object has no attribute 'is_nv_universal_gemm_fused_template'
~~~

第二条来自继续调用原 CUDA 方法时访问占位对象缺失的成员。给属性补一个假对象没有完成 NPU 调度适配，只是把错误推迟到下一次访问。

后续采用的原则是：NPU 显式覆盖尚未适配的入口，使用已核对的 NPU 或通用 BaseScheduling 语义；不为 NPU 伪造 NVIDIA GEMM 调度器。

### 4.4 Segmentation fault 的定位边界

增加同步日志后，setup、qkv projection 均已返回且完成同步；q/k/v 的形状为 (2, 8, 1024, 64)，来自不同 offset 的非连续 view。进程停在 flex forward，并输出 Fatal Python error: Segmentation fault。

早期 torchrun 还报告 rank0 exitcode=-11，随后向其他进程发送 SIGTERM。

因此可以确认：

- 崩溃发生在 Test 2 的单卡 FlexAttention 前向调用范围；
- 当时尚未进入 Test 3 的 PP schedule；
- 不是仅凭“长时间没日志”推测的普通卡死；
- 当前日志不能确定根因为非连续布局、Triton 编译器还是运行时驱动。

faulthandler 中大量 worker 等待栈、没有 Python frame 的线程，并未提供故障 C++ 线程的充分证据。GDB 日志很大时，应保留 signal 停点、当前线程 bt、全部线程 bt、相关 shared library；不能把普通线程池等待当作崩溃根因。后续只看到 Killed，也不足以在没有系统日志的情况下确定为 OOM killer。

### 4.5 警告与致命错误分开

ArgSort 整型回退 AiCPU、custom pass 缺少 uuid、autotune 未开启、弃用选项、tl.where 的 int8 条件、jax profiler 未安装等，分别影响性能、缓存或未来兼容性。它们不是本次所有异常的统一根因。

AutoBlockify 因 atomic 操作被禁用的警告，也不能仅凭时间邻近就认定为 SIGSEGV 根因。

## 5. 中途 OOM：与 K3 debug 问题分开记录

llama3 PP backward 的 OOM：

~~~text
Tried to allocate 112.00 MiB
NPU total capacity: 52.38 GiB
already allocated / current active: 42.10 GiB
free: 120.69 MiB
reserved by PyTorch: 43.47 GiB
~~~

序列长度降到 256 后仍失败，说明不能只按 attention 激活随序列长度变化来解释。需要同时检查模型切分、参数、梯度、优化器状态、microbatch 驻留、通信缓冲及其他设备占用。

reserved 与 allocated 差约 1.37 GiB，不符合“reserved 远大于 allocated”的强碎片证据。不能仅依赖错误消息中的通用建议，把 max_split_size_mb 当作确定修复。

能够执行到 PP backward，说明该配置下部分编译和前向链路已经推进；并不自动证明所有 A5 Inductor/FlexAttention 路径、反向精度或长训都通过。

## 6. K3 main 与旧运行时的 API 差距

### 6.1 导入与配置阶段

| 原始异常 | 所在层 | 判断与处理方向 |
| --- | --- | --- |
| cannot import analyze_pipeline_activation_liveness | torch.distributed.pipelining 导出 API | K3 main 依赖的运行时 API 不在当前 torch 中 |
| operator torchvision::nms does not exist | torchvision 导入、fake 注册 | 检查 torch/torchvision 组合及原生扩展加载 |
| Pipeline parallelism requires ... pipeline_per_edge_p2p | torchtitan.distributed.utils | 缺少配置接口，不是已触发 HCCL split 的证据 |
| MixedPrecisionPolicy 不接受 param_dtype_override_fn | FSDP mixed precision | 新参数契约不匹配；若实际使用 override，不能直接丢弃语义 |
| Unexpected keyword arguments with pre-split inputs: finalize_gradients | schedule.step | Trainer/engine 与 schedule 的控制接口不匹配 |

`finalize_gradients` 属于梯度收尾控制，不能仅为消除参数错误就随意塞进模型的 kwarg_mbs。适配需要保留每个调度边界上的真实归约和 final callback。

这些错误共同说明：仅升级 torch 的小版本号，不能保证最新 TorchTitan main 与当前 torch_npu nightly 完全匹配。应固定三者的实际提交与依赖。

### 6.2 K3 stage 的 manual FSDP finalization

K3 stage 使用新接口：

~~~python
self.submod.set_manual_backward_finalization(True)
~~~

旧环境缺少该接口。a5_k3_api_compile_patch.py 的已核对版本采用：

- 有原生 API 时使用原生 API；
- 缺失时，只在已静态核对的 NPU legacy 1F1B 路径中兼容；
- 检查 backward_maybe_with_nosync、perform_reduce_grad 和根 final callback；
- 保留 set_is_last_backward、set_requires_gradient_sync、post_backward 等旧语义；
- 不向 FSDPModule 添加空方法，不取消梯度归约。

该安装器自身的 legacy 接受范围是 1F1B、非跨 step 延迟归约，不能单凭它推导其他 schedule 已完成兼容。

### 6.3 前向缓存接口变化

用户实际遇到：

~~~text
AttributeError: 'AttnResPipelineStage' object has no attribute '_make_forward_chunk_state'
~~~

新 K3 stage 与旧 torch PP 对前向缓存的表示不同。补丁选择完整的一套契约：

- 原生 API 完整时使用 _forward_chunk_states / _make_forward_chunk_state；
- 已核对的旧路径使用 fwd_cache[chunk_id] = (output_tuple, input_values)；
- 保留原始 tensor、输入引用及 autograd 图；
- 同时处理 forward-only 清理，避免新旧 cache 混用。

这不是将输出 detach 后重新包装，也不是仅让属性查询不再报错。

### 6.4 安装器自身拒绝过一次不安全替换

用户执行 --apply / --check 时出现：

~~~text
ERROR: Unsafe read is not the expected log argument; refusing broad replacement
~~~

这是补丁预检拒绝对未知源码进行宽泛替换，不是训练算子错误。后续安装器扩大对合法 logger 表达形式的识别，但仍只修改预编译耗时日志中的读取。

针对 select_algorithm.wait_on_futures，已核对脚本把计时日志读取改为 .get(future, 0.0)，保留 Future.result() 和真实编译异常传播。它不是让编译失败变成成功。

## 7. KDA 首次设备错误与 reference 方案

### 7.1 原始 CuTE 路径只支持 CUDA

训练在 KDA 的 short_convolution 中进入 attention-gym CuTE 实现，报错：

~~~text
ValueError: x must be a CUDA FP16, BF16, or FP32 tensor with contiguous channels
~~~

这条校验同时涉及设备、dtype 和通道布局。输入在 NPU 上，仅调用 contiguous 或删除设备校验，不能让 CUDA/CuTE kernel 在 NPU 执行。

并且失败首先发生于 short-conv；即使替换它，也要继续确认后面的 KDA 内核和 backward 不再走 CUDA 专用实现。

### 7.2 a5_kda_reference_patch.py

目标是先建立可执行、可检查的 NPU 数学参考路径：

- 修改模型 attention/kda.py，并新增 kda_npu_reference.py；
- short-conv 使用普通 PyTorch、FP32 运算与 autograd；
- 保留 causal 语义、每个 packed 文档的边界、初始 history 和 inactive tail；
- KDA 接到可微分的 reference recurrence；
- 要求 CP=1，定位于小模型功能与 PP 调试；
- 保留 CUDA 原路径和安装前备份。

用户执行自测报告 PASS 后，可以继续做模型集成测试，但自测是另一个进程；训练 worker 仍需加载已落盘的模型改动和相关运行时 hook。一次 PASS 不代表 PP/FSDP 通信、activation remat 和所有布局都已经验证。

reference 的主要价值是建立正确性基准。逐 token recurrence 及其 autograd 图不适合用作长序列性能方案。

## 8. PP 元数据初始化超时与 a5_pp_metadata_compat

### 8.1 用户实际日志

多次异常停在：

~~~text
schedule.step
  → _initialize_pp_stages
  → _prepare_forward_infra
  → _forward_metadata_inference
  → _recv_meta
  → recv_object_list
  → HcclBatchSendRecv
EI0006: Getting socket times out
~~~

PP=4 和 PP=8 均出现过。rank7 的一轮日志在 11:07:58 打印几个 BlockMask kernel 的 benchmark 后停止，到 11:18:00 才报连接超时。

可以确认这是初始化期间的通信等待后超时，不能解释成“框架设置了十分钟延时保护，等完会继续训练”。等待 rank 也不一定是最先出错的 rank；上游 stage 编译慢、forward 抛错、尚未发出元数据，以及通信路径问题，都需要跨 rank 日志区分。

仅凭增加到 PP=8，不能认定是 recv 负载过大。这里交换的是初始化元数据，不是根据日志已经证明的大量训练 payload。

### 8.2 hook 的真实改动范围

当前存档 a5_pp_metadata_compat.py 不改写 site-packages 文件，而是在每个训练进程中包装 PipelineStage 的三个方法：

| 方法 | 调整 |
| --- | --- |
| _send_meta | NPU 下使用 send_object_list，use_batch 可配置 |
| _recv_meta | NPU 下使用 recv_object_list，use_batch 可配置 |
| _forward_metadata_inference | 增加 begin/done/error 与耗时日志 |

使用方式是在已有 NPU 配置模块中、Trainer/model 构造之前，由每个 worker 执行：

~~~python
from a5_pp_metadata_compat import install
install(use_batch=False, trace=True)
~~~

该模块：

- 仅对 NPU stage 替换元数据 object 收发；
- 保留原 group、device 和 peer global-rank 解析；
- 不添加 barrier，不修改 timeout 或 rank 映射；
- 不禁用正常训练的 batch P2P；
- 不替换 KDA，也不处理 FSDP 梯度归约；
- 无法修复尚未执行到 send 或已提前失败的上游 stage。

trace 的用途是判断双方是否进入 send/recv，以及耗时发生在 metadata inference 计算还是传输。切换设置或移除 hook 需要重新启动全部 worker。

### 8.3 与 hybrid 的关系

KDA hybrid 安装后，已有 metadata hook 并不会自动安装或消失。若这轮运行仍依赖该兼容路径，配置中仍需保留 import/install。

但旧 hook 直接使用 self.group；它没有实现按有向边选择 child group。它不能被当作 PR #196666 的适配层，也不应直接沿用来宣称完成 per-edge 验证。

## 9. a5_kda_hybrid_patch：从功能参考到分块/融合分发

### 9.1 实际写入与保护的文件

当前存档为 hybrid installer v2，验证逻辑相对 v1 更新，内嵌 runtime 保持相同。

实际写入：

1. torchtitan/models/common/attention/kda.py；
2. 新增 torchtitan/models/common/attention/kda_npu_hybrid.py。

脚本会读取并对下面五个文件做安装前后字节一致性检查：

| 路径表中的 key | 对应文件 | hybrid 行为 |
| --- | --- | --- |
| kimi | K3 pipeline_parallel/stage.py | 保护已有改动，不写入 |
| select | torch_npu/_inductor/select_algorithm.py | 保护已有改动，不写入 |
| fsdp | torch/distributed/fsdp/_fully_shard/_fully_shard.py | 保护已有改动，不写入 |
| stage | torch/distributed/pipelining/stage.py | 保护已有改动，不写入 |
| schedules | torch/distributed/pipelining/schedules.py | 保护已有改动，不写入 |

因此，路径表里出现 fsdp、schedules，不等于给这两个文件打了 patch。它们用于保护已有兼容结果，避免 KDA 优化覆盖 PP/FSDP 改动。

### 9.2 四种 backend

| backend | 实际计算方式 | 主要用途 |
| --- | --- | --- |
| reference | 慢速逐 token recurrence | 数值 oracle、功能排查 |
| native | 普通 PyTorch FP32 分块代数，保留可微状态 | 不依赖外部融合库的较快实现 |
| fused | FLA-NPU 提供的 AscendC KDA forward/backward | 条件满足且自测通过后的加速路径 |
| auto | 依据设备、dtype、维度、active tokens 与验证记录分发 | 在 native 和已验证 fused 之间选择 |

这里的 native 指普通 PyTorch 算子实现，不代表 torch_npu 已内置了完整 KDA 融合算子。fused 依赖的 FLA-NPU 也应与 PyTorch/PTA 内置功能区分。

### 9.3 native 的优化思路

reference 逐 token 推进状态；native 改为分块计算，将块内依赖组织成矩阵代数，减少逐 token Python 调度和小算子发射。

当前 runtime 支持 chunk_size=8/16/32/64，默认 32，solver 可选 matmul / triangular。它保留 packed 文档边界，跨文档状态重置，并处理空文档和 inactive tail。

short-conv 的常见无 history 路径也向量化到 token/文档维度，主要循环卷积宽度 W，而不是逐 token T 执行。仍使用普通 PyTorch 计算；不能把 KDA fused 的启用描述成 short-conv 也已自动替换成融合 kernel。

### 9.4 fused 的准入与精度/布局封装

已核对 runtime 的主要限制：

- CP=1；
- NPU、BF16；
- K=V=128 的目标维度；
- heads 和当前环境匹配的 fused 前反向验证记录；
- auto 模式默认 active tokens 阈值为 256，可通过 A5_KDA_FUSED_MIN_TOKENS 调整；
- 显式 fused 不因缺验证记录而静默回退，会直接报错。

阈值 256 是初始分发参数，不是对 A5 各模型、各布局完成 autotune 后的最优结论。capacity 与 active tokens 分别记录，避免用 padded 容量替代有效长度。

封装还负责 contiguous、forward/backward 布局转换、packed 分段、pad/crop、dtype 恢复，以及 7 类梯度返回：q、k、v、raw_gate、raw_beta、A_log、dt_bias。q/k 归一化与 beta sigmoid 留在普通 autograd 中，保留原始输入的链式求导。

本地实现经 _aclnn_ctypes 调用 FLA-NPU 底层接口；PR #12 相关片段还使用公开 fla_npu.ops.ascendc 入口。实现思路相近不等于逐行复制同一套公开加载逻辑。

### 9.5 configure(config) 改了什么

在已有配置函数末尾、创建 Trainer 前：

~~~python
from torchtitan.models.common.attention.kda_npu_hybrid import configure
return configure(config)
~~~

已核对 configure：

- 检查 context_parallel_degree=1；
- 将可用的 activation_remat / activation_checkpoint 字段设为 None；
- 从 local_compile_regions 中移除 gated_rmsnorm；
- 不重建 PP/FSDP 配置，也不关闭 FlexAttention/Inductor 总体配置。

这意味着性能对比还可能受到重计算策略变化影响。移除一个局部 compile region，也不自动证明外层 compile 完全不会捕获它。

### 9.6 最初 short-conv 自测失败

用户提供的输出先显示：

~~~text
PASS native torch.bfloat16 dense-256: output + all 7 gradients
PASS native torch.bfloat16 packed-512: output + all 7 gradients
PASS native torch.bfloat16 all-empty: output + all 7 gradients
AssertionError: short-conv output
~~~

这说明 KDA 测试项已通过，但整套自测没有通过。后续 v2 更新的是验证基准：

- 用独立 CPU FP64 conv1d + SiLU 作为 oracle；
- 使用实际送入设备的同一批输入数值；
- 避免设备 conv1d/HF32 行为污染参考值；
- 保持原容差，补充最大绝对误差、relative L2 和首个 mismatch；
- --self-test-conv 只测 short-conv，不生成 fused 准入记录。

不能将这次修复描述成放宽容差或忽略错误。runtime 本身在 v1/v2 之间保持相同。

## 10. 训练性能：已有改善和仍慢的原因

### 10.1 原始日志

reference 阶段：

| step | 时间 | loss | grad_norm | TPS |
| --- | --- | --- | --- | --- |
| 2 | 14:28:57.630 | 7.97318 | 1.8594 | 19 |
| 3 | 14:30:46.713 | 7.79981 | 2.0625 | 19 |
| 4 | 14:32:36.925 | 7.53807 | 2.6719 | 19 |

hybrid 后：

| step | 时间 | loss | grad_norm | TPS |
| --- | --- | --- | --- | --- |
| 2 | 16:31:49.756 | 7.97319 | 1.8594 | 27 |
| 3 | 16:33:04.527 | 7.80065 | 2.0625 | 27 |
| 4 | 16:34:19.617 | 7.53936 | 2.6719 | 27 |
| 5 | 16:35:34.182 | 7.28854 | 3.4844 | 27 |
| 6 | 16:36:49.318 | 7.02931 | 4.2188 | 27 |
| 7 | 16:38:04.457 | 6.72995 | 5.3125 | 27 |
| 8 | 16:39:19.568 | 6.48812 | 5.7812 | 27 |
| 9 | 16:40:34.589 | 6.18482 | 6.5625 | 27 |

按日志时间差计算：

- reference 的 step 2→3、3→4 平均约 109.648 秒；
- hybrid 的 step 2→9，7 个间隔平均约 74.976 秒；
- 表观 step 时间减少约 31.6%，对应约 1.46 倍；
- 打印的 TPS 从 19 到 27，增加约 42.1%。

时间差与打印 TPS 的比例不完全一致，可能受统计窗口和整数显示影响。没有完整固定数据、packing、并行、重计算和有效 token 数的成对记录，不能将 1.46 倍直接称为 KDA 算子净加速比。

### 10.2 microbatch tokens 增大不一定更快

用户观察 num_tokens_per_microbatch_per_dp_rank=128 时 TPS≈35，而 2048 时 TPS≈19；继续加大时速度更慢。

这个参数是每 microbatch token 预算，不应直接等同于单条序列长度。它还会影响实际 packed 文档、microbatch 数、padding 容量及每个 stage 的执行时间。

可确定的结构性因素是：reference 的逐 token recurrence 以及普通 PyTorch 分块仍有大量小算子与状态依赖。小型 debug 模型放在 PP=8 上，还可能受到 Python 调度、通信、pipeline bubble 和 stage 负载不均影响。

这些是需要 profiler 区分的瓶颈方向，不能只根据低 NPU 利用率确定为 HCCL 负载或某个 kernel 问题。没有 fused 后端选择日志和实际执行证据时，也不能把“hybrid 已安装”理解为“AscendC 加速已启用”。

### 10.3 为什么 MFU 一直显示 0.00%

MFU 需要有效的模型 FLOP 估计、吞吐口径和硬件 peak FLOPS。小模型、低吞吐时，按两位小数输出可以显示 0.00%；这不意味着设备完全没执行。

本次还需注意：

- 初期使用的是约 23.6M 参数的 K3 debug 配置，不能与 llama3 8B 的 MFU 直接比较；
- 后续存档记录指出设备 peak FLOPS 未定义时回退 A100，日志还曾打印 3.120e14，不能作为 A5 正式峰值；
- KDA 与模型 FLOP 统计覆盖应单独核对，不能在未审计时认定统计完整或直接认定缺失；
- TFLOPS 0.00 也有显示精度与统计口径问题。

因此，本轮可靠的早期性能证据是稳态 step 时间、有效 tokens/s 和明确的 backend，而不是未经校正的 MFU。

### 10.4 “adjusting timeout to 0:01:40” 不是整步限时

用户在 step 1 后看到：

~~~text
Synchronizing and adjusting timeout for all ProcessGroups to 0:01:40
~~~

后续约 108 秒、109 秒、110 秒的 step 仍继续产生。这说明该日志不能被解读为“每个训练 step 最多只能执行 100 秒”。进程组操作的超时与一次完整 step 的墙钟时间不是同一指标。

首步 TPS≈5/8 也不能用于稳态性能判断，其中包括懒编译、预编译、初始化和超时调整等开销。

## 11. 切换 Interleaved1F1B 的新增问题

### 11.1 max_active_stages 不兼容

用户实际报错：

~~~text
TypeError: ScheduleInterleaved1F1B.__init__() got an unexpected keyword argument 'max_active_stages'
~~~

表明 TorchTitan 的构造参数比当前 torch schedule 新。

已核对 a5_interleaved1f1b_compat.py：

- 只在当前进程包装 ScheduleInterleaved1F1B.__init__，不落盘修改 torch；
- 原生构造函数已有该参数时保留原函数；
- 对已核对的 legacy runtime，将 max_active_stages 传给 _add_unshard_reshard，再走原梯度归约与 P2P lowering；
- 保留 compute 顺序、gradient scaling、perform_reduce_grad；
- 检查每个逻辑 stage 的归约在全部 backward 后正确出现；
- 要求 fsdp_defer_gradient_reduction=False；
- 支持 full unshard lookahead 等明确范围，拒绝未适配的 CSV/Graph PP、bounded sends 等组合。

它不是简单删除不认识的参数。构造与动作计划自测通过，仍不能代替真实 A5 HCCL/FSDP 多 stage 训练。

### 11.2 某个 model part 的优化器 pattern 为空

用户实际报错：

~~~text
ValueError: Optimizer pattern '(?:attention...|feed_forward...)$' matched no parameters
~~~

PP 切分后，某个本地 model part 可能只有 norm、输出头等参数，不含 Muon 正则匹配的矩阵。对每个 part 都要求每种 optimizer pattern 非空，会误伤合法划分。

a5_pp_optimizer_patch.py 仅修改 torchtitan/components/optim/optimizer.py：

- 允许单个 model part 跳过没有匹配参数的 optimizer；
- 不创建 dummy optimizer；
- 保留原超参数、first-match 顺序与每个可训练参数恰好被覆盖一次的检查；
- 一个 pattern 在本 rank 的所有 model parts 中都未使用时仍报错，避免拼错正则后静默换优化器；
- 不新增分布式 collective。

这解决的是局部参数分组限制，不是自动适配 DistMuon 的 TP 参数布局。后续记录中 DistMuon 的 TP=1 限制仍需遵守。

### 11.3 不能以启动脚本名认定实际 schedule

后续 2.16 的脚本横幅虽然写 interleaved1f1b，但实际日志为：

~~~text
pp=2, dp_replicate=1, dp_shard=4, cp=1, tp=1, ep=2
Using pipeline schedule 1F1B with 8 microbatches and 2 stages.
Kimi K3 pipeline: 1 stage(s) on this rank [1]
~~~

因此，该轮有明确完成证据的是 1F1B。真正交错验收需要实际 schedule 类、每 rank 虚拟 stage 分配以及完整运行记录，通常应覆盖每 rank 至少两个逻辑 stage 的配置。

## 12. 后续 2.15/2.16 迁移中的补充修复

本节摘自已经存档的后续调试总结，补足当前线程中早期 2.14 路径之外的结果。

### 12.1 迁移时同时保留 tracked diff 和额外文件

迁移包包含 torchtitan_npu.patch 和 npu_extra_files.tar.gz：

- git apply 必须在目标仓库根目录执行，不能在仅存放迁移包的目录执行；
- tar -C 的目标目录必须预先存在；
- tracked diff 不包含未跟踪的 a5_*、配置、local_npu_kda 等文件；
- 修改源码 checkout 不会自动更新已经安装的 torch_npu wheel；
- 缺数据路径、缺 torchvision、数据分片/split 自动识别失败分别阻塞过启动，补齐本地数据后训练继续推进。

初始启动横幅中的 DP/TP/PP 组合，不代表最终实际 mesh。MoE 的 EP/TP 校验、DistMuon 的 TP 限制也需要在配置构造阶段满足，不能只删除断言。

### 12.2 编译修复按版本分开

| 问题 | 2.15 处理记录 | 2.16 处理记录 |
| --- | --- | --- |
| strict_reduction 参数 | lowering 接受 False；True 明确拒绝 | 早期单独修复，三文件模板包不包含该修复 |
| CUDA scheduler 新入口 | 使用已核对 BaseScheduling/NPU 语义 | 同类接口适配 |
| has_sub_parent_epilogue / SympifyError: [2, 2] | 关闭当前未适配的 sub-parent 检测 | 同类限制性处理 |
| template producer fusion API | 仍使用旧模板接口，不能套用整套 2.16 补丁 | 适配新字段和输入登记契约 |

后续形成：

- pta215_k3_compile_compat.zip：重点修改 lowering.py 与 npu_combined_scheduling.py；
- pta216_template_patch.zip：修改 select_algorithm.py、kernel/flex_attention_dispatch.py、scheduler.py。

2.16 的三文件适配涉及 prologue_loads_all_inputs → prologue_loads_all_named_inputs、load-input/store-output 两套能力，以及 def_kernel 输入登记和 producer fusion 判定。

“只兼容 strict=False”不是实现 strict=True；“has_sub_parent_epilogue=False”不是完整移植该优化。两个版本 API 不同，不应整目录互相覆盖。

### 12.3 未安装 FLA 时 auto 会选 native

后续一度发现：

~~~text
backend=native
reason=no matching fused validation record; using ordinary PyTorch chunks
~~~

同时 FLA 发行包未安装，find_spec('fla') / find_spec('fla_npu') 为 None。

项目目录存在 local_npu_kda 不表示训练真的导入它。安装依赖、完成匹配自测，并检查模型运行中的 backend=fused，才形成使用融合路径的证据。

### 12.4 fused 验证记录必须对应训练实际源码

2.15 出现 eligible=True、validated=False。设备、BF16、head_dim 等条件满足，但当前 runtime 的指纹与验证 JSON 不一致。

已存档的定位是：

- 为了诊断，训练使用的 hybrid runtime 被修改了异常信息；
- 指纹包含整个 runtime 文件的 SHA256，非计算逻辑改动也会改变哈希；
- 自测脚本却从内嵌 RUNTIME_SOURCE 创建临时模块；
- 因此重复自测旧内嵌源码，仍不能验证当前训练文件。

最终通过让自测进程使用当前 runtime 的真实源码，重新执行 fused 前反向并生成记录解决。没有把 _verified 固定为 True，也没有手工伪造通过字段。

验证记录通过 runtime_sha256、ctypes_sha256 等字段识别当前代码，并要求 forward_and_backward_passed=true。指纹还依赖 torch、torch_npu、FLA-NPU、设备、heads、dtype 及 CANN/OPP 等环境信息。切换解释器、目录或源码之后应重新核对验证记录。

### 12.5 后续最终证据

2.16 存档记录包含：

~~~text
[a5-kda-hybrid rank=7] backend=fused, capacity=2048, active=2048, heads=4
step 1: loss=8.04891, grad_norm=1.8359
step 10: loss=6.58060, grad_norm=5.2500
Training completed
Process group destroyed
~~~

2.15 则在修复编译兼容与实际 runtime 指纹后，由用户确认完整跑通。

这两条证据支持特定环境、配置下的集成成功；不能填补没有提供的各 rank 日志、最终交错 schedule、长训或同配置性能对照。

## 13. per-direction、per-edge 和 splitting：本次证据澄清

### 13.1 名称与能力

前面讨论涉及旧名称 pipeline_per_direction_p2p；PR #196666 最终核对的名称为 pipeline_per_edge_p2p。不同 nightly 必须以实际配置模块和源码为准。

per-edge 为每条物理有向边建立独立 child group，同一物理有向边上的逻辑 stage 边共享相应 group。它不是仅建立一个 forward group 和一个 backward group。

2026-10-22 检视的 PTA 快照未接好上游 Backend 的 split 契约，包括 supportsSplitting、split 等。HCCL 存在底层子通信域 API，与 PTA 已实现 dist.split_group 是两件事。

### 13.2 没有检索到用户亲贴的 splitting 能力错误

用户实际贴过：

~~~text
RuntimeError: Pipeline parallelism requires a PyTorch version that provides torch.distributed.distributed_c10d._config.pipeline_per_edge_p2p.
~~~

它说明缺配置 API。用户还贴过 HcclBatchSendRecv/EI0006，但那是通信超时。

前面分析时举过下面的预期错误：

~~~text
RuntimeError: Pipeline P2P edge groups require backend 'hccl' to support split_group
~~~

截至本次对历史记录的检索，未找到能够确认是用户亲自贴出的这条原始运行日志，也未找到明确包含旧名称 pipeline_per_direction_p2p 的原始异常。不能将分析示例写成已发生的实测故障。

### 13.3 PTA 不适配时的规避

使用传统 ProcessGroupHCCL 共享 PP 组，且在创建 stage 前关闭相关配置：

~~~bash
export TORCH_DISTRIBUTED_PIPELINE_PER_EDGE_P2P=0
export TORCH_DISTRIBUTED_USE_TORCHCOMMS=0
~~~

对于有相应配置项的 torch，也可以在程序入口、初始化分布式和创建 stage 之前设置：

~~~python
import torch.distributed.config as dist_config
dist_config.pipeline_per_edge_p2p = False
dist_config.use_torchcomms = False
~~~

旧版本缺少配置项时，不应凭空添加属性作为“适配完成”的证据。supports_splitting 是能力声明，不是要强制改成 True 的开关。

verify_pr196666_a5.py 的 pipeline 验证应显式选择 shared：

~~~bash
python3 -m torch.distributed.run --standalone --nproc_per_node=4 verify_pr196666_a5.py --suite pipeline --factory shared --schedule interleaved --topology loop
~~~

该脚本的 pr factory 会主动开启 per-edge，因此仅导出环境变量 0，不足以覆盖 pipeline 测试内的显式设置。shared 通过只代表普通 PP 基线通过，不代表 per-edge 验收通过。

### 13.4 正式 PTA 适配属于另一项工作

用户后来明确希望在 PTA 源码实现，构建完整 torch_npu 包，再安装验证。本轮已有源码评审和验收脚本；没有完成 C++ split 实现、A5 编包验收的记录。

正式工作需要处理 Options clone、独立 child 身份、parent-local/global rank 映射、Store 隔离、实际设备、初始化、raw/batch P2P 资源和生命周期，并在匹配 torch 基线上构建。构建入口为 ci/build.sh。

不能把这项正式后端适配与 K3 的 metadata runtime hook 混为同一个 patch。

## 14. 补丁职责与文件修改清单

本表根据当前读取的存档脚本核对，不根据文件名推测行为。

| 补丁/组件 | 落盘修改 | 进程内行为 | 范围与边界 |
| --- | --- | --- | --- |
| a5_kda_reference_patch.py | kda.py；新增 kda_npu_reference.py | 训练调用 reference 路径 | CP=1、小模型数学参考 |
| a5_kda_hybrid_patch.py | kda.py；新增 kda_npu_hybrid.py | native/reference/fused/auto 分发 | 保护已有五个 PP/FSDP/compiler 文件 |
| hybrid configure(config) | 不修改源文件 | 修改配置对象的 AC/remat 与局部 compile region | 保留 PP/FSDP 设定，须在配置函数返回前调用 |
| a5_pp_metadata_compat.py | 无 | 包装 PipelineStage 三个 metadata 方法 | NPU metadata object P2P 实验 |
| a5_k3_api_compile_patch.py | K3 stage.py；torch_npu select_algorithm.py | 通过落盘改动适配缓存和计时读取 | 读取 torch FSDP/stage/schedules 做契约检查，不写这三个文件 |
| a5_interleaved1f1b_compat.py | 无 | 包装 Interleaved 构造并重新 lowering | 旧接口的有限范围兼容 |
| a5_pp_optimizer_patch.py | torchtitan/components/optim/optimizer.py | 正常训练中按新分组规则构建 | 只放宽每 part 空匹配，不放弃整体覆盖校验 |
| pta215_k3_compile_compat.zip | torch_npu lowering.py、npu_combined_scheduling.py | 生效于对应 Python 环境 | 按实际 API 预检，不能直接套其他 nightly |
| pta216_template_patch.zip | torch_npu select_algorithm.py、flex_attention_dispatch.py、scheduler.py | 生效于对应 Python 环境 | 不含早期 reduction/combined scheduler 修复 |
| verify_pr196666_a5.py | 不修改安装包 | probe、edges、pipeline 验证 | 不是后端实现或兼容补丁 |

对两个反复确认的文件，结论如下：

- hybrid 不修改 torch/distributed/pipelining/schedules.py；
- hybrid 不修改 torch/distributed/fsdp/_fully_shard/_fully_shard.py；
- 已核对的 API/compile installer 读取它们进行静态验证，也不写入它们；
- 不能据此倒推服务器这两个文件历史上从未被其他工具或人工修改，实际现场仍以最终 diff/哈希为准。

## 15. 推荐保留的复现顺序

### 15.1 固定环境与代码身份

每次记录实际 Python、torch/torch_npu/Triton-Ascend/CANN、依赖版本、导入路径、TorchTitan 提交、补丁版本和生效文件。

使用目标解释器启动分布式：

~~~bash
"$K3_PYTHON" -m torch.distributed.run --standalone --nproc_per_node=8 <原训练入口及原训练参数>
~~~

这里只示意解释器选择，原工程要求的 rendezvous、环境变量和配置参数应继续保留。不要因为 conda 环境名相近就混用启动器。

### 15.2 分层通过，而不是一次运行覆盖全部

| 顺序 | 验证项 | 通过意味着什么 |
| --- | --- | --- |
| 1 | 依赖、import、API inventory | 安装和接口可见 |
| 2 | BlockMask 编译 | metadata 构建路径可执行 |
| 3 | 单卡 FlexAttention 输出与 dq/dk/dv | 对应 attention 前反向通过 |
| 4 | short-conv 独立测试 | 卷积与 history/packed 边界通过 |
| 5 | KDA native/reference 对比 | 覆盖 case 下输出和 7 类梯度一致 |
| 6 | 当前实际 runtime 的 fused 自测 | 对应环境与源码准入有效 |
| 7 | 单 stage 模型前反向 | 算子已正确接入模型 |
| 8 | 2 卡 1F1B，再扩展多卡 | 实际 PP/FSDP/metadata 路径可推进 |
| 9 | 真正多虚拟 stage Interleaved | 调度与多 part 状态验证 |
| 10 | 固定配置的精度与稳态性能对照 | 得到可比较的收益和精度结论 |

### 15.3 本轮脚本的用途示例

应在各脚本支持的实际版本中使用，不应把所有旧补丁无条件安装到新环境：

~~~bash
"$K3_PYTHON" a5_k3_api_compile_patch.py --check
"$K3_PYTHON" a5_kda_hybrid_patch.py --check
"$K3_PYTHON" a5_kda_hybrid_patch.py --self-test-conv --device npu:0
"$K3_PYTHON" a5_kda_hybrid_patch.py --self-test --backend native --device npu:0
"$K3_PYTHON" a5_kda_hybrid_patch.py --probe
"$K3_PYTHON" a5_kda_hybrid_patch.py --self-test --backend fused --device npu:0
~~~

自测记录必须对应训练实际加载的 runtime；若脚本仍测试旧内嵌 RUNTIME_SOURCE，应先按已定位方法对齐测试目标，再真实执行自测。不能通过手改 JSON 或固定返回 True 来绕过准入。

### 15.4 性能对照应固定的条件

- 同一模型、权重、seed、输入和 packed 文档边界；
- 同一实际 device mesh、schedule、stage 分配；
- 同一 microbatch 数、有效 tokens、capacity、序列长度；
- 同一 AC/remat、精度和 compile 配置；
- 明确 native/fused 选择及实际执行；
- 分开记录首步和稳态多步；
- 保留各 stage 计算与通信时间、host/device profiler 证据；
- 正确配置 A5 peak FLOPS 后再讨论 MFU。

## 16. 根因归类

| 类别 | 本次代表问题 | 处理原则 |
| --- | --- | --- |
| 包和环境身份 | Triton namespace、torchvision、解释器混用 | 核对实际文件、版本、依赖和导入路径 |
| 上游/后端接口变化 | reduction、scheduler、template、FSDP、stage cache | 按真实 API 契约适配，不能用占位对象伪造能力 |
| 模型 kernel 设备绑定 | CUDA/CuTE short-conv 与 KDA | 提供可微 NPU 实现，再接入经过验证的融合后端 |
| 分布式时序与可观测性 | metadata inference、socket timeout | 跨 rank 找最先未推进的位置，区分计算与通信 |
| 数学 oracle 与准入身份 | short-conv oracle、runtime 指纹不一致 | 独立参考、同输入测试、对应当前源码验证 |
| 性能结构 | reference recurrence、小算子、PP 小模型 | 分块、融合、profiling，避免只增大 microbatch |
| 验收口径 | 脚本名与真实 schedule、MFU 峰值回退 | 用实际日志和数值对照界定结论 |

## 17. 尚未完成或不能据现有记录认定完成的事项

1. 真正多虚拟 stage Interleaved1F1B 在 A5 上的完整最终验收。
2. 全模型所有参数梯度、optimizer 更新与同基线的严格对照。
3. 更长序列、更大模型和更长训练的稳定性、收敛与性能。
4. native/fused 在完全相同配置下的成对 benchmark。
5. A5 的 FLOP 统计与硬件峰值校准后 MFU。
6. CP>1、DistMuon 的非目标 TP 布局、重新开启 remat 的组合验证。
7. strict=True、sub-parent epilogue 等尚未完整适配的编译特性。
8. PTA 原生 split_group / per-edge C++ 实现、wheel 构建与 A5 验收。
9. 最初 SIGSEGV 的故障 native 线程和可复现根因；后续跑通不等于已对原崩溃逐因归档。

## 18. 资料索引

### 18.1 本次核对的脚本与存档

- a5_kda_reference_patch.py：NPU eager reference。
- a5_kda_hybrid_patch.py：v2 安装器及内嵌 hybrid runtime、验证逻辑。
- a5_pp_metadata_compat.py：metadata object P2P hook。
- a5_k3_api_compile_patch.py：installer v3，legacy 1F1B/FSDP/cache 与计时日志兼容。
- a5_interleaved1f1b_compat.py：Interleaved 构造/动作计划兼容。
- a5_pp_optimizer_patch.py：单 model part 空 optimizer pattern 兼容。
- K3_PP_Debug_Summary_Torch_2.15_2.16.md：2026-10-23 存档版本，补充后续迁移与最终结果。
- PR196666_PTA_A5_adaptation.md：正式 PTA split 契约与验收设计。

### 18.2 对话关联的外部代码

- [Ascend torchtitan-ascend PR #12](https://gitcode.com/Ascend/torchtitan-ascend/pull/12/diffs)：KDA NPU 适配思路。
- [FLA-NPU 固定源码](https://github.com/flashserve/flash-linear-attention-npu/tree/7e39f9668eed285fc91cde0502f46cd48686a681)：后续记录所用融合接口来源。
- [PyTorch PR #196666](https://github.com/pytorch/pytorch/pull/196666)：按 stage 布局派生 directed P2P groups。
- [#196666 实际落地主线提交](https://github.com/pytorch/pytorch/commit/a5387012216f9aa654cf18d7119d754bce5c9cd3)：此前源码检视使用的固定基线。
- [2.16 模板接口检视提交](https://github.com/pytorch/pytorch/blob/e6c0cabb629231a0e9697d11f19da408f0ec8811/torch/_inductor/select_algorithm.py)：后续模板兼容适配依据。

以上链接用于定位本次讨论的代码背景；本文件的运行结论以用户日志和已存档反馈为依据。脚本的静态检查、CPU fixture 或接口模拟，不替代 A5 上的真实 NPU/HCCL 测试。
