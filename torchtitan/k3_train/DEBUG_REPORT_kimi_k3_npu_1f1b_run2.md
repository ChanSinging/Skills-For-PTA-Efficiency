
# Kimi K3 + 1F1B 流水线并行 NPU 调试说明(第二轮:triton-ascend 编译路径 + 100 步完整训练)

承接第一轮报告(DEBUG_REPORT_kimi_k3_npu_1f1b.md,run13,10 步基线)。
本轮目标:安装配对版 triton-ascend 恢复 inductor 编译路径,并完整跑通
`run_kimi_k3_npu_1f1b.sh` 的 100 步训练。

## 结论

100/100 个训练步全部完成,零报错、零 OOM,进程组干净销毁:

- 总耗时 37 分 10 秒,稳态 **~22.2 秒/步**(vs run13 的 ~6 分钟/步,**~16x 提速**);
  loss 12.52 -> 2.07,grad_norm 15.25 -> 1.03。
- 提速来自三处:用户重写的分块 KDA(`_kda_chunked`,消掉逐 token Python
  循环的 CPU dispatch 瓶颈)、微批数 8 -> 16(消 1F1B 气泡)、
  compiled create_block_mask(triton-ascend 安装后恢复)。
- flex_attention 的 document mask 在 torch_npu 上**无法编译**(本轮核心发现,
  详见下文"flex document mask 技术结论"),flex kernel 走 eager 回退;
  已实验证实根治路径可行(additional_lowerings 注入,fp32 误差 4.2e-07)。
- 本轮共修复 3 个阻断问题(尝试 2/3/4 的失败原因)+ 1 个瞬态硬件故障判定。

### 最终训练指标(rank7 = last stage,持有 loss)

| step | loss | grad_norm | | step | loss | grad_norm |
|------|----------|-----------|---|------|----------|-----------|
| 1 | 12.52020 | 15.2500 | | 50 | 2.27397 | 1.0078 |
| 2 | 10.49141 | 14.4375 | | 75 | 2.09917 | 0.8164 |
| 10 | 3.27836 | 5.5938 | | 100 | 2.07423 | 1.0312 |
| 25 | 2.63658 | 1.2734 | | | | |

与 run13 基线(seed=42)的一致性:step 1 loss 12.52020 vs 12.51644
(差 0.03%,分块 KDA 与顺序实现的 fp 累加顺序不同所致),grad_norm 完全
一致(15.2500);step 10 loss 3.28 vs 基线 step 10 3.38(本次 mbs=16,
每步 token 数为基线 2 倍,收敛更快符合预期)。

### 运行配置(与 run13 的差异加粗)

- 硬件/软件:8 x Ascend 910B2,torch 2.14.0.dev20260719+cpu,
  torch_npu 2.14.0.dev20260719,**triton 3.5.0 + triton-ascend 3.2.2**,
  CANN 9.1.0(用户环境 /home/cxy/cann-9.1.0/cann-9.1.0),conda torch214。
- 并行:PP=8(1F1B)+ FSDP2,DP_shard=1,TP=1,EP=1,
  **num_pp_microbatches=16**(run13 为 8)。
- 模型/数据:kimi_k3_debugmodel_text,c4_local 单分片,seed=42,bf16。
- 训练:tokens/mb=2048,seq_len=1024,**AC=full**,
  **KDA 走 _kda_chunked 分块实现**(run13 为逐 token eager),100 步。

---

## 环境变动:triton-ascend 安装(本轮前置工作)

- 安装:`pip install triton-ascend --extra-index-url=
  https://mirrors.huaweicloud.com/ascend/repos/pypi`(华为云 Ascend 源,
  版本 3.2.2;pypi.org/阿里云只有 3.2.0)。triton-ascend 3.2.2 是
  triton 3.5.0 的 fork,overlay 约 50 个核心文件 + ascend 后端。
  配对要求(torch_npu _inductor/triton_experimental/compat.py):
  torch_npu master + CANN 9.1.0 + triton-ascend >= 3.2.2。
  **切勿**重装 triton 3.8.0(无 ascend 驱动,导致第一轮的
  "0 active drivers" 问题 8/12)。
- 运行时依赖补装:pybind11、decorator==5.1.1、scipy==1.13.1(--no-deps,
  防止 numpy 降级)。全程用 constraints 文件钉住定制 torch/torch_npu。
- site-packages 本地 patch(重装 triton-ascend 会丢失,需重做;细节见
  记忆文件 triton-ascend-setup-torch214.md):
  1. `backends/ascend/utils.py` `_build_npu_ext`:`-std=c++17` ->
     `-std=c++20`(torch 2.14-dev 的 ATen.h 在 c++17 下 #error)。
  2. 同函数:条件 `-include acl_ri_compat.h`(shim 位于同目录)。本机有
     两套 CANN:root 环境的 /usr/local/Ascend/cann-9.1.0-beta.1 头文件缺
     aclmdlRICond* 类型(需 shim),用户环境的
     /home/cxy/cann-9.1.0/cann-9.1.0 已定义(注入 shim 反而冲突声明)。
     triton 只认 ASCEND_HOME_PATH 环境变量;npu_utils.so 缓存键不含 CANN
     版本,故按实际解析到的 acl_rt.h 内容决定是否注入。
  3. `backends/ascend/backend_register.py` 还原上游(移除早前的无条件
     shim 注入)。
- 验证:NPU 上 pointwise torch.compile、compiled create_block_mask vs
  eager、compiled flex(滑窗 mask)vs eager 全部 PASS(fp32 误差 ~3e-07)。
  **CANN 本体未做任何修改。**

---

## 问题清单(按修复顺序)

### A1(尝试 1). rank6 AICPU 内核故障(error 507018/0x2a)
- 现象:rank6 报 "All runtime block candidates for
  [triton_per_fused__to_copy_clone_slice_sum_tran_7] are not runnable"。
- 根因(plog /root/ascend/log/debug/plog/ 证据):AICPU 内核
  IndexPut(libpt_kernels.so, RunCpuKernel)在 device 6 异常,
  设备上下文被污染,后续所有 kernel launch 失败。该 kernel 其余 7 个
  rank 均正常执行;plog 历史上仅 2 次(含 2026-08-10 一次),判定为
  瞬态故障。
- 处理:直接重试(尝试 2 未再出现)。

### A2(尝试 2). conv1d groups 回归(问题 11 复发)
- 现象:rank0 `Given groups=1, weight of size [6144, 1, 4], expected
  input[1, 6144, 619] to have 1 channels, but got 6144 channels`。
- 根因:9/24 03:36 重写 kda.py(引入 _kda_chunked)时丢失了第一轮修复的
  depthwise `groups=C`(第一轮问题 11)。
- 修复:`torchtitan/models/kimi_k3/kda.py` `_causal_conv1d_eager` 恢复
  `F.conv1d(..., groups=weight_C1W.shape[0])`。

### A3(尝试 3). flex_attention + document mask 无法编译(本轮核心问题)
- 现象:rank1 `InductorError: SubgraphLoweringException: Buffers cannot
  be created while lowering a pointwise subgraph (while executing
  aten.index.Tensor)`,触发点 attention.py:528
  `offsets[document_id[q_idx]]`。
- 排查:单卡复现并测试 6 种 document mask 写法(高效双 gather、通用单
  gather、torch.gather、index_select、take 及其组合),**全部**同样失败;
  纯算术 mask(滑窗)可编译且数值正确。结论:document mask 本质上必须
  在 mask_mod 里按 token gather 元数据,而 torch_npu inductor 无法在
  flex 子图里 lower 任何此类算子。
- 修复:`torchtitan/models/common/attention.py`
  `FlexInnerAttention.compiled_flex_attn` 按设备分流:cuda/cpu 走编译
  路径(上游行为不变),其余设备(npu) eager 调 flex_attention(同一
  spmd.no_typecheck 包裹与类型断言,参数完全一致)。第一轮问题 12 的
  回退在本轮被短暂移除(当时只验证了算术 mask),本轮补测 document
  mask 后**恢复了 flex kernel 侧回退,但 create_block_mask 侧保持编译**
  (mask 构建已验证可用,无需回退)。根因链与根治路径见下节。

### A4(尝试 4). AC=none 导致 OOM
- 现象:rank0 首次 forward 中 `torch.OutOfMemoryError: NPU out of
  memory ... 56.39 GiB already allocated`(60.96 GiB 卡),堆栈落在
  `_kda_chunked` 递推循环(kda.py:159)。
- 根因:脚本按第一轮报告的建议把 AC 改为 none、mbs 提到 16,但该建议
  假设 KDA 内存友好。实际 _kda_chunked 为纯 autograd 实现,BPTT 展开的
  递推必须保存每个 token 步的 state:约 2048 步 x [48,128,128] fp32
  ~ 6 GiB/层/微批(分块只改变循环形状,不减少保存总量;fla 库的实现靠
  自定义 autograd 反向重算才降到 chunk 边界量级)。rank0 有 3 个 KDA 层,
  1F1B warmup 期间 8 个微批同时在飞,必然 OOM。run13 不爆是因为当时
  AC=full(KDA 前向不保存,反向时重算)。
- 修复:run_kimi_k3_npu_1f1b.sh `AC_MODE="none"` -> `"full"`(一行)。
  chunked KDA 即使重算一遍也远快于旧的逐 token 循环,总体仍 ~16x 提速。

### 前置验证:_kda_chunked 数值对拍(上线前)
_kda_chunked 从未在训练中执行过(A1-A4 分别死在更早阶段),启动成功
尝试前在 NPU 上对照 tests/unit_tests/gpu/test_kimi_k3.py 的顺序参考实现
做了对拍(T=256,H=4,K=V=128,bf16):
- 单段无 padding / 多段(cu_seqlens 分段重置)/ 带尾 padding 三种情况
  全部 PASS(max diff 0.015-0.019,bf16 输出量化 + 累加顺序差异的正常
  水平;mean diff ~0.001);backward 梯度有限。
- 脚本:/tmp/test_kda_chunked_npu.py。

---

## flex document mask 技术结论(重点)

现状:NPU 上为 **mask 构建编译 + flex kernel eager** 的组合。

完整根因链(实验证实):

1. torch 本体 inductor **有** buffer-free 的 pointwise `aten.index`
   lowering(torch/_inductor/lowering.py `index_impl`,直接构造
   Pointwise;仅布尔索引回退 ATen)。CUDA 上 flex 子图正是走它。
2. torch_npu 的 make_fallback(867 算子 fallback 表)把 `aten.index.Tensor`
   覆盖为 ATen extern-kernel 回退。extern kernel 需要物化 buffer,而
   flex 的 PointwiseSubgraphLowering(subgraph_lowering.py)禁止建 buffer
   -> "Buffers cannot be created while lowering a pointwise subgraph"。
3. 这解释了为何 compiled create_block_mask 反而能工作:普通图里 extern
   kernel 合法,mask_mod 里的 gather 由 ATen 内核执行。

已验证的根治路径(单卡实验,/tmp/test_flex_gather_patch.py,零
site-packages 修改):

- monkey-patch `PointwiseSubgraphLowering.__init__`,往
  `additional_lowerings`(优先级高于主 lowering 表)注入 torch 的
  `index_impl`(`aten.index.Tensor` 与 `_unsafe_index.Tensor`)。
- 结果:document mask 的 flex **前向 + 反向 kernel 全部编译并运行**
  (triton_flex_attention_bwd_dq/dkdv_mask_out 等,autotune 正常,
  bwd 候选 ~11.4ms),fp32 下与 eager 的 max_abs_diff = **4.17e-07**
  (PASS;bf16 下 1.56e-02 属两种实现的累加顺序噪声)。

后续选项:

| 方案 | 效果 | 代价 |
|------|------|------|
| 保持现状(eager flex) | 已验证,100 步跑通 | 6 个 flex 层较慢 |
| 本机 patch torch/_inductor/kernel/flex/common.py 的 build_subgraph_module_buffer(~4 行,把 index/gather 加进 additional_lowerings)+ 移除 attention.py 设备门控 | flex 全编译 | 需重跑训练验证;site-packages 维护成本(重装丢失) |
| 上游 PR:pytorch(flex common.py)或 torch_npu(把这两个算子移回 pointwise) | 根治 | 周期长 |

---

## 性能特征

- 稳态 ~22.2 秒/步(step 20 -> 100 区间 1779s/80 步;step 1 含首次
  autotune 约 59s)。总墙钟 37m10s/100 步。打印 tps ~146-198,
  tflops ~0.5-0.68,mfu ~0.2%(debugmodel 小模型 + PP=8 属功能验证配置,
  非性能配置)。
- 内存:10.16 GiB(16.67%),与 run13 持平。
- 当前瓶颈排序(推测,未再 profile):eager flex(6 个 full-attn 层,
  物化完整 score 矩阵)、AC=full 的重算前向、KDA chunked 的 64 步
  python 循环。flex 全编译 + AC=none(KDA 自定义 autograd 重算)是
  下一步优化的两个抓手。

---

## 改动文件清单

| 文件 | 改动 |
|------|------|
| torchtitan/models/kimi_k3/kda.py | `_causal_conv1d_eager` 恢复 groups=C(修复 03:36 重写引入的回归;A2) |
| torchtitan/models/common/attention.py | `compiled_flex_attn` 按设备分流:cuda/cpu 编译,其余 eager flex,注释记录 torch_npu 限制(A3);create_block_mask 保持编译 |
| run_kimi_k3_npu_1f1b.sh | `AC_MODE="full"`(A4);其余与第一轮一致 |
| site-packages: triton-ascend utils.py | -std=c++20 + 条件注入 acl_ri_compat.h(见"环境变动"节) |
| site-packages: triton-ascend backend_register.py | 还原上游 |

验证脚本(均在 /tmp):test_flex_docmask.py(6 种 document mask 复现)、
test_kda_chunked_npu.py(_kda_chunked 对拍)、test_flex_gather_patch.py
(additional_lowerings 实验)、smoke_compile_npu.py(冷缓存驱动冒烟)。

运行日志:/tmp/k3_rerun_1f1b_attempt5.log(成功运行);attempt1-4 为
各失败尝试(A1-A4);attempt4.log 含 OOM 完整堆栈。

---

## 遗留问题与后续建议

1. **设备健康**:训练结束后 npu-smi 显示设备 0/1/3/4 Health=Alarm,且有
   已死进程的 ~1.5 GB/卡 残留显存记录(0 号卡曾 open 失败 507033)。
   不影响本次训练(正常跑完 100 步),但若告警跨重启持续,建议联系硬件
   支持或计划性复位。单卡实验请用健康卡(如 ASCEND_RT_VISIBLE_DEVICES=2)。
2. **AC=none 提速(~20%)**:_kda_chunked 改为自定义 autograd Function,
   反向时只保存 chunk 边界、chunk 内重算(fla gated_delta_rule 的做法),
   才能在 AC=none 下不 OOM。
3. **flex 全编译**:见上节选项表;根治在上游(flex common.py 或
   torch_npu fallback 表)。
4. **bit-wise 对比**(CLAUDE.md 要求):本次为单次 100 步功能验证;若需
   严格数值对比,应同配置跑两次并用 scripts/loss_compare.py 比对
   loss/grad_norm。
5. **ufmt**:kda.py 中用户新增代码(_kda_chunked 区域)有少量既有格式
   偏差,提交前需 `pre-commit run --all-files` 过一遍。
