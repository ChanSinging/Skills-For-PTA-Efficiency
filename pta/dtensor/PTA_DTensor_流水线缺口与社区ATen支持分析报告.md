# PTA DTensor 流水线缺口与社区 ATen 支持度分析报告

> **流水线基线**：`Ascend/pytorch` GitHub Actions Run [`48106758087`](https://github.com/Ascend/pytorch/actions/runs/48106758087)（`Nightly Build and Test A5 (upstream torch main, full) #22`，2026-12-08）  
> **构建版本**：上游 `pytorch/pytorch` `497619578f` + `Ascend/pytorch` `714218e345` + CANN A5（`cann9.3.0.p253`，`distributed` 4 分片串行于 2 卡 `linux-amd64-a5-2`）  
> **源码对照基线**：PyTorch `v2.15.0`（`D:\Dataall\dev\open-source\origin\pytorch`）+ PTA `master` + 已提 P0 PR（`test/dtensor-p0-api-tests`）  
> **随附 Excel 跟踪清单（UTF-8 BOM，可直接筛选分派）**：
> 1. [`run_48106758087_DTensor_51文件缺口明细.csv`](./run_48106758087_DTensor_51文件缺口明细.csv)（全部 51 个 DTensor 测试文件实测缺口表）
> 2. [`PyTorch_ATen_OpInfo_DTensor支持与补齐清单.csv`](./PyTorch_ATen_OpInfo_DTensor支持与补齐清单.csv)（全部 679 个 Python/`OpInfo` 算子 NPU vs 社区 DTensor 支持与补齐表）
> 3. [`PyTorch_2.15_DTensor_ATen算子注册全集_921重载_556基础算子.csv`](./PyTorch_2.15_DTensor_ATen算子注册全集_921重载_556基础算子.csv)（PyTorch 2.15 底层 ATen DTensor 注册全集：921 重载 / 556 基础算子，含与组内 `dtensor_api.md` 的 1:1 差异标注）

---

## 1. 策略切换背景与流水线 `run 48106758087` 全景复盘

此前方案基于组内 410 条“分布式 + core”API 清单推进了 Phase 1（P0 API 闭环）。本次切换策略，改为 **以 A5 上游全量夜测流水线 `run 48106758087` 实测结果为锚点**：
1. 先摸清 **流水线里 DTensor 实际测到了什么、漏掉了什么、为什么失败/跳过**；
2. 再摸清 **社区 PyTorch DTensor 对全量 ATen 算子的真实支持程度**；
3. 优先补齐 **流水线测不到 + 社区不支持/未看护的 DTensor 用例**，避免与流水线已稳定看护的用例重复投入。

### 1.1 关键结论（反直觉数据拆解）

流水线 `distributed`（4 分片，共 272 个文件 / 10,275 条计划用例）中，DTensor 相关测试共 **51 个文件、5,966 条计划用例**。表面上看报告显示 `4,465` 条 `passed`，但逐条拆解 `distributed_cases_results_by_file.jsonl` 后发现：**真正在多卡 NPU 上实测通过的 DTensor 用例只有 601 条（仅占 10.1%）！**

| 执行模式 / 设备桶 | 计划数 | 报告通过（真通过 + `xfail` 伪通过） | 失败 | 运行期跳过 | 真实覆盖评估 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `test_dtensor_ops.py`（**100% CPU**） | **3,231** | **2,984**（2,336 真过 + **648 `xfail`**） | 1 | 246 | **NPU 实测为 0**（上游硬编码 `DEVICE_TYPE = "cpu"`） |
| 其他 CPU-only 测试类 | **139** | 14 | 4 | 121 | 仅 CPU，未测 NPU |
| `LocalTensor` 单进程仿真类 | **911** | **862**（860 真过 + 2 `xfail`） | 46 | 3 | 单 NPU 仿真，不经过真实多卡 HCCL 通信 |
| **真多卡 NPU / 分布式类** | **1,685** | **605**（**601 真过** + 4 `xfail`，35.9%） | **144** | **936** | **核心失血区：超六成失败或级联跳过** |
| **合计（另前置黑名单 45 条）** | **5,966** | **4,465**（3,811 真过 + 654 `xfail`） | **195** | **1,306** | 真多卡 NPU 有效真通过仅 **10.1%**（601/5,966） |

### 1.2 流水线 4 大失血根因量化

1. **最大覆盖黑洞：`test_dtensor_ops.py` 3,231 条全跑 CPU，且 648 条 `xfail` 被计入 `passed`**：
   - 上游 `test/distributed/tensor/test_dtensor_ops.py:L401` 硬编码 `DEVICE_TYPE = "cpu"`，5 个扫库类（`TestMultiThreadedDTensorOpsCPU` 636、`TestLocalDTensorOpsCPU` 644、`TestUnbackedDTensorOpsCPU` 646、`TestSingleDimStrategiesCPU` 670、`TestCompiledDTensorOpsCPU` 635）全部只实例化 CPU；
   - 导致 **500+ 个社区已支持 DTensor 的 ATen 算子在 A5 流水线上 NPU 覆盖率为 0**；
   - 同时，pytest 对预期失败返回 `xfailed: expected failure`，流水线解析脚本将其计为 `status=passed`（共 **648 条**，其中 `TestUnbackedDTensorOpsCPU` 303 条、`TestCompiledDTensorOpsCPU` 126 条、`TestMultiThreadedDTensorOpsCPU` 110 条、`TestLocalDTensorOpsCPU` 109 条），容易造成“覆盖率很高”的假象。
2. **最大跳过源头：`DTensorContinuousTestBase` 级联跳过 1,052 条（占全部运行期跳过的 80.6%）**：
   - `distributed` 分片跑在 **2 卡 runner（`linux-amd64-a5-2`）** 上，上游 `DTensorContinuousTestBase` 复用常驻多进程池，首条用例触发 `RuntimeError: Exited with 0`（共 **48 处**）或失败后，同测试类其余全部用例被连环 `Previous test failed, skipping ...`；
   - 直接导致 `test_math_ops.py`（506 跳）、`test_tensor_ops.py`（169 跳）、`test_pointwise_ops.py`（99 跳）、`test_view_ops.py`（75 跳）、`test_redistribute.py`（43 跳）等核心算子真机用例成片失血。
3. **最高频环境/后端失败：`RuntimeError: No backend type associated with device type npu`（56 条）**：
   - 分布在 `test_dtensor_compile.py`(16)、`test_pointwise_ops.py`(11)、`test_dtensor_export.py`(9/10 全挂)、`test_random_ops.py`(8)、`test_comm_mode.py`(3) 等；调用 `torch.ops._c10d_functional.*` 时进程组未绑定 `npu` 后端。
4. **8 个 DTensor 文件 `Plan = 0`（完全未跑）+ 30 条真实 NPU 算子/精度/dtype 缺陷 + 45 条黑名单**：
   - 2 卡机收集期过滤导致 PP+DTensor、FSDP/HSDP DTensor state_dict、`test_tp_random_state`、`test_dynamic` 等 8 个文件 0 执行；
   - 另暴露出 **30 条真实 NPU 侧问题**（`AclNN_Parameter_Error`/op-plugin 17 条、`int64` 索引限制 4 条、精度不齐 9 条），见第 2.3 节明细。

---

## 2. 流水线全部 51 个 DTensor 文件缺口诊断

### 2.1 `Plan = 0` 完全缺失的 8 个 DTensor 文件

| # | 上游文件路径 | 上游用例数 | 流水线 0 执行根因 | PTA 现状与补齐建议 |
|---:|---|---:|---|---|
| 1 | `test/distributed/fsdp/test_fsdp_dtensor_state_dict.py` | 5 | `skip_if_lt_x_gpu(2/4)` + FSDP1 收集期过滤 | PTA 空白；补齐 2/4 卡 FSDP DTensor state_dict 用例（**P0-3**） |
| 2 | `test/distributed/fsdp/test_hsdp_dtensor_state_dict.py` | 5 | 全部方法标 `@skip_if_lt_x_gpu(4)`，2 卡机收集期过滤 | PTA 空白；补齐 4 卡 HSDP DTensor state_dict 用例（**P0-3**） |
| 3 | `test/distributed/pipelining/test_dtensor_pp_integration.py` | 16 | 源码 `@skip_but_pass_in_sandcastle_if(device_count() < 4)`，2 卡机收集期过滤 | 上一 P0 PR 已补 2 卡核心闭环；需增量补齐 4 卡 PP+TP 2D 集成用例（**P0-3**） |
| 4 | `test/distributed/pipelining/test_dtensor_pp_unit_tests.py` | 19 | 源码要求 `TEST_MULTIACCELERATOR`（4+ 卡），2 卡机收集期过滤 | PTA 空白；补齐 2/4 卡自适配 PP+DTensor 单元测试（**P0-3**） |
| 5 | `test/distributed/tensor/parallel/test_micro_pipeline_tp.py` | 17 | 要求 `HAS_GPU` + `PLATFORM_SUPPORTS_FP8` + SymmMem | 受限于 NPUSHMEM 与 FP8 底层算子，暂列 **P2** |
| 6 | `test/distributed/tensor/parallel/test_tp_random_state.py` | 1 | 标 `@skip_if_lt_x_gpu(4)`，2 卡机收集期过滤 | PTA 空白；补齐 2/4 卡 TP 随机状态一致性用例（**P0-3**） |
| 7 | `test/distributed/tensor/test_dtensor_dispatch_overhead.py` | 1 | 标 `@skip_if_lt_x_gpu(4)`，性能开销校验 | PTA 空白；按需补齐 2/4 卡分发开销看护（**P1**） |
| 8 | `test/distributed/tensor/test_dynamic.py` | 1 | 硬编码 `GPU_TYPE`，动态形状 + DTensor | PTA 空白；补齐 NPU 动态形状 + DTensor 用例（**P0-3**） |

### 2.2 全部 51 个 DTensor 文件实测结果与缺口分级总表

> 与 [`run_48106758087_DTensor_51文件缺口明细.csv`](./run_48106758087_DTensor_51文件缺口明细.csv) 完全一致（注：`NPU真过` = 真多卡 NPU 通过；`Local` = 单卡仿真通过；`CPU` = CPU-only 类通过）。

| # | 文件路径 | 计划 | 真过 | xfail | 失败 | 跳过(级联) | 黑名单 | NPU真过 / Local / CPU | 缺口分级 |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `_composable/fsdp/test_fully_shard_dtensor.py` | 8 | 7 | 0 | 1 | 0 | 0 | 6 / 0 / 1 | P1(部分失败/级联跳过) |
| 2 | `checkpoint/test_dtensor_checkpoint.py` | 1 | 1 | 0 | 0 | 0 | 0 | 1 / 0 / 0 | 低(流水线已基本覆盖) |
| 3 | `checkpoint/test_dtensor_resharding.py` | 5 | 2 | 0 | 2 | 1(1) | 0 | 2 / 0 / 0 | P1(部分失败/级联跳过) |
| 4 | `fsdp/test_fsdp_dtensor_state_dict.py` | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | P0-3(流水线Plan=0完全缺失) |
| 5 | `fsdp/test_hsdp_dtensor_state_dict.py` | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | P0-3(流水线Plan=0完全缺失) |
| 6 | `pipelining/test_dtensor_pp_integration.py` | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | P0-3(流水线Plan=0完全缺失) |
| 7 | `pipelining/test_dtensor_pp_unit_tests.py` | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | P0-3(流水线Plan=0完全缺失) |
| 8 | `tensor/debug/test_comm_mode.py` | 6 | 3 | 0 | 3 | 0 | 0 | 3 / 0 / 0 | P0-4(No backend导致NPU未跑通) |
| 9 | `tensor/debug/test_comm_mode_features.py` | 4 | 4 | 0 | 0 | 0 | 0 | 4 / 0 / 0 | 低(流水线已基本覆盖) |
| 10 | `tensor/debug/test_debug_mode.py` | 6 | 6 | 0 | 0 | 0 | 0 | 6 / 0 / 0 | 低(流水线已基本覆盖) |
| 11 | `tensor/debug/test_op_coverage.py` | 1 | 1 | 0 | 0 | 0 | 0 | 1 / 0 / 0 | 低(流水线已基本覆盖) |
| 12 | `tensor/experimental/test_local_map.py` | 5 | 1 | 0 | 1 | 3(3) | 0 | 1 / 0 / 0 | P1(部分失败/级联跳过) |
| 13 | `tensor/experimental/test_register_sharding.py` | 5 | 5 | 0 | 0 | 0 | 0 | 5 / 0 / 0 | 低(流水线已基本覆盖) |
| 14 | `tensor/experimental/test_tp_transform.py` | 4 | 1 | 0 | 1 | 2(2) | 0 | 1 / 0 / 0 | P1(部分失败/级联跳过) |
| 15 | `tensor/parallel/test_micro_pipeline_tp.py` | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | P2(依赖NPUSHMEM/FP8) |
| 16 | `tensor/parallel/test_parallelize_api.py` | 31 | 16 | 0 | 1 | 14(14) | 0 | 1 / 15 / 0 | P1(部分失败/级联跳过) |
| 17 | `tensor/parallel/test_tp_examples.py` | 28 | 14 | 0 | 1 | 13(13) | 4 | 1 / 13 / 0 | P1(部分失败/级联跳过) |
| 18 | `tensor/parallel/test_tp_random_state.py` | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | P0-3(流水线Plan=0完全缺失) |
| 19 | `tensor/parallel/test_tp_style.py` | 22 | 12 | 0 | 2 | 8(8) | 0 | 2 / 10 / 0 | P1(部分失败/级联跳过) |
| 20 | `tensor/test_api.py` | 19 | 10 | 0 | 1 | 8(8) | 0 | 1 / 9 / 0 | P1(部分失败/级联跳过) |
| 21 | `tensor/test_attention.py` | 19 | 12 | 0 | 3 | 4(4) | 1 | 9 / 3 / 0 | P1(部分失败/级联跳过) |
| 22 | `tensor/test_common_rules.py` | 10 | 1 | 0 | 1 | 8(8) | 0 | 1 / 0 / 0 | P1(部分失败/级联跳过) |
| 23 | `tensor/test_compile_on_one_rank.py` | 154 | 100 | 0 | 54 | 0 | 6 | 93 / 0 / 7 | P2(Inductor单卡编译特性) |
| 24 | `tensor/test_convolution_ops.py` | 44 | 21 | 0 | 5 | 18(18) | 1 | 4 / 17 / 0 | P0-4(No backend导致NPU未跑通) |
| 25 | `tensor/test_decompositions.py` | 12 | 11 | 0 | 1 | 0 | 0 | 11 / 0 / 0 | P1(部分失败/级联跳过) |
| 26 | `tensor/test_dtensor.py` | 117 | 82 | 4 | 2 | 29(29) | 0 | 34 / 48 / 0 | P1(部分失败/级联跳过) |
| 27 | `tensor/test_dtensor_compile.py` | 75 | 56 | 0 | 19 | 0 | 7 | 56 / 0 / 0 | P1(编译+No backend失败) |
| 28 | `tensor/test_dtensor_dispatch_overhead.py` | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | P0-3(流水线Plan=0完全缺失) |
| 29 | `tensor/test_dtensor_export.py` | 10 | 1 | 0 | 9 | 0 | 0 | 1 / 0 / 0 | P0-4(No backend导致NPU未跑通) |
| 30 | `tensor/test_dtensor_logging.py` | 2 | 1 | 0 | 1 | 0 | 0 | 1 / 0 / 0 | P0-4(No backend导致NPU未跑通) |
| 31 | `tensor/test_dtensor_ops.py` | 3231 | 2336 | 648 | 1 | 246 | 4 | 0 / 0 / 2336 | P0-1(最大缺口:全CPU未测NPU) |
| 32 | `tensor/test_dtensor_testbase.py` | 4 | 4 | 0 | 0 | 0 | 0 | 2 / 0 / 2 | 低(流水线已基本覆盖) |
| 33 | `tensor/test_dynamic.py` | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | P0-3(流水线Plan=0完全缺失) |
| 34 | `tensor/test_embedding_ops.py` | 12 | 7 | 0 | 1 | 4(4) | 0 | 1 / 6 / 0 | P1(部分失败/级联跳过) |
| 35 | `tensor/test_experimental_ops.py` | 5 | 3 | 0 | 1 | 1(1) | 0 | 1 / 2 / 0 | P1(部分失败/级联跳过) |
| 36 | `tensor/test_init.py` | 17 | 9 | 0 | 2 | 6(6) | 0 | 2 / 7 / 0 | P1(部分失败/级联跳过) |
| 37 | `tensor/test_math_ops.py` | 805 | 270 | 0 | 29 | 506(502) | 5 | 10 / 257 / 3 | P0-4(级联跳过重灾区) |
| 38 | `tensor/test_matrix_ops.py` | 42 | 21 | 0 | 2 | 19(19) | 0 | 1 / 20 / 0 | P1(部分失败/级联跳过) |
| 39 | `tensor/test_op_schema.py` | 10 | 10 | 0 | 0 | 0 | 0 | 10 / 0 / 0 | 低(流水线已基本覆盖) |
| 40 | `tensor/test_op_strategy.py` | 61 | 60 | 0 | 1 | 0 | 0 | 57 / 3 / 0 | P1(部分失败/级联跳过) |
| 41 | `tensor/test_optimizers.py` | 28 | 15 | 0 | 1 | 12(12) | 0 | 1 / 14 / 0 | P1(部分失败/级联跳过) |
| 42 | `tensor/test_placement_types.py` | 17 | 17 | 0 | 0 | 0 | 0 | 17 / 0 / 0 | 低(流水线已基本覆盖) |
| 43 | `tensor/test_pointwise_ops.py` | 307 | 187 | 0 | 21 | 99(98) | 1 | 47 / 140 / 0 | P0-4(级联跳过重灾区) |
| 44 | `tensor/test_random_ops.py` | 24 | 16 | 0 | 8 | 0 | 11 | 13 / 3 / 0 | P0-4(No backend导致NPU未跑通) |
| 45 | `tensor/test_redistribute.py` | 123 | 77 | 0 | 3 | 43(43) | 4 | 28 / 49 / 0 | P0-4(级联跳过重灾区) |
| 46 | `tensor/test_single_dim_strategy.py` | 50 | 50 | 0 | 0 | 0 | 0 | 50 / 0 / 0 | 低(流水线已基本覆盖) |
| 47 | `tensor/test_strategy_validation.py` | 78 | 78 | 0 | 0 | 0 | 0 | 78 / 0 / 0 | 低(流水线已基本覆盖) |
| 48 | `tensor/test_tensor_ops.py` | 355 | 177 | 0 | 9 | 169(169) | 0 | 7 / 170 / 0 | P0-4(级联跳过重灾区) |
| 49 | `tensor/test_utils.py` | 69 | 47 | 2 | 5 | 15(15) | 1 | 30 / 17 / 0 | P1(部分失败/级联跳过) |
| 50 | `tensor/test_view_ops.py` | 137 | 59 | 0 | 3 | 75(75) | 0 | 1 / 57 / 1 | P0-4(级联跳过重灾区) |
| 51 | `tensor/test_xla_integration.py` | 3 | 0 | 0 | 0 | 3 | 0 | 0 / 0 / 0 | 豁免(XLA专属) |
| — | **合计（51 文件）** | **5966** | **3811** | **654** | **195** | **1306(1052)** | **45** | **601 / 860 / 2350** | — |

### 2.3 流水线暴露的 30 条真实 NPU 算子/精度/dtype 缺陷明细

排除环境/后端配置类报错（`No backend` 56、`Exited with 0` 48、`compile-on-one-rank` 38、硬编码 CUDA 3）后，流水线实测暴露出 **30 条真实 NPU 算子/精度问题**，建议建单跟踪并在 PTA 侧以看护用例锁定：

| 缺陷类型 | 数量 | 受影响文件与典型算子 / 用例 | 典型报错摘要 |
|---|---:|---|---|
| **AclNN / op-plugin 算子报错** | **17** | `test_math_ops.py`（9：`bce`/`bce_with_logits`/`mse`/`smooth_l1`/`soft_margin` 的 `DT_DOUBLE`、`var` 的 `DT_COMPLEX64`、`_upsample_nearest_exact1d/3d`）；`test_pointwise_ops.py`（6：`complex` partial reduce/out）；`test_matrix_ops.py`（1：`_scaled_mm`）；`test_tensor_ops.py`（1：`complex64` `_to_copy`） | `AclNN_Parameter_Error(EZ1001): Tensor self not implemented for DT_DOUBLE / DT_COMPLEX64`；`ScaledMmKernelNpuOpApi` / `UpsampleNearestExact{1,3}d` 报错 |
| **精度不一致（not close）** | **9** | `test_compile_on_one_rank.py`（7：current stream 比较与 precompile）；`test_convolution_ops.py`（2：`convolution_backward` 反向重分布与跨 mesh） | `AssertionError: Tensor-likes are not close!` |
| **NPU 索引 dtype 限制** | **4** | `test_math_ops.py`（4：`max_unpool3d` 空分片/反向 partial） | `RuntimeError: elements in indices should be type int64` |

> 前置黑名单（`skipped_cases.json`）共跳过 DTensor 用例 **45 条**，分布在 11 个文件：`test_random_ops.py`(11)、`test_dtensor_compile.py`(7)、`test_compile_on_one_rank.py`(6)、`test_math_ops.py`(5)、`test_tp_examples.py`(4)、`test_dtensor_ops.py`(4)、`test_redistribute.py`(4)、`test_convolution_ops.py`(1)、`test_attention.py`(1)、`test_pointwise_ops.py`(1)、`test_utils.py`(1)。

---

## 3. 社区 PyTorch DTensor 支持程度 & ATen 算子支持全景

### 3.1 源码级：ATen `native_functions.yaml` vs DTensor `_ops/` 分片规则注册

直接统计 PyTorch `v2.15.0` 源码中 `aten/src/ATen/native/native_functions.yaml` 与 `torch/distributed/tensor/_ops/*.py`：

| 统计维度 | 唯一基础 ATen 算子数 | ATen 重载数 | 占比 / 说明 |
|---|---:|---:|---|
| PyTorch 全量 `native_functions.yaml` | **1,561** | **2,599** | 公开非 `_` 算子 **1,092 个（1,984 重载）**；内部 `_` 算子 469 个 |
| 社区 DTensor `_ops/*.py` 静态注册 | **364** | **477** | `_math_ops` **158**(190)、`_pointwise_ops` **108**(177)、`_tensor_ops` **58**(65)、`_view_ops` **15**(19)、`_matrix_ops` **15**(16)、`_random_ops` **9**(9)、`_conv_ops` **2**(2)、`_embedding_ops` **2**(2) |
| 社区 DTensor `Tag.pointwise` 运行期自动注册 | **260** | **546** | `_pointwise_ops.py:L604-L628` 自动扫描所有带 `tags: pointwise` 的 ATen 算子并注入单维分片策略 |
| **社区 DTensor 实际注册合集（去重）** | **556** | **921** | **占全量基础 ATen 的 35.6%（重载 35.4%）**；其余复合算子部分通过 Decomposition 间接支持 |

> **说明**：复合算子还会通过 **PyTorch Decomposition（算子分解）** 拆成底层已有规则的 ATen 算子间接支持，因此在 `OpInfo` 扫库层面实际可跑通超过 530 个高频公开算子。

### 3.2 实测级：`run 48106758087` 679 个 `OpInfo`（NPU `test_ops.py` vs 社区 `test_dtensor_ops.py`）

将 `run 48106758087` 中 NPU `test/test_ops.py` 实测通过的 1:1 干净 `OpInfo`（**612 个**，已剔除 `_refs_*` 与 `prims_*`）与 `test/distributed/tensor/test_dtensor_ops.py` 全量并集（共 **679 个 `OpInfo`**，详见 [`PyTorch_ATen_OpInfo_DTensor支持与补齐清单.csv`](./PyTorch_ATen_OpInfo_DTensor支持与补齐清单.csv)）做交叉对齐：

| 对齐桶 / 补齐优先级 | `OpInfo` 数量 | NPU 单算子状态 | 社区 DTensor 状态（`run 48106758087` 实测） | 本次补齐动作 |
|---|---:|---|---|---|
| **`P0-1(NPU扫库转实测)`** | **485** | NPU 已支持 | 社区 CPU `op_db` 已真通过，但**流水线 0 NPU** | 新建 NPU 版 `test_dtensor_op_db.py`，一次性在 NPU 上转真机/单卡实测 |
| **`P0-1(放开多dtype扫库)`** | **6** | NPU 已支持（非 `float32`） | 社区 `float32`-only 扫库漏测（`bitwise_*`/`bincount`/`lcm`/`gcd` 等） | 在 NPU `test_dtensor_op_db.py` 中放开 `int64`/`bool`/`complex`/`bf16` |
| **`P0-2(高价值补齐)`** | **29** | 几乎全部 NPU 已支持 | **社区无分片策略（`NotImplementedError`）**，但训练/业务常用 | 补齐标准 DTensor 期望用例（先 `xfail` 跟踪或验证 `register_sharding`） |
| **`P0-2(契约看护)`** | **25** | 几乎全部 NPU 已支持 | **社区按设计不支持分片（`NotImplementedError`）** | 补齐 `Replicate()` 或明确异常契约看护，防 NPU 静默算错/崩溃 |
| **`P0-4(专项多卡NPU补齐)`** | **25** | NPU 已支持 | `op_db` 框架 `xfail`/`skip`，上游靠独立专项文件测（但流水线级联跳过严重） | 随专项文件（`test_math_ops`/`test_tensor_ops`/`test_random_ops` 等）补 2/4 卡 NPU 用例 |
| **`P1(评估专项补齐)` + `P1(核对补齐)`** | **67** | NPU 已支持 | 工厂/随机/动态输出/稀疏等 `op_db` 通用框架受限项 | 第二阶段按业务高频度补充专项 DTensor 用例 |
| **`P2(跟随NPU算子支持)`** | **42** | `test_ops.py` NPU 暂未命中 | 社区 CPU 已支持 | 待 NPU 单算子就绪后随 `op_db` 自动覆盖 |
| **合计** | **679** | — | — | **全量 679 项零遗漏落表** |

另补充两项社区专项状态（均来自 `run 48106758087` 实测）：
- **新单维分片框架 (`TestSingleDimStrategiesCPU`)**：已通过 **445** 个，跳过 **225** 个（社区尚在把旧策略迁移到 SingleDimStrategy）；
- **编译态 (`TestCompiledDTensorOpsCPU`)**：真通过 **504** 个，`xfail` **126** 个（其中 `dtensor_compiled_fails` 约 45 项为 `view`/`reshape`/`slice`/`expand`/`interpolate`/`scatter` 等编译期暂不支持）；
- **反向传播明确跳过 (`skip_bw`)**：`bucketize`、`conj_physical`、`eq`、`isfinite`、`isnan`、`H`、`T`。

### 3.3 社区明确不支持分片策略的 54 个 ATen `OpInfo`（48 个唯一算子）逐条清单

对应上游 `test/distributed/tensor/test_dtensor_ops.py` 的 `dtensor_fails_no_strategy`（在社区直接抛 `NotImplementedError`，**其中 52/54 个在 NPU 单算子侧已经通过**），按业务价值拆为两表供确认：

#### A. 高价值/训练高频算子（共 29 个 `OpInfo` — 建议 `P0-2` 补期望功能用例 + 跟踪分片能力补齐）

| # | `OpInfo` 算子名 | 命名空间 | NPU 单算子实测 | 建议用例策略 |
|---:|---|---|---|---|
| 1 | `_chunk_cat` | `torch / Tensor 核心算子` | NPU已支持(2 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 2 | `addbmm` | `torch / Tensor 核心算子` | 未在test_ops.py NPU命中 | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 3 | `isin` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 4 | `linspace_tensor_overload` | `torch / Tensor 核心算子` | NPU已支持(2 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 5 | `logspace_tensor_overload` | `torch / Tensor 核心算子` | NPU已支持(2 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 6 | `masked_scatter` | `torch.masked.*` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 7 | `nn_functional_bilinear` | `torch.nn.functional.*` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 8 | `nn_functional_linear_cross_entropy_chunked` | `torch.nn.functional.*` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 9 | `nn_functional_linear_cross_entropy_chunked_none` | `torch.nn.functional.*` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 10 | `nn_functional_multi_margin_loss` | `torch.nn.functional.*` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 11 | `nn_functional_multilabel_margin_loss` | `torch.nn.functional.*` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 12 | `nn_functional_pad_reflect` | `torch.nn.functional.*` | NPU已支持(2 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 13 | `nn_functional_pad_replicate` | `torch.nn.functional.*` | NPU已支持(2 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 14 | `nn_functional_pad_replicate_negative` | `torch.nn.functional.*` | NPU已支持(2 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 15 | `nn_functional_unfold` | `torch.nn.functional.*` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 16 | `nonzero` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 17 | `put` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 18 | `scatter_reduce_amax` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 19 | `scatter_reduce_amin` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 20 | `scatter_reduce_mean` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 21 | `scatter_reduce_prod` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 22 | `scatter_reduce_sum` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 23 | `searchsorted` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 24 | `squeeze_copy` | `torch / Tensor 核心算子` | NPU已支持(2 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 25 | `take` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 26 | `unfold` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 27 | `unfold_copy` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 28 | `unique` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |
| 29 | `unique_consecutive` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 补齐 Shard/Replicate 正反向期望用例（当前社区 `NotImplementedError` 阶段先登记 `xfail` 或叠加 `register_sharding` 验证） |

#### B. 不可分片 / 特殊算子（共 25 个 `OpInfo` — 建议 `P0-2` 补 `Replicate()` / 异常契约看护用例）

| # | `OpInfo` 算子名 | 命名空间 | NPU 单算子实测 | 建议用例策略 |
|---:|---|---|---|---|
| 1 | `_unsafe_masked_index` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 2 | `_unsafe_masked_index_put_accumulate` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 3 | `allclose` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 4 | `as_strided` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 5 | `as_strided_copy` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 6 | `as_strided_partial_views` | `torch / Tensor 核心算子` | NPU已支持(2 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 7 | `as_strided_scatter` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 8 | `block_diag` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 9 | `cdist` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 10 | `exponential` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 11 | `fft_ihfft2` | `torch.fft.*` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 12 | `fft_ihfftn` | `torch.fft.*` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 13 | `geometric` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 14 | `histogram` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 15 | `histogramdd` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 16 | `linalg_matrix_power` | `torch.linalg.*` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 17 | `linalg_matrix_sqrth` | `torch.linalg.*` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 18 | `linalg_polar` | `torch.linalg.*` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 19 | `log_normal` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 20 | `nanquantile` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 21 | `nn_functional_pdist` | `torch.nn.functional.*` | 未在test_ops.py NPU命中 | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 22 | `nn_functional_rrelu` | `torch.nn.functional.*` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 23 | `renorm` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 24 | `stft` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |
| 25 | `to_sparse` | `torch / Tensor 核心算子` | NPU已支持(1 dtypes) | 验证 `Replicate()` 执行正确性及 `Shard` 输入在 NPU 上给出明确 `NotImplementedError`（防静默错算/段错误） |

---

## 4. 调整后的优先补齐计划（确认后再写代码）

基于以上实测证据，建议按 **P0-1 → P0-2 → P0-3 → P0-4** 四批落地（所有新增用例均复用已合入/在途的升级版 `common_dtensor.py`，兼容 PyTorch 2.13–2.16 与 2 卡/4 卡自适配）：

| 批次 | 交付文件（PTA 增量新增） | 目标与收益 | 预期新增覆盖 |
| :-: | :--- | :--- | :--- |
| **第一批 (P0-1)** | `test/distributed/tensor/test_dtensor_op_db.py` + 更新 `npu_dtensor_skips.json` | 填补流水线最大空白：基于 `NPULocalDTensorOpTestBase` 将 `test_dtensor_ops.py` 切到 **NPU 真设备**运行，并放开 `float32`/`bfloat16`/`int64`/`bool` | **491 个 NPU 已支持 ATen 算子**（485 `fp32` + 6 纯非 `fp32`）从 **0 NPU 提升至全量 NPU 实测**，沉淀 NPU 真实算子差异基线 |
| **第二批 (P0-2)** | `test/distributed/tensor/test_aten_unsupported_dtensor_ops.py` | 落实“社区不支持则补用例”：覆盖社区 `dtensor_fails_no_strategy` 全部 **54 个 `OpInfo`（48 算子）** + `skip_bw` 反向缺口 | **29 个高价值算子**建立期望功能/可扩展分片看护 + **25 个不可分片算子**建立 `Replicate`/异常契约看护 |
| **第三批 (P0-3)** | `test/distributed/fsdp/test_fsdp_dtensor_state_dict.py`、`test_hsdp_dtensor_state_dict.py`、`test/distributed/pipelining/test_dtensor_pp_unit_tests.py`、`test/distributed/tensor/parallel/test_tp_random_state.py`、`test/distributed/tensor/test_dynamic.py`（并增量增强已有的 `test_dtensor_pp_integration.py`） | 补齐流水线 `Plan = 0` 的 6 个可落地文件（`test_micro_pipeline_tp` 暂受限于 FP8/SymmMem 留 P2） | 彻底消除流水线 0 执行盲区，2 卡机和 4 卡机均能稳定跑通核心路径 |
| **第四批 (P0-4)** | 增量补齐 `test/distributed/tensor/test_tensor_ops.py`、`test_math_ops.py`、`test_pointwise_ops.py`、`test_view_ops.py`、`test_redistribute.py` 及 30 条 NPU AclNN/精度失败跟踪 | 挽回流水线因 `ContinuousTestBase` 级联跳过 **1,052 条**与 `No backend` 失败 **56 条**导致的多卡真机盲区 | 补齐高频 `Tensor`/数学/视图/重分布真多卡 HCCL 回归，并驱动 30 条 NPU 算子缺陷闭环 |

### 附：可同步提给流水线团队的 2 条高收益根治建议（不动用例即可挽回 1,000+ 条）

1. **修复 `distributed` 分片中 `_c10d_functional` 的 `No backend type associated with device type npu`（56 条失败）**，并排查 `DTensorContinuousTestBase` 首个测试 `RuntimeError: Exited with 0` 触发整类级联跳过 **1,052 条**的问题（改为每类/4 卡独立运行或修复子进程跳过退出码处理）；
2. **`nightly_test_categories_a5.yml` 中 `distributed` 分片从 2 卡 `linux-amd64-a5-2` 升级为 4 卡或拆分 4 卡子分片**，即可直接激活 8 个 `Plan = 0` 文件与 10 个 `@skip_if_lt_x_gpu(4)` 核心测试文件。

---

## 5. 待你确认的 4 个决策点（确认后立即开始编码）

1. **P0-1 (`test_dtensor_op_db.py`) 运行形态确认**：优先用 **`NPULocalDTensorOpTestBase`（单卡 NPU 仿真 4 Rank，速度快、1 卡可跑、可全量扫 ~500 算子）**，还是同时附带一份高频算子（~30 个核心算子）的 2/4 卡真多卡 HCCL 白名单？
2. **P0-2（社区不支持的 48 个 ATen 算子）断言口径确认**：对于 29 个高价值算子（如 `scatter_reduce`、`unfold`、`pad(reflect/replicate)`、`nonzero`、`unique`、`searchsorted`、`linear_cross_entropy`），社区当前抛 `NotImplementedError`——在 PTA 用例里你是希望：
   - **选项 A（推荐）**：写标准 DTensor 正反向功能用例并先用 `npu_dtensor_skips.json` 标 `xfail`（一旦社区或 PTA 通过 `register_sharding` 补齐分片规则自动转 `unexpected success` 提醒），同时验证 `Replicate()` 路径可用性；
   - **选项 B**：先全部按“报错契约（`assertRaises(NotImplementedError)`）+ `Replicate()` 可用性”看护，保证 CI 100% 绿灯？
3. **P0-3（流水线 `Plan = 0` 文件）是否先跳过 `test_micro_pipeline_tp.py`（依赖 FP8/SymmMem）和 `test_dtensor_dispatch_overhead.py`（性能微基准）**，先落地其余 5 个功能文件？
4. **代码推进顺序**：确认后先实现 **P0-1 + P0-2**（先提一个聚焦 ATen DTensor 的 PR），还是 **P0-1 + P0-2 + P0-3** 打包一起做？
