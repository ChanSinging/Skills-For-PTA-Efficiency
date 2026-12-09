# PTA PyTorch 2.15 DTensor API 用例增强与测试补齐方案

> **上游基线**：PyTorch `v2.15.0`（`D:\Dataall\dev\open-source\origin\pytorch`，commit `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`）  
> **PTA 基线**：`D:\Dataall\dev\open-source\pta\master`（`version.txt` 支持 2.13–2.16）  
> **随附 Excel 跟踪表**：[`PTA_2.15_410_API_DTensor支持与用例补齐矩阵.csv`](./PTA_2.15_410_API_DTensor支持与用例补齐矩阵.csv)（UTF-8 BOM，全量 410 条 API，可直接筛选与分派）

---

## 1. 本期目标与范围边界（核心约束）

本次 DTensor 增强严格聚焦于 **API 用例层面能力补齐**，明确以下三条执行红线：

1. **聚焦用例补齐，暂不做底层框架代码与 CI 门禁改造**：
   - 不修改 `ProcessGroupHCCL::abort()`、`torch_npu/distributed/fsdp/_add_fsdp_patch.py` 等框架源码；
   - 不改动 `ci/access_control/strategy/directory_mapping.py` 等 CI 门禁脚本（相关已发现的阻断风险登记在本文第 5 章，供编写与运行用例时规避或标注已知缺陷）。
2. **不动存量目录结构，完整保留 PTA 已有全部测试用例**：
   - **保留** `test/distributed/_tensor/`（16 个存量文件）与 `test/distributed/tensor/`（13 个存量文件）不做目录合并与删除；
   - 所有新增/同步的 PyTorch 2.15 DTensor 用例以**增量方式**落在 `test/distributed/tensor/`（以及 `fsdp2/`、`checkpoint/`、`pipelining/`），保证老用例 100% 向后兼容、零破坏。
3. **先升级公共测试基座，再分批补齐 API 用例**：
   - 先升级 `torch_npu/testing/_internal/common_dtensor.py`，使其平滑承接 PyTorch 2.15 上游多进程、多线程、`LocalTensorMode`、2D Mesh 与跳过清单机制；
   - 再对组内 **410 个 API 清单**敲定精准 DTensor 边界，按 **A 类必做（61 个）→ B 类集成链路（140 个）→ P1 算子补齐** 节奏推进。

### 1.1 410 个 API 边界定界统计

| 边界分层 | 子分组 | API 数量 | 占比 | 动作定性 |
|---|---|---:|---:|---|
| A 类（直接涉及，必须逐项补齐） | `A1-L1原生DTensor` | 25 | 6.1% | 原生 `DTensor`/`DeviceMesh`/`Placement`/`TP`/`CommDebugMode`，逐项补多卡 HCCL 用例 |
| A 类（直接涉及，必须逐项补齐） | `A2-L2深度集成(FSDP2)` | 20 | 4.9% | 2.15 FSDP2 核心 API，走原生 `torch.distributed.fsdp.fully_shard` 补多卡用例 |
| A 类（直接涉及，必须逐项补齐） | `A3-L2深度集成(DCP)` | 13 | 3.2% | DCP 规划器/分片读取/异步 Stager，补 DTensor 分片存读与 reshard 用例 |
| A 类（直接涉及，必须逐项补齐） | `A4-L2深度集成(Pipelining)` | 3 | 0.7% | 2.15 `ScheduleDualPipeV`/`register_forward_context`/`PipelineStageInfo`，补 PP+DTensor 用例 |
| B 类（交叉协同，按集成链路覆盖） | `B1-交叉协同(Export)` | 89 | 21.7% | 通过 1 套 `test_dtensor_export.py` 集成覆盖导出/签名/PT2Archive，不逐属性硬套 |
| B 类（交叉协同，按集成链路覆盖） | `B2-交叉协同(SymmMem)` | 27 | 6.6% | 仅 `nvshmem_put/get` 已落地，其余 15 个算子按 NPUSHMEM 边界登记与分级 |
| B 类（交叉协同，按集成链路覆盖） | `B3-交叉协同(CustomOp)` | 12 | 2.9% | 补 1 套 `custom_op` + `register_fake/autograd` + `register_sharding` 端到端用例 |
| B 类（交叉协同，按集成链路覆盖） | `B4-交叉协同(Serialization)` | 9 | 2.2% | 补 1 套 `weights_only=True` 与 `get_unsafe_globals_in_checkpoint` 验证 DTensor 安全加载 |
| B 类（交叉协同，按集成链路覆盖） | `B5-交叉协同(AcceleratorRNG)` | 3 | 0.7% | 在 DTensor 随机用例中验证 `torch.accelerator.random` 与 `OffsetBasedRNGTracker` 联动 |
| **C 类（明确排除出 DTensor 专项）** | `C-不涉及DTensor`（9 个常规子组） | **209** | **51.0%** | 无 DTensor 分片/通信语义，**移出 DTensor 专项，按常规单卡/NPU/c10d 路径验证**（注：排除出 DTensor ≠ 免测 NPU，如 `torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp` 仍走常规 NPU 单测） |
| **合计** | — | **410** | **100.0%** | **A 类 61（14.9%）+ B 类 140（34.1%）+ C 类 209（51.0%）** |

---

## 2. `torch_npu/testing/_internal/common_dtensor.py` 升级方案

当前 [common_dtensor.py](file:///D:/Dataall/dev/open-source/pta/master/torch_npu/testing/_internal/common_dtensor.py) 仅有 **16 行**，只包装了单类 `NPUDTensorTestBase(DTensorTestBase)`；而 PyTorch `v2.15.0` 上游 `torch/testing/_internal/distributed/_tensor/common_dtensor.py` 已演进出多进程、多线程、`LocalTensorMode` 单进程仿真、常驻进程 `ContinuousTestBase` 以及分片校验工具函数。

### 2.1 上游 2.15 vs PTA 现状能力对比

| 能力项 | 上游 `v2.15.0` `common_dtensor.py` | PTA 当前 `common_dtensor.py`（16 行） | 本次升级动作 |
|---|---|---|---|
| 多进程真机基类 | `DTensorTestBase`（已原生支持 `TEST_PRIVATEUSE1` 与 `"hccl"`） | 仅覆盖 `device_type="npu"` 与 `world_size=min(4, count)` | **100% 保留 `NPUDTensorTestBase`**，补充 2D Mesh 构造器 `build_2d_device_mesh()`、安全 `set_device`/HCCL 清理与 `backend="hccl"` 显式默认 |
| 单进程多卡仿真基类 | `LocalDTensorTestBase`、`LocalDTensorOpTestBase`、`create_local_tensor_test_class` | **缺失** | **新增 `NPULocalDTensorTestBase`、`NPULocalDTensorOpTestBase`、`create_npu_local_tensor_test_class`**（单卡 NPU 即可仿真 4/8 Rank DTensor，大幅提速！） |
| 多线程 OpInfo 基类 | `DTensorOpTestBase(MultiThreadedTestCase)` | **缺失** | **新增 `NPUDTensorOpTestBase`**，支撑 `test_dtensor_op_db.py` 对接上游 `op_db` |
| 常驻进程高速基类 | `DTensorContinuousTestBase`、`LocalDTensorContinuousTestBase` | **缺失** | **新增 `NPUDTensorContinuousTestBase`**，减少 4 卡多进程用例反复 spawn 开销 |
| 设备跳过装饰器 | `skip_unless_torch_gpu`、`skip_if_lt_x_gpu` | 需手工改写为 `@skipIfUnsupportMultiNPU` | **新增 `skip_unless_torch_npu`、`skip_if_lt_x_npu`**（与上游同名语义对齐，降低移植改动量） |
| 外部 Skip / XFail 管理 | 散落在各文件 `xfail(...)` | 混在 `.pytorch-disabled-tests.json` | **新增 `load_npu_dtensor_skips()` / `apply_npu_dtensor_skips()`**，读取独立 `test/distributed/tensor/npu_dtensor_skips.json`，实现“上游用例尽量零魔改 + NPU 差异集中收敛” |
| 通用重导出工具 | `DTensorConverter`、`MLPModule`、`Transformer`、`validate_sharding_rule_sample(_backward)`、`op_strategy_context` | 未重导出 | 统一从 `torch_npu.testing._internal.common_dtensor` 重导出，新用例只需一行 import |

### 2.2 升级参考骨架（保持向后兼容，不破坏已有 27 个旧用例）

```python
import json
from functools import wraps
from pathlib import Path
from typing import Callable, Optional, TypeVar

import torch
import torch.distributed as dist
from torch._utils import _get_device_module
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorContinuousTestBase,
    DTensorConverter,
    DTensorOpTestBase,
    DTensorTestBase,
    LocalDTensorOpTestBase,
    LocalDTensorTestBase,
    MLPModule,
    ModelArgs,
    Transformer,
    create_local_tensor_test_class,
    op_strategy_context,
    validate_sharding_rule_sample,
    validate_sharding_rule_sample_backward,
    with_comms,
)
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU

T = TypeVar("T", bound=Callable)
_DEFAULT_SKIPS_FILE = (
    Path(__file__).resolve().parents[3]
    / "test"
    / "distributed"
    / "tensor"
    / "npu_dtensor_skips.json"
)


def skip_unless_torch_npu(method: T) -> T:
    """Mirror upstream skip_unless_torch_gpu for NPU (>=2 NPUs)."""
    return skipIfUnsupportMultiNPU(2)(method)


def skip_if_lt_x_npu(x: int):
    """Mirror upstream skip_if_lt_x_gpu(x) for NPU."""
    return skipIfUnsupportMultiNPU(x)


class NPUDTensorTestBase(DTensorTestBase):
    """Backward-compatible multi-process NPU DTensor test base."""

    @property
    def device_type(self) -> str:
        return "npu"

    @property
    def backend(self) -> str:
        return "hccl"

    @property
    def world_size(self) -> int:
        device_count = _get_device_module(self.device_type).device_count()
        device_num = 4
        if device_count > 1:
            device_num = min(device_num, device_count)
        return device_num

    def build_2d_device_mesh(
        self, mesh_dim_names: tuple[str, str] = ("dp", "tp")
    ) -> DeviceMesh:
        if self.world_size < 4:
            self.skipTest(f"2D DeviceMesh requires >=4 NPUs, got {self.world_size}")
        return init_device_mesh(
            self.device_type, (2, self.world_size // 2), mesh_dim_names=mesh_dim_names
        )


class NPUDTensorOpTestBase(DTensorOpTestBase):
    """Multi-threaded NPU DTensor op test base for op_db sweeps."""

    @property
    def device_type(self) -> str:
        return "npu"

    @property
    def world_size(self) -> int:
        return 4


class NPULocalDTensorTestBase(LocalDTensorTestBase):
    """Single-process LocalTensorMode simulation on 1 NPU."""

    @property
    def device_type(self) -> str:
        return "npu"


class NPULocalDTensorOpTestBase(LocalDTensorOpTestBase):
    """Single-process LocalTensorMode op_db test base on 1 NPU."""

    @property
    def device_type(self) -> str:
        return "npu"


class NPUDTensorContinuousTestBase(DTensorContinuousTestBase):
    """Persistent multi-NPU process test base to cut spawn overhead."""

    @property
    def device_type(self) -> str:
        return "npu"


def load_npu_dtensor_skips(
    skips_path: Optional[Path] = None,
) -> dict[str, dict[str, str]]:
    path = skips_path or _DEFAULT_SKIPS_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

```

---

## 3. `test/distributed/tensor/` 用例补齐方案（保留存量，增量追平上游 44 文件）

### 3.1 现状诊断：上游 `v2.15.0`（44 文件 / 1,026 用例）vs PTA 存量

- **上游 `v2.15.0` `test/distributed/tensor/`**：共 **44 个**测试文件，**43,444 行**，**1,026 个** `test_*` 用例方法；
- **PTA `master` 现状**（不动目录、保留存量）：
  - `test/distributed/tensor/` 仅覆盖其中 **6 个**上游同名文件（且 `test_dtensor_ops.py` 仅有 31 行 / 1 个 `one_hot` 用例），外加 **7 个** PTA 独有 NPU 算子测试；
  - `test/distributed/_tensor/` 存有 **12 个**老版上游同名文件（其中 `test_api.py`、`test_embedding_ops.py`、`test_tensor_ops.py`、`test_dtensor_compile.py` 仍停留在 **2023-12** 的 PyTorch 2.2 水平，规模仅为上游的 1/8 ~ 1/12），外加 **2 个** PTA 独有测试；
  - **26 个**上游文件在 PTA 中完全缺失（仅 `test_register_sharding.py` 散落在 `test/distributed/` 顶层）。

### 3.2 增量同步原则（解决“保留存量 + 不再脱节”）

1. **不动存量文件**：`test/distributed/_tensor/` 全部 16 个文件原样保留继续跑；`test/distributed/tensor/` 已有的 7 个 NPU 专属文件（`test_attention_ops.py`、`test_context_parallel_attention.py`、`test_dtensor_native_kwargs_strategy.py`、`test_fake.py`、`test_gather_swiglu.py`、`test_moe_ops.py`、`test_sharded_optim.py`）原样保留。
2. **增量新增路径约定**：
   - 上游缺失的 26 个文件 → 直接按**上游原路径**新建到 `test/distributed/tensor/...`（如 `test/distributed/tensor/test_placement_types.py`、`test/distributed/tensor/debug/test_comm_mode.py`）；
   - 老目录 `_tensor/` 中已严重过时的 12 个文件 → **不删旧文件**，在 `test/distributed/tensor/` 下按上游 2.15 同步新版（如 `test/distributed/tensor/test_redistribute.py`、`test/distributed/tensor/test_dtensor.py`），内部全部使用 `from torch.distributed.tensor import ...` 与升级后的 `torch_npu.testing._internal.common_dtensor`；
   - `test/distributed/tensor/` 已有的 6 个文件（`parallel/*`、`test_math_ops.py`、`test_matrix_ops.py`、`test_dtensor_ops.py`）→ `parallel/*`/`test_math_ops`/`test_matrix_ops` 在原文件内增量补齐 2.15 缺失用例；`test_dtensor_ops.py` 保留现有 31 行不动，旁建 `test_dtensor_op_db.py` 承接上游 `op_db` 扫库框架。
3. **外置 NPU Skip 清单**：统一维护 `test/distributed/tensor/npu_dtensor_skips.json`，记录所有因 NPU 算子/已知代码阻断暂时跳过的用例及关联 issue，后续小版本升级只需 `git diff` 上游测试文件并逐步清零 skip 项。

### 3.3 上游全部 44 个测试文件逐一对照与分批补齐计划

| # | 上游文件 (`test/distributed/tensor/...`) | 上游规模 | PTA 现状（`tensor/` 或 `_tensor/`） | PTA 最近更新 | 优先级 | 本期补齐策略（保留存量） |
|---:|---|---|---|---|---|---|
| 1 | `debug/test_comm_mode.py` | 272L / 7t | **缺失** | — | **P0** | 在tensor/debug/新增，覆盖CommDebugMode核心方法 |
| 2 | `debug/test_comm_mode_features.py` | 377L / 4t | **缺失** | — | **P0** | 在tensor/debug/新增，覆盖generate_json_dump/parameter_info/sharding_info |
| 3 | `debug/test_debug_mode.py` | 1435L / 36t | **缺失** | — | **P1** | 在tensor/debug/新增，覆盖torch.utils._debug_mode |
| 4 | `debug/test_op_coverage.py` | 33L / 1t | **缺失** | — | **P2** | 按需引入(算子覆盖率统计) |
| 5 | `experimental/test_local_map.py` | 1072L / 17t | **缺失** | — | **P0** | 在tensor/experimental/新增，覆盖local_map正反向 |
| 6 | `experimental/test_register_sharding.py` | 188L / 4t | **缺失** | — | **P1** | PTA已在distributed/test_register_sharding.py有6t，按需补充2.15用例 |
| 7 | `experimental/test_tp_transform.py` | 170L / 3t | **缺失** | — | **P2** | 按需引入(3t FX TP变换) |
| 8 | `parallel/test_micro_pipeline_tp.py` | 843L / 17t | **缺失** | — | **P2** | 依赖B2 SymmMem算子就绪后补齐 |
| 9 | `parallel/test_parallelize_api.py` | 426L / 16t | `tensor/` (354L / 13t) | 2025-03-14 | **P0** | 在现有文件增量同步2.15变更 |
| 10 | `parallel/test_tp_examples.py` | 875L / 12t | `tensor/` (565L / 6t) | 2025-03-14 | **P0** | 在现有文件增量补充input_reshard与2.15 TP场景 |
| 11 | `parallel/test_tp_random_state.py` | 142L / 1t | **缺失** | — | **P2** | 按需引入(TP随机状态一致性) |
| 12 | `parallel/test_tp_style.py` | 479L / 11t | `tensor/` (440L / 9t) | 2025-03-14 | **P0** | 在现有文件增量补充PrepareModuleInputOutput等 |
| 13 | `test_api.py` | 450L / 10t | 仅 `_tensor/` (219L / 5t) | 2023-12-02 | **P0** | 保留_tensor存量；在tensor/新增v215对齐版或增量用例 |
| 14 | `test_attention.py` | 1314L / 21t | **缺失** | — | **P0** | 在tensor/新增，覆盖原生SDPA+CP(与PTA自定义FA_v3互补) |
| 15 | `test_common_rules.py` | 404L / 10t | 仅 `_tensor/` (425L / 10t) | 2024-12-03 | **P1** | 保留_tensor存量(已10t持平)，按需核对2.15差异 |
| 16 | `test_compile_on_one_rank.py` | 2269L / 74t | **缺失** | — | **P2** | 按需引入(74t单卡编译多卡图，依赖图编译成熟度) |
| 17 | `test_convolution_ops.py` | 501L / 12t | **缺失** | — | **P1** | 在tensor/新增，覆盖Conv1d/2d/3d DTensor |
| 18 | `test_decompositions.py` | 305L / 7t | **缺失** | — | **P2** | 按需引入(7t算子分解) |
| 19 | `test_dtensor.py` | 1937L / 61t | 仅 `_tensor/` (930L / 30t) | 2026-06-04 | **P0** | 保留_tensor存量；在tensor/补齐linspace/logspace/2.15新特性 |
| 20 | `test_dtensor_compile.py` | 3392L / 87t | 仅 `_tensor/` (324L / 7t) | 2023-12-19 | **P1** | 保留_tensor存量；在tensor/分阶段对接Inductor/TorchAir(87t) |
| 21 | `test_dtensor_dispatch_overhead.py` | 139L / 1t | **缺失** | — | **P2** | 按需引入(分发开销性能看护) |
| 22 | `test_dtensor_export.py` | 589L / 9t | **缺失** | — | **P0** | 在tensor/新增，一次性覆盖B1 89个torch.export联动 |
| 23 | `test_dtensor_logging.py` | 127L / 2t | **缺失** | — | **P2** | 按需引入(2t日志调试) |
| 24 | `test_dtensor_ops.py` | 1230L / 10t | `tensor/` (31L / 1t) | 2026-01-12 | **P1** | 保留现有31行用例，新增test_dtensor_op_db.py接入op_db扫库 |
| 25 | `test_dtensor_testbase.py` | 100L / 4t | **缺失** | — | **P2** | 随common_dtensor.py升级同步自检用例 |
| 26 | `test_dynamic.py` | 75L / 1t | **缺失** | — | **P2** | 按需引入(动态形状SymInt+DTensor) |
| 27 | `test_embedding_ops.py` | 273L / 5t | 仅 `_tensor/` (129L / 2t) | 2023-12-02 | **P1** | 保留_tensor存量；在tensor/同步2.15 Embedding+_MaskPartial(5t) |
| 28 | `test_experimental_ops.py` | 198L / 3t | **缺失** | — | **P2** | 按需引入(3t实验算子) |
| 29 | `test_init.py` | 422L / 10t | 仅 `_tensor/` (457L / 9t) | 2026-09-24 | **P1** | 保留_tensor存量(2026-09已较新)，在tensor/补齐差额 |
| 30 | `test_math_ops.py` | 2038L / 56t | `tensor/` (1404L / 46t) | 2026-09-24 | **P1** | 在现有文件增量同步2.15差异用例(46t->56t) |
| 31 | `test_matrix_ops.py` | 1168L / 26t | `tensor/` (978L / 33t) | 2026-04-17 | **P1** | 在现有文件增量核对2.15差异用例 |
| 32 | `test_op_schema.py` | 135L / 3t | **缺失** | — | **P2** | 按需引入(3t schema校验) |
| 33 | `test_op_strategy.py` | 1891L / 53t | **缺失** | — | **P1** | 在tensor/新增，覆盖OpStrategy规则(可先走单卡/LocalTensor) |
| 34 | `test_optimizers.py` | 786L / 13t | **缺失** | — | **P0** | 在tensor/新增，覆盖11种torch.optim+foreach |
| 35 | `test_placement_types.py` | 405L / 17t | **缺失** | — | **P0** | 在tensor/新增，直接覆盖Partial/Shard/_MaskPartial/_StridedShard |
| 36 | `test_pointwise_ops.py` | 1441L / 33t | 仅 `_tensor/` (328L / 7t) | 2026-05-21 | **P1** | 保留_tensor存量；在tensor/同步2.15逐元素+foreach用例(33t) |
| 37 | `test_random_ops.py` | 1085L / 27t | 仅 `_tensor/` (319L / 6t) | 2026-04-17 | **P1** | 保留_tensor存量；在tensor/同步2.15随机+accelerator.random联动(27t) |
| 38 | `test_redistribute.py` | 3303L / 68t | 仅 `_tensor/` (278L / 7t) | 2026-06-04 | **P0** | 保留_tensor存量；在tensor/同步2.15重分布核心用例(68t) |
| 39 | `test_single_dim_strategy.py` | 2142L / 36t | **缺失** | — | **P1** | 在tensor/新增，覆盖2.14/2.15新单维分片推导框架 |
| 40 | `test_strategy_validation.py` | 1550L / 78t | **缺失** | — | **P2** | 按需引入(78t规则校验，适合nightly巡检) |
| 41 | `test_tensor_ops.py` | 2084L / 71t | 仅 `_tensor/` (263L / 15t) | 2023-12-02 | **P1** | 保留_tensor存量；在tensor/同步2.15全量张量操作用例(71t) |
| 42 | `test_utils.py` | 2026L / 43t | 仅 `_tensor/` (222L / 4t) | 2026-09-15 | **P1** | 保留_tensor存量；在tensor/同步2.15分片工具函数用例(43t) |
| 43 | `test_view_ops.py` | 3173L / 47t | 仅 `_tensor/` (482L / 5t) | 2026-04-28 | **P1** | 保留_tensor存量；在tensor/同步2.15视图变换用例(47t) |
| 44 | `test_xla_integration.py` | 180L / 3t | **缺失** | — | **豁免** | XLA后端专属，Ascend NPU无需移植 |

### 3.4 除 `test/distributed/tensor/` 外，对应 A 类/B 类清单的新增专项测试文件（6 个）

| 目标测试文件路径 | 覆盖的清单 API 范围 | 关键测试点与运行形态 |
|---|---|---|
| `test/distributed/fsdp2/test_fully_shard_215_api.py` | **A2 全部 19 个可用 FSDP2 API**（`finalize_backward`、`set_manual_backward_finalization`、`set_keep_unsharded_storage`、`GradientReductionHandle(.wait)`、`UnshardHandle(.wait)`、`DataParallelMeshDims`、`reset_iter_state`、`set_custom_*`、`set_separate_reduce_scatter_group` 等） | 2/4 卡 HCCL；**直接调用原生 `torch.distributed.fsdp.fully_shard`**（避开 `torch_npu.distributed.fsdp._add_fsdp_patch` 的 2.15 已知冲突）；`set_symm_mem_for_comm` 标注依赖 NPUSHMEM 跳过 |
| `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` | **A3 全部 13 个 DCP DTensor API**（`create_default_{global_load,global_save,local_save}_plan`、`create_read_items_for_chunk_list`、`DefaultStager.*`、`AsyncSaveResponse`、`load_sharded_optimizer_state_dict` 等） | 2/4 卡 HCCL；验证 DTensor 模型/优化器 save→reshard→load 与异步 CPU staging 同步完整性 |
| `test/distributed/pipelining/test_dtensor_pp_integration.py` | **A4 全部 3 个 Pipelining API**（`ScheduleDualPipeV`、`PipelineStage.register_forward_context`、`PipelineStageInfo`） | 2/4 卡 HCCL；移植上游 2.15 `test_dtensor_pp_integration.py`，验证 PP Stage 间 DTensor 激活收发、保分片切分与 `register_forward_context` |
| `test/distributed/test_device_mesh.py`（增量追加） | **A1 `DeviceMesh.abort`** | 2 卡 HCCL；先补标准用例并标注已知缺陷 `expectedFailure`（关联 `ProcessGroupHCCL::abort` 未 override） |
| `test/distributed/tensor/test_dtensor_custom_op_library.py` | **B3 全部 12 个 `torch.library.*` API** | 2 卡 HCCL；1 套端到端验证 `custom_op` + `register_fake` + `register_autograd` + `opcheck` + `register_sharding` 接收 DTensor 输入并反向求导 |
| `test/distributed/tensor/test_dtensor_serialization.py` | **B4 全部 9 个 `torch.serialization.*` API** | 2 卡 HCCL / 单卡 `LocalTensorMode`；验证 `torch.save`/`torch.load(weights_only=True)` 与 `get_unsafe_globals_in_checkpoint` 正确放行 `DTensor`/`DeviceMesh`/`Placement` |

---

## 4. 分阶段实施节奏建议

1. **Phase 1（测试基座 + P0 API 全闭环）**：
   - 升级 `torch_npu/testing/_internal/common_dtensor.py` 并新建 `test/distributed/tensor/npu_dtensor_skips.json`；
   - 完成 **13 个 P0 上游 DTensor 文件** + **6 个 A/B 类专项测试文件**，实现本次清单 **A 类 61 个 API + B1/B3/B4 主链路 100% 有 NPU 用例覆盖**。
2. **Phase 2（P1 核心算子分片与 OpInfo 扫库）**：
   - 补齐 `test_tensor_ops`、`test_view_ops`、`test_pointwise_ops`、`test_random_ops`（含 B5 `torch.accelerator.random` 联动）、`test_embedding_ops`、`test_utils`、`test_op_strategy`、`test_single_dim_strategy`、`test_convolution_ops`、`debug/test_debug_mode`；
   - 上线 `test_dtensor_op_db.py`（优先走 `NPULocalDTensorOpTestBase` 跑通全量 `op_db` + NPU 高频算子多卡 FP32/BF16 白名单），以及分步对齐 `test_dtensor_compile.py`。
3. **Phase 3（P2 高阶与长尾看护）**：
   - 视算力与 NPUSHMEM/编译成熟度逐步引入 P2 文件（`test_strategy_validation`、`test_compile_on_one_rank`、`test_dtensor_dispatch_overhead`、`test_micro_pipeline_tp` 等）。

---

## 5. 前置已知代码与 CI 风险备忘（本期不做改造，仅作测试执行参考）

由于本期明确不动框架代码与 CI 脚本，编写与手工执行新用例时请注意以下 **4 个已在 `pta/master` 实测确认的边界风险**：

1. **`DeviceMesh.abort()` 底层虚函数未覆盖**：[ProcessGroupHCCL.hpp:L751](file:///D:/Dataall/dev/open-source/pta/master/torch_npu/csrc/distributed/ProcessGroupHCCL.hpp#L751) 当前为 `bool abort(c10::optional<std::string> abortReason = c10::nullopt)`，未 override 上游 `void c10d::Backend::abort()`。本期用例先写全断言并登记进 `npu_dtensor_skips.json` / `@unittest.expectedFailure`，待后续 C++ 修复后直接转绿。
2. **`torch_npu.distributed.fsdp.fully_shard` 在 2.15 补丁冲突**：[_add_fsdp_patch.py:L202-L206](file:///D:/Dataall/dev/open-source/pta/master/torch_npu/distributed/fsdp/_add_fsdp_patch.py#L202-L206) 仍在 patch 2.15 已移除的 `FSDPParamGroup._wait_all_gather_streams_on_event`。本期 A2 的 FSDP2 API 用例请**直接测试上游原生 `torch.distributed.fsdp.fully_shard`**，避免被旧 patch 阻塞。
3. **PTA PR 门禁映射未递归扫描子目录**：[directory_mapping.py:L51](file:///D:/Dataall/dev/open-source/pta/master/ci/access_control/strategy/directory_mapping.py#L51) 对 `test/distributed` 使用非递归 `.glob('test_*.py')`，导致 `test/distributed/tensor/`、`fsdp2/`、`checkpoint/`、`pipelining/` 子目录用例不会在改框架代码时自动触发。本期交付用例后，请**显式指定子目录运行回归**，并在后续迭代单立任务修补门禁映射。
4. **SymmMem 底层算子边界**：[NPUSHMEMExtension.cpp:L143-L145](file:///D:/Dataall/dev/open-source/pta/master/torch_npu/csrc/distributed/symm_mem/NPUSHMEMExtension.cpp#L143-L145) 仅注册了 `nvshmem_put`/`nvshmem_get` 2 个算子，其余 15 个 `torch.ops.symm_mem.*` 与 `FSDPModule.set_symm_mem_for_comm` 暂不具备底层算子实现，用例中显式标注 unsupported 边界即可。

---

## 6. 410 个 API 完整 DTensor 支持与用例补齐表格

> 以下表格与 [`PTA_2.15_410_API_DTensor支持与用例补齐矩阵.csv`](./PTA_2.15_410_API_DTensor支持与用例补齐矩阵.csv) 完全一致，涵盖全部 **410 个** API（零遗漏），其中 PTA 现有测试列均基于 `D:\Dataall\dev\open-source\pta\master\test` 实测扫描。

### 6.1 A 类：直接涉及 DTensor（必须逐项补齐用例）（共 61 个）

| # | API | 边界分类 | 涉及 DTensor | PTA 支持现状 | PTA 现有测试（实测） | 本次用例补齐动作 | 目标测试文件 |
|---:|---|---|:---:|---|---|---|---|
| 288 | `torch.distributed.device_mesh.DeviceMesh.abort` | A1-L1原生DTensor | 是 | 有已知阻断(ProcessGroupHCCL::abort未override) | 无 | P0-新增用例(先标已知缺陷/xfail待底层修复) | `test/distributed/test_device_mesh.py` |
| 184 | `torch.distributed.device_mesh.DeviceMesh.device_type` | A1-L1原生DTensor | 是 | 已支持且有测 | distributed/_tensor/test_api.py; distributed/test_device_mesh.py | 保留存量，回归验证 | `test/distributed/test_device_mesh.py` |
| 185 | `torch.distributed.device_mesh.DeviceMesh.mesh` | A1-L1原生DTensor | 是 | 已支持且有测 | distributed/test_device_mesh.py | 保留存量，回归验证 | `test/distributed/test_device_mesh.py` |
| 186 | `torch.distributed.device_mesh.DeviceMesh.mesh_dim_names` | A1-L1原生DTensor | 是 | 已支持且有测 | distributed/_tensor/test_dtensor_compile.py; distributed/_tensor/test_pointwise_ops.py; distributed/fsdp2/test_fully_shard_clip_grad_norm_.py (+5) | 保留存量，回归验证 | `test/distributed/test_device_mesh.py` |
| 230 | `torch.distributed.tensor.DTensor.placements` | A1-L1原生DTensor | 是 | 已支持且有测 | distributed/_tensor/test_api.py; distributed/_tensor/test_common_rules.py; distributed/_tensor/test_dtensor.py (+15) | 保留存量，随新用例持续覆盖 | `test/distributed/tensor/test_dtensor_v215.py` |
| 231 | `torch.distributed.tensor.debug.CommDebugMode.generate_json_dump` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增上游对齐用例 | `test/distributed/tensor/debug/test_comm_mode_features.py` |
| 232 | `torch.distributed.tensor.debug.CommDebugMode.get_comm_counts` | A1-L1原生DTensor | 是 | 已支持且有测 | distributed/_tensor/test_dtensor.py; distributed/fsdp2/test_fully_shard_clip_grad_norm_.py; distributed/fsdp2/test_fully_shard_comm.py (+3) | 保留存量，并在 debug/ 补专项 | `test/distributed/tensor/debug/test_comm_mode.py` |
| 233 | `torch.distributed.tensor.debug.CommDebugMode.get_parameter_info` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增上游对齐用例 | `test/distributed/tensor/debug/test_comm_mode_features.py` |
| 234 | `torch.distributed.tensor.debug.CommDebugMode.get_sharding_info` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增上游对齐用例 | `test/distributed/tensor/debug/test_comm_mode_features.py` |
| 235 | `torch.distributed.tensor.debug.CommDebugMode.get_total_counts` | A1-L1原生DTensor | 是 | 已支持(仅老_tensor有测) | distributed/_tensor/test_dtensor.py; distributed/_tensor/test_pointwise_ops.py; distributed/_tensor/test_utils.py (+4) | 保留存量，并在 debug/ 补专项 | `test/distributed/tensor/debug/test_comm_mode.py` |
| 236 | `torch.distributed.tensor.experimental.implicit_replication` | A1-L1原生DTensor | 是 | 已支持且有测 | distributed/fsdp2/test_fully_shard_comm.py; distributed/tensor/parallel/test_tp_examples.py | 保留存量，补边界异常场景 | `test/distributed/tensor/test_dtensor_v215.py` |
| 237 | `torch.distributed.tensor.linspace` | A1-L1原生DTensor | 是 | 已支持(仅老_tensor/test_init.py有测) | distributed/_tensor/test_init.py | 保留存量，在tensor/新用例补齐2.15多卡场景 | `test/distributed/tensor/test_dtensor.py` |
| 238 | `torch.distributed.tensor.logspace` | A1-L1原生DTensor | 是 | 已支持(仅老_tensor/test_init.py有测) | distributed/_tensor/test_init.py | 保留存量，在tensor/新用例补齐2.15多卡场景 | `test/distributed/tensor/test_dtensor.py` |
| 239 | `torch.distributed.tensor.parallel.PrepareModuleInputOutput` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-增量补充TP样式用例 | `test/distributed/tensor/parallel/test_tp_style.py` |
| 240 | `torch.distributed.tensor.parallel.api.parallelize_module` | A1-L1原生DTensor | 是 | 已支持且有测(2025-03版) | distributed/_tensor/test_dtensor.py; distributed/_tensor/test_dtensor_compile.py; distributed/fsdp2/test_fully_shard_state_dict.py (+4) | P0-增量补齐2.15新参数与2D组合 | `test/distributed/tensor/parallel/test_parallelize_api.py` |
| 241 | `torch.distributed.tensor.parallel.input_reshard.input_reshard` | A1-L1原生DTensor | 是 | 已支持(仅1处用例) | distributed/tensor/parallel/test_tp_examples.py | P0-增量补齐多场景与反向校验 | `test/distributed/tensor/parallel/test_tp_examples.py` |
| 242 | `torch.distributed.tensor.placement_types.Partial.ALL_REDUCE_OPS` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增Placement专项用例 | `test/distributed/tensor/test_placement_types.py` |
| 243 | `torch.distributed.tensor.placement_types.Partial.LINEAR_REDUCE_OPS` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增Placement专项用例 | `test/distributed/tensor/test_placement_types.py` |
| 244 | `torch.distributed.tensor.placement_types.Shard.local_shard_size_and_offset` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增Placement专项用例 | `test/distributed/tensor/test_placement_types.py` |
| 245 | `torch.distributed.tensor.placement_types._MaskPartial` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增Placement+Embedding用例 | `test/distributed/tensor/test_placement_types.py` |
| 246 | `torch.distributed.tensor.placement_types._MaskPartial.mask_buffer` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增Placement专项用例 | `test/distributed/tensor/test_placement_types.py` |
| 247 | `torch.distributed.tensor.placement_types._MaskPartial.offset_dim` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增Placement专项用例 | `test/distributed/tensor/test_placement_types.py` |
| 248 | `torch.distributed.tensor.placement_types._MaskPartial.offset_shape` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增Placement专项用例 | `test/distributed/tensor/test_placement_types.py` |
| 249 | `torch.distributed.tensor.placement_types._StridedShard.local_shard_size_and_offset` | A1-L1原生DTensor | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增2D FSDP2+TP分片用例 | `test/distributed/tensor/test_placement_types.py` |
| 250 | `torch.distributed.tensor.placement_types._StridedShard.split_factor` | A1-L1原生DTensor | 是 | 已支持(仅老_tensor有1处) | distributed/_tensor/test_pointwise_ops.py | P0-在Placement专项补全 | `test/distributed/tensor/test_placement_types.py` |
| 195 | `torch.distributed.fsdp.DataParallelMeshDims` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 292 | `torch.distributed.fsdp.FSDPModule.finalize_backward` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 196 | `torch.distributed.fsdp.FSDPModule.reset_iter_state` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 197 | `torch.distributed.fsdp.FSDPModule.set_allocate_memory_from_process_group_for_comm` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 198 | `torch.distributed.fsdp.FSDPModule.set_custom_all_gather` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 199 | `torch.distributed.fsdp.FSDPModule.set_custom_reduce_scatter` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 200 | `torch.distributed.fsdp.FSDPModule.set_force_sum_reduction_for_comms` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 201 | `torch.distributed.fsdp.FSDPModule.set_gradient_divide_factor` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 293 | `torch.distributed.fsdp.FSDPModule.set_keep_unsharded_storage` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 294 | `torch.distributed.fsdp.FSDPModule.set_manual_backward_finalization` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 202 | `torch.distributed.fsdp.FSDPModule.set_reduce_scatter_max_input_buffers` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 203 | `torch.distributed.fsdp.FSDPModule.set_reduce_scatter_unused_params` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 204 | `torch.distributed.fsdp.FSDPModule.set_reshard_after_forward` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 205 | `torch.distributed.fsdp.FSDPModule.set_separate_reduce_scatter_group` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 206 | `torch.distributed.fsdp.FSDPModule.set_symm_mem_for_comm` | A2-L2深度集成(FSDP2) | 是 | 受限于NPUSHMEM算子未齐(仅2/17) | 无 | P2-按NPUSHMEM就绪度补测/暂标预期跳过 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 295 | `torch.distributed.fsdp.GradientReductionHandle` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 296 | `torch.distributed.fsdp.GradientReductionHandle.wait` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 212 | `torch.distributed.fsdp.UnshardHandle` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 213 | `torch.distributed.fsdp.UnshardHandle.wait` | A2-L2深度集成(FSDP2) | 是 | 原生torch.distributed.fsdp继承，暂无PTA用例(注意绕开_add_fsdp_patch) | 无 | P0-新增2.15 FSDP2原生多卡HCCL用例 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 214 | `torch.distributed.fsdp.share_comm_ctx` | A2-L2深度集成(FSDP2) | 是 | 原生FSDP2支持且有测(注意_add_fsdp_patch在2.15冲突) | distributed/_composable/fsdp/test_fully_shard_training.py | 保留存量，补2.15原生路径验证 | `test/distributed/fsdp2/test_fully_shard_215_api.py` |
| 166 | `torch.distributed.checkpoint.default_planner.create_default_global_load_plan` | A3-L2深度集成(DCP) | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增DTensor DCP规划/Staging多卡用例 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 167 | `torch.distributed.checkpoint.default_planner.create_default_global_save_plan` | A3-L2深度集成(DCP) | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增DTensor DCP规划/Staging多卡用例 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 168 | `torch.distributed.checkpoint.default_planner.create_default_local_save_plan` | A3-L2深度集成(DCP) | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增DTensor DCP规划/Staging多卡用例 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 172 | `torch.distributed.checkpoint.metadata.TensorProperties` | A3-L2深度集成(DCP) | 是 | 上游继承，PTA已有部分用例(需补DTensor reshard) | distributed/checkpoint/test_empty_state_dict_load_planner.py; distributed/checkpoint/test_loadplan_api.py; distributed/checkpoint/test_planner_api.py | P0-补充DTensor分片规划/读写/Staging场景 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 173 | `torch.distributed.checkpoint.metadata.TensorStorageMetadata` | A3-L2深度集成(DCP) | 是 | 上游继承，PTA已有部分用例(需补DTensor reshard) | distributed/checkpoint/test_checkpoint.py; distributed/checkpoint/test_empty_state_dict_load_planner.py; distributed/checkpoint/test_loadplan_api.py | P0-补充DTensor分片规划/读写/Staging场景 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 174 | `torch.distributed.checkpoint.optimizer.load_sharded_optimizer_state_dict` | A3-L2深度集成(DCP) | 是 | 上游继承，PTA已有部分用例(需补DTensor reshard) | distributed/checkpoint/test_fsdp_optim_state.py | P0-补充DTensor分片规划/读写/Staging场景 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 176 | `torch.distributed.checkpoint.planner_helpers.create_read_items_for_chunk_list` | A3-L2深度集成(DCP) | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增DTensor DCP规划/Staging多卡用例 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 177 | `torch.distributed.checkpoint.staging.AsyncStager.close` | A3-L2深度集成(DCP) | 是 | 上游继承，PTA已有部分用例(需补DTensor reshard) | distributed/checkpoint/test_staging_api.py | P0-补充DTensor分片规划/读写/Staging场景 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 178 | `torch.distributed.checkpoint.staging.DefaultStager` | A3-L2深度集成(DCP) | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增DTensor DCP规划/Staging多卡用例 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 179 | `torch.distributed.checkpoint.staging.DefaultStager.close` | A3-L2深度集成(DCP) | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增DTensor DCP规划/Staging多卡用例 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 180 | `torch.distributed.checkpoint.staging.DefaultStager.stage` | A3-L2深度集成(DCP) | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增DTensor DCP规划/Staging多卡用例 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 181 | `torch.distributed.checkpoint.staging.DefaultStager.synchronize_staging` | A3-L2深度集成(DCP) | 是 | 上游继承，PTA已有部分用例(需补DTensor reshard) | distributed/checkpoint/test_staging_api.py | P0-补充DTensor分片规划/读写/Staging场景 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 182 | `torch.distributed.checkpoint.state_dict_saver.AsyncSaveResponse` | A3-L2深度集成(DCP) | 是 | 上游继承，暂无PTA用例 | 无 | P0-新增DTensor DCP规划/Staging多卡用例 | `test/distributed/checkpoint/test_dcp_dtensor_planner_stager.py` |
| 297 | `torch.distributed.pipelining.PipelineStage.register_forward_context` | A4-L2深度集成(Pipelining) | 是 | 上游2.15新增，暂无PTA用例 | 无 | P0-新增PP+DTensor前向上下文用例 | `test/distributed/pipelining/test_dtensor_pp_integration.py` |
| 298 | `torch.distributed.pipelining.PipelineStageInfo` | A4-L2深度集成(Pipelining) | 是 | 上游2.15新增，暂无PTA用例 | 无 | P0-新增PP StageInfo用例 | `test/distributed/pipelining/test_dtensor_pp_integration.py` |
| 223 | `torch.distributed.pipelining.schedules.ScheduleDualPipeV` | A4-L2深度集成(Pipelining) | 是 | 上游2.15特性，暂无PTA用例 | 无 | P0-新增PP+DTensor集成用例 | `test/distributed/pipelining/test_dtensor_pp_integration.py` |

### 6.2 B 类：与 DTensor 关键交叉协同（按集成链路覆盖）（共 140 个）

| # | API | 边界分类 | 涉及 DTensor | PTA 支持现状 | PTA 现有测试（实测） | 本次用例补齐动作 | 目标测试文件 |
|---:|---|---|:---:|---|---|---|---|
| 308 | `torch.export.ExportedProgram.call_spec` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 309 | `torch.export.ExportedProgram.constants` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 310 | `torch.export.ExportedProgram.dialect` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 311 | `torch.export.ExportedProgram.example_inputs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 312 | `torch.export.ExportedProgram.graph` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 313 | `torch.export.ExportedProgram.graph_module` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 314 | `torch.export.ExportedProgram.graph_signature` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 315 | `torch.export.ExportedProgram.module_call_graph` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 316 | `torch.export.ExportedProgram.range_constraints` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 317 | `torch.export.ExportedProgram.state_dict` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 318 | `torch.export.ExportedProgram.tensor_constants` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 319 | `torch.export.ExportedProgram.validate` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 320 | `torch.export.ExportedProgram.verifier` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 321 | `torch.export.ExportedProgram.verifiers` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 322 | `torch.export.custom_obj.ScriptObjectMeta` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 323 | `torch.export.draft_export` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 324 | `torch.export.dynamic_shapes.AdditionalInputs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 325 | `torch.export.dynamic_shapes.AdditionalInputs.add` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 326 | `torch.export.dynamic_shapes.AdditionalInputs.dynamic_shapes` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | _inductor/dvm/test_dvm_graph_fusion.py; _inductor/test_multi_slice_concat_pass.py; dynamo/test_export.py (+4) | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 327 | `torch.export.dynamic_shapes.AdditionalInputs.verify` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 328 | `torch.export.dynamic_shapes.dims` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 329 | `torch.export.exported_program.ModuleCallEntry` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 330 | `torch.export.exported_program.ModuleCallSignature` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 331 | `torch.export.graph_signature.ConstantArgument` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 332 | `torch.export.graph_signature.ConstantArgument.name` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 333 | `torch.export.graph_signature.ConstantArgument.value` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 334 | `torch.export.graph_signature.CustomObjArgument.class_fqn` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 335 | `torch.export.graph_signature.CustomObjArgument.fake_val` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 336 | `torch.export.graph_signature.CustomObjArgument.name` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 337 | `torch.export.graph_signature.ExportBackwardSignature` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 338 | `torch.export.graph_signature.ExportBackwardSignature.gradients_to_parameters` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 339 | `torch.export.graph_signature.ExportBackwardSignature.gradients_to_user_inputs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 340 | `torch.export.graph_signature.ExportBackwardSignature.loss_output` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 341 | `torch.export.graph_signature.ExportGraphSignature.assertion_dep_token` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 342 | `torch.export.graph_signature.ExportGraphSignature.backward_signature` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 343 | `torch.export.graph_signature.ExportGraphSignature.buffers` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 344 | `torch.export.graph_signature.ExportGraphSignature.buffers_to_mutate` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 345 | `torch.export.graph_signature.ExportGraphSignature.input_specs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | distributed/tensor/test_dtensor_native_kwargs_strategy.py | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 346 | `torch.export.graph_signature.ExportGraphSignature.input_tokens` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 347 | `torch.export.graph_signature.ExportGraphSignature.inputs_to_buffers` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 348 | `torch.export.graph_signature.ExportGraphSignature.inputs_to_lifted_custom_objs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 349 | `torch.export.graph_signature.ExportGraphSignature.inputs_to_lifted_tensor_constants` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 350 | `torch.export.graph_signature.ExportGraphSignature.inputs_to_parameters` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 351 | `torch.export.graph_signature.ExportGraphSignature.lifted_custom_objs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 352 | `torch.export.graph_signature.ExportGraphSignature.lifted_tensor_constants` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 353 | `torch.export.graph_signature.ExportGraphSignature.non_persistent_buffers` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 354 | `torch.export.graph_signature.ExportGraphSignature.output_specs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | distributed/tensor/test_dtensor_native_kwargs_strategy.py; test_torch_npu_init.py | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 355 | `torch.export.graph_signature.ExportGraphSignature.output_tokens` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 356 | `torch.export.graph_signature.ExportGraphSignature.parameters` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 357 | `torch.export.graph_signature.ExportGraphSignature.parameters_to_mutate` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 358 | `torch.export.graph_signature.ExportGraphSignature.user_inputs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 359 | `torch.export.graph_signature.ExportGraphSignature.user_inputs_to_mutate` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 360 | `torch.export.graph_signature.ExportGraphSignature.user_outputs` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 361 | `torch.export.graph_signature.InputKind.BUFFER` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 362 | `torch.export.graph_signature.InputKind.CONSTANT_TENSOR` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 363 | `torch.export.graph_signature.InputKind.CUSTOM_OBJ` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 364 | `torch.export.graph_signature.InputKind.PARAMETER` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 365 | `torch.export.graph_signature.InputKind.TOKEN` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 366 | `torch.export.graph_signature.InputKind.USER_INPUT` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 367 | `torch.export.graph_signature.InputSpec.arg` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 368 | `torch.export.graph_signature.InputSpec.kind` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 369 | `torch.export.graph_signature.InputSpec.persistent` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 370 | `torch.export.graph_signature.InputSpec.target` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 371 | `torch.export.graph_signature.OutputKind.BUFFER_MUTATION` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 372 | `torch.export.graph_signature.OutputKind.GRADIENT_TO_PARAMETER` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 373 | `torch.export.graph_signature.OutputKind.GRADIENT_TO_USER_INPUT` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 374 | `torch.export.graph_signature.OutputKind.LOSS_OUTPUT` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 375 | `torch.export.graph_signature.OutputKind.PARAMETER_MUTATION` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 376 | `torch.export.graph_signature.OutputKind.TOKEN` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 377 | `torch.export.graph_signature.OutputKind.USER_INPUT_MUTATION` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 378 | `torch.export.graph_signature.OutputKind.USER_OUTPUT` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 379 | `torch.export.graph_signature.OutputSpec.arg` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 380 | `torch.export.graph_signature.OutputSpec.kind` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 381 | `torch.export.graph_signature.OutputSpec.target` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 382 | `torch.export.graph_signature.SymBoolArgument.name` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 383 | `torch.export.graph_signature.SymFloatArgument.name` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 384 | `torch.export.graph_signature.SymIntArgument.name` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 385 | `torch.export.graph_signature.TensorArgument` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 386 | `torch.export.graph_signature.TensorArgument.name` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 387 | `torch.export.graph_signature.TokenArgument` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 388 | `torch.export.graph_signature.TokenArgument.name` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 389 | `torch.export.pt2_archive.PT2ArchiveReader` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 390 | `torch.export.pt2_archive.PT2ArchiveReader.archive_version` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 391 | `torch.export.pt2_archive.PT2ArchiveReader.get_file_names` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 392 | `torch.export.pt2_archive.PT2ArchiveWriter.has_record` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 393 | `torch.export.pt2_archive.PT2ArchiveWriter.write_file` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 394 | `torch.export.pt2_archive.PT2ArchiveWriter.write_folder` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 395 | `torch.export.pt2_archive.is_pt2_package` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 396 | `torch.export.unflatten.FlatArgsAdapter.get_flat_arg_paths` | B1-交叉协同(Export) | 交叉协同 | 上游继承，PTA暂无DTensor Export用例 | 无 | P0-通过1套DTensor Export集成用例统一覆盖(不逐属性单写) | `test/distributed/tensor/test_dtensor_export.py` |
| 137 | `torch.distributed._symmetric_memory.get` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | 无 | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 138 | `torch.distributed._symmetric_memory.get_backend` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | distributed/test_set_backend.py | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 139 | `torch.distributed._symmetric_memory.get_mem_pool` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | 无 | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 140 | `torch.distributed._symmetric_memory.get_signal_pad_size` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | 无 | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 141 | `torch.distributed._symmetric_memory.is_nvshmem_available` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | 无 | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 142 | `torch.distributed._symmetric_memory.is_symm_mem_tensor` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | 无 | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 143 | `torch.distributed._symmetric_memory.reduce_scatter_offset` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | 无 | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 144 | `torch.distributed._symmetric_memory.set_backend` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | distributed/test_set_backend.py | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 145 | `torch.distributed._symmetric_memory.set_signal_pad_size` | B2-交叉协同(SymmMem) | 交叉协同 | 上游查询/配置接口，PTA仅部分测试 | 无 | P2-补齐NPU查询/配置边界用例(与NPUSHMEM解耦) | `test/distributed/shmem/test_shmem.py` |
| 252 | `torch.library.Library.register_symm_mem_args` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 266 | `torch.ops.symm_mem.all_to_all_vdev` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 267 | `torch.ops.symm_mem.all_to_all_vdev_2d` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 268 | `torch.ops.symm_mem.all_to_all_vdev_2d_offset` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 269 | `torch.ops.symm_mem.multi_root_tile_reduce` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 270 | `torch.ops.symm_mem.multimem_all_gather_out` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 271 | `torch.ops.symm_mem.multimem_all_reduce_` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 397 | `torch.ops.symm_mem.nvshmem_all_to_all` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 398 | `torch.ops.symm_mem.nvshmem_broadcast` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 399 | `torch.ops.symm_mem.nvshmem_get` | B2-交叉协同(SymmMem) | 交叉协同 | PTA已实现(NPUSHMEMExtension.cpp)且有shmem用例 | distributed/shmem/test_shmem.py | 保留存量，按需补与DTensor/TP组合验证 | `test/distributed/shmem/test_shmem.py` |
| 400 | `torch.ops.symm_mem.nvshmem_get_out` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 401 | `torch.ops.symm_mem.nvshmem_put` | B2-交叉协同(SymmMem) | 交叉协同 | PTA已实现(NPUSHMEMExtension.cpp)且有shmem用例 | distributed/shmem/test_shmem.py | 保留存量，按需补与DTensor/TP组合验证 | `test/distributed/shmem/test_shmem.py` |
| 402 | `torch.ops.symm_mem.nvshmem_put_with_signal` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 403 | `torch.ops.symm_mem.nvshmem_wait_for_signal` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 272 | `torch.ops.symm_mem.one_shot_all_reduce` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 273 | `torch.ops.symm_mem.one_shot_all_reduce_out` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 274 | `torch.ops.symm_mem.tile_reduce` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 275 | `torch.ops.symm_mem.two_shot_all_reduce_` | B2-交叉协同(SymmMem) | 交叉协同 | PTA暂未注册该PrivateUse1 symm_mem算子 | 无 | P2-待NPUSHMEM底层补齐后验证，当前登记unsupported边界 | `test/distributed/shmem/test_shmem.py` |
| 251 | `torch.library.Library.fallback` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | 无 | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 253 | `torch.library.custom_op` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | _inductor/test_inductor_graph_partition.py; onnx/test_utility_funs.py; test_autograd.py | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 254 | `torch.library.define` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | dynamo/test_misc.py | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 255 | `torch.library.fallthrough_kernel` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | 无 | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 256 | `torch.library.get_ctx` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | 无 | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 257 | `torch.library.impl_abstract` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | 无 | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 258 | `torch.library.opcheck` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | distributed/test_functional_differentials.py | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 259 | `torch.library.register_autograd` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | test_autograd.py | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 260 | `torch.library.register_fake` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | _inductor/test_inductor_graph_partition.py | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 261 | `torch.library.register_kernel` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | 无 | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 262 | `torch.library.triton_op` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | _inductor/test_add_triton_wrap.py | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 263 | `torch.library.wrap_triton` | B3-交叉协同(CustomOp) | 交叉协同 | 通用自定义算子机制，PTA缺与DTensor组合用例 | _inductor/test_add_triton_wrap.py | P0-补1套custom_op+register_fake/autograd+register_sharding端到端用例 | `test/distributed/tensor/test_dtensor_custom_op_library.py` |
| 278 | `torch.serialization.StorageType` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 279 | `torch.serialization.check_module_version_greater_or_equal` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 404 | `torch.serialization.get_crc32_options` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 405 | `torch.serialization.get_default_load_endianness` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 406 | `torch.serialization.get_default_mmap_options` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 407 | `torch.serialization.get_unsafe_globals_in_checkpoint` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 408 | `torch.serialization.register_package` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 409 | `torch.serialization.set_crc32_options` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 410 | `torch.serialization.set_default_load_endianness` | B4-交叉协同(Serialization) | 交叉协同 | 上游已add_safe_globals(DTensor)，PTA无DTensor序列化验证 | 无 | P0-补1套DTensor weights_only=True/unsafe_globals验证用例 | `test/distributed/tensor/test_dtensor_serialization.py` |
| 29 | `torch.accelerator.random.get_rng_state` | B5-交叉协同(AcceleratorRNG) | 交叉协同 | 上游通用RNG入口，PTA暂无与DTensor RNG联动用例 | 无 | P1-在DTensor随机用例中验证与OffsetBasedRNGTracker协同 | `test/distributed/tensor/test_random_ops_v215.py` |
| 30 | `torch.accelerator.random.get_rng_state_all` | B5-交叉协同(AcceleratorRNG) | 交叉协同 | 上游通用RNG入口，PTA暂无与DTensor RNG联动用例 | 无 | P1-在DTensor随机用例中验证与OffsetBasedRNGTracker协同 | `test/distributed/tensor/test_random_ops_v215.py` |
| 31 | `torch.accelerator.random.initial_seed` | B5-交叉协同(AcceleratorRNG) | 交叉协同 | 上游通用RNG入口，PTA暂无与DTensor RNG联动用例 | 无 | P1-在DTensor随机用例中验证与OffsetBasedRNGTracker协同 | `test/distributed/tensor/test_random_ops_v215.py` |

### 6.3 C 类：明确不涉及 DTensor（排除出 DTensor 专项，走常规 NPU/c10d 测试）（共 209 个）

| # | API | 边界分类 | 涉及 DTensor | PTA 支持现状 | PTA 现有测试（实测） | 本次用例补齐动作 | 目标测试文件 |
|---:|---|---|:---:|---|---|---|---|
| 32 | `torch.autograd.function.BackwardCFunction.apply_boxed` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 280 | `torch.autograd.function.BackwardCFunction.input_grad_buffers` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 33 | `torch.autograd.function.FunctionCtx` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | autograd/test_node_metadata_save_for_backward.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 281 | `torch.autograd.function.FunctionCtx.input_grad_buffers` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 34 | `torch.autograd.function.FunctionMeta` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 35 | `torch.autograd.function.InplaceFunction.forward` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 282 | `torch.autograd.function.InplaceFunction.input_grad_buffers` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 36 | `torch.autograd.function.InplaceFunction.mark_non_differentiable` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | dynamo/test_autograd_function.py; test_autograd.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 37 | `torch.autograd.function.InplaceFunction.set_output_grad_dtype` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 38 | `torch.autograd.function.InplaceFunction.setup_context` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | autograd/test_setup_context_NestedIOFunction_saved_tensors.py; dynamo/test_autograd_function.py; functorch/test_eager_transforms.py (+3) | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 39 | `torch.autograd.function.NestedIOFunction.backward` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | autograd/test_inplacefunction_vjp_nestediofunction_backward.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 40 | `torch.autograd.function.NestedIOFunction.backward_extended` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | autograd/test_inplacefunction_vjp_nestediofunction_backward.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 283 | `torch.autograd.function.NestedIOFunction.input_grad_buffers` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 41 | `torch.autograd.function.NestedIOFunction.mark_non_differentiable` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | dynamo/test_autograd_function.py; test_autograd.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 42 | `torch.autograd.function.NestedIOFunction.saved_tensors` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | autograd/test_node_metadata_save_for_backward.py; autograd/test_setup_context_NestedIOFunction_saved_tensors.py; distributed/pipelining/model_registry.py (+10) | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 43 | `torch.autograd.function.NestedIOFunction.set_output_grad_dtype` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 44 | `torch.autograd.grad_mode.enforce_grad_layout_policy` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 45 | `torch.autograd.grad_mode.enforce_grad_layout_policy.clone` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 46 | `torch.autograd.grad_mode.inference_mode.clone` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 47 | `torch.autograd.grad_mode.set_grad_enabled` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | dynamo/test_aot_autograd.py; dynamo/test_ctx_manager.py; dynamo/test_misc.py (+4) | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 48 | `torch.autograd.grad_mode.set_grad_enabled.clone` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | npu/test_locally_disabling_gradient_omputation.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 49 | `torch.autograd.gradcheck.GradcheckError` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | test_autograd.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 50 | `torch.autograd.gradcheck.get_numerical_jacobian_wrt_specific_input` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 51 | `torch.autograd.graph.Node.metadata` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | autograd/test_node_metadata_save_for_backward.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 52 | `torch.autograd.graph.Node.name` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | test_fx.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 53 | `torch.autograd.graph.Node.next_functions` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 54 | `torch.autograd.graph.Node.register_hook` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 55 | `torch.autograd.graph.Node.register_prehook` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 56 | `torch.autograd.graph.get_gradient_edge` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | test_autograd.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 284 | `torch.autograd.graph.queue_callback` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | test_autograd.py; test_npu.py | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 57 | `torch.autograd.graph.region_activation_memory_budget` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 58 | `torch.autograd.graph.set_override_stale_capture_stream` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 59 | `torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 60 | `torch.autograd.variable.Variable` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | autograd/test_autograd_variable_api.py; autograd/test_execution_engine.py; autograd/test_variable_execution_engine.py (+15) | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 61 | `torch.autograd.variable.VariableMeta` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 62 | `torch.autograd.variable.VariableMeta.mro` | C-不涉及DTensor(Autograd通用机制) | 否 | L4透明机制，源码无DTensor分支 | 无 | 不纳入DTensor增强，走常规autograd单卡测试 | — |
| 63 | `torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | npu/test_torch_backends.py | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 64 | `torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 65 | `torch.backends.cuda.is_ck_sdpa_available` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 66 | `torch.backends.cuda.is_flash_attention_available` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 67 | `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | test_npu.py | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 68 | `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 69 | `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | test_npu.py | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 70 | `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction_split_k` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 285 | `torch.backends.cuda.matmul.fp32_precision` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 71 | `torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 72 | `torch.backends.cuda.preferred_rocm_fa_library` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 73 | `torch.backends.mha.get_fastpath_enabled` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 74 | `torch.backends.mha.set_fastpath_enabled` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 75 | `torch.backends.miopen.immediate` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 76 | `torch.backends.mkl.is_available` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 77 | `torch.backends.nnpack.flags` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 78 | `torch.backends.nnpack.is_available` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 79 | `torch.backends.nnpack.set_flags` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 80 | `torch.backends.python_native.all_dsls` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 81 | `torch.backends.python_native.available_dsls` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 82 | `torch.backends.python_native.get_dsl_operations` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 83 | `torch.backends.python_native.operations_disabled` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 84 | `torch.backends.xeon.run_cpu.create_args` | C-不涉及DTensor(Backends全局开关) | 否 | 全局开关/查询(部分已适配NPU，如math_sdp) | 无 | 不纳入DTensor增强，走常规NPU后端开关单测 | — |
| 85 | `torch.cpu.current_device` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 86 | `torch.cpu.current_stream` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 87 | `torch.cpu.device_count` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 88 | `torch.cpu.get_capabilities` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 89 | `torch.cpu.is_available` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 90 | `torch.cpu.is_initialized` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 91 | `torch.cpu.set_device` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 92 | `torch.cpu.synchronize` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 93 | `torch.cuda.AcceleratorError` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | npu/test_public_bindings.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 94 | `torch.cuda._sanitizer.zip_arguments` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 95 | `torch.cuda._sanitizer.zip_by_key` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 96 | `torch.cuda.gds.is_available` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 97 | `torch.cuda.get_gencode_flags` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 98 | `torch.cuda.memory.MemPool.id` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | test_npu_allocator.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 99 | `torch.cuda.memory.MemPool.snapshot` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 100 | `torch.cuda.memory.MemPool.use_count` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | test_autograd.py; test_npu_allocator.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 101 | `torch.cuda.memory.get_per_process_memory_fraction` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | test_npu.py; test_npu_allocator.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 102 | `torch.cuda.memory.list_gpu_processes` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 103 | `torch.cuda.memory.memory_snapshot` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | npu/test_graph_tree.py; npu/test_npu.py; npu/test_torch_npu.py (+3) | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 104 | `torch.cuda.memory.memory_stats_as_nested_dict` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | allocator/test_pluggable_allocator_extensions.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 105 | `torch.cuda.memory.memory_summary` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | npu/test_npu.py; npu/test_torch_npu.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 106 | `torch.cuda.memory.reset_accumulated_memory_stats` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | allocator/test_throw_on_npumalloc_oom.py; test_accelerator.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 107 | `torch.cuda.memory.set_per_process_memory_fraction` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | contrib/test_transfer_to_npu.py; contrib/test_transfer_to_npu_env.py; npu/test_errcode.py (+4) | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 108 | `torch.cuda.random.get_rng_state_all` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | npu/test_npu.py; npu/test_random_sampling.py; test_npu_multinpu.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 109 | `torch.cuda.streams.Event.from_ipc_handle` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | npu/test_ipc_event.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 110 | `torch.cuda.streams.Event.ipc_handle` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | npu/test_ipc_event.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 111 | `torch.cuda.streams.Event.record` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | distributed/elastic/events/test_events_api.py; profiler/test_profiler_interface.py; test_accelerator.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 112 | `torch.cuda.streams.Event.synchronize` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | profiler/test_profiler_interface.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 113 | `torch.cuda.streams.ExternalStream` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | npu/test_stream.py; test_npu_multinpu.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 114 | `torch.cuda.streams.Stream.query` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | npu/test_torch_npu.py | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 115 | `torch.cuda.streams.Stream.synchronize` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | 无 | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 116 | `torch.cuda.streams.Stream.wait_event` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | allocator/host/test_expandable_host_allocator.py; distributed/fsdp2/test_fully_shard_comm.py; dynamo/test_ctx_manager.py (+7) | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 117 | `torch.cuda.streams.Stream.wait_stream` | C-不涉及DTensor(CPU/CUDA设备管理) | 否 | 单设备流/事件/显存管理API | _inductor/triton_experimental/test_static_launcher_integration.py; dynamo/test_ctx_manager.py; dynamo/test_stream.py (+10) | 不纳入DTensor增强，走常规单卡/设备单测 | — |
| 164 | `torch.distributed.checkpoint.StorageReader.validate_checkpoint_id` | C-不涉及DTensor(DCP存储基类) | 否 | 纯文件系统/字节流基类 | distributed/checkpoint/test_broadcasting_reader.py; distributed/checkpoint/test_checkpoint.py; distributed/checkpoint/test_StorageWriter_api.py | 不纳入DTensor增强，走常规DCP IO测试 | — |
| 165 | `torch.distributed.checkpoint.StorageWriter.validate_checkpoint_id` | C-不涉及DTensor(DCP存储基类) | 否 | 纯文件系统/字节流基类 | distributed/checkpoint/test_broadcasting_reader.py; distributed/checkpoint/test_checkpoint.py; distributed/checkpoint/test_StorageWriter_api.py | 不纳入DTensor增强，走常规DCP IO测试 | — |
| 169 | `torch.distributed.checkpoint.filesystem.FileSystem` | C-不涉及DTensor(DCP存储基类) | 否 | 纯文件系统/字节流基类 | 无 | 不纳入DTensor增强，走常规DCP IO测试 | — |
| 170 | `torch.distributed.checkpoint.filesystem.FileSystemBase` | C-不涉及DTensor(DCP存储基类) | 否 | 纯文件系统/字节流基类 | 无 | 不纳入DTensor增强，走常规DCP IO测试 | — |
| 171 | `torch.distributed.checkpoint.filesystem.SerializationFormat` | C-不涉及DTensor(DCP存储基类) | 否 | 纯文件系统/字节流基类 | distributed/checkpoint/test_write_item.py | 不纳入DTensor增强，走常规DCP IO测试 | — |
| 175 | `torch.distributed.checkpoint.planner.BytesIOWriteData` | C-不涉及DTensor(DCP存储基类) | 否 | 纯文件系统/字节流基类 | 无 | 不纳入DTensor增强，走常规DCP IO测试 | — |
| 207 | `torch.distributed.fsdp.LocalOptimStateDictConfig` | C-不涉及DTensor(FSDP1配置/策略) | 否 | FSDP1常规API(LocalStateDict与DTensor互斥) | distributed/fsdp/test_fsdp.py | 不纳入DTensor增强，走常规FSDP1测试 | — |
| 208 | `torch.distributed.fsdp.LocalStateDictConfig` | C-不涉及DTensor(FSDP1配置/策略) | 否 | FSDP1常规API(LocalStateDict与DTensor互斥) | distributed/fsdp/test_fsdp.py; distributed/test_local_state_dict_config_dist_error.py | 不纳入DTensor增强，走常规FSDP1测试 | — |
| 209 | `torch.distributed.fsdp.OptimStateDictConfig` | C-不涉及DTensor(FSDP1配置/策略) | 否 | FSDP1常规API(LocalStateDict与DTensor互斥) | distributed/fsdp/test_fsdp.py | 不纳入DTensor增强，走常规FSDP1测试 | — |
| 210 | `torch.distributed.fsdp.StateDictConfig` | C-不涉及DTensor(FSDP1配置/策略) | 否 | FSDP1常规API(LocalStateDict与DTensor互斥) | distributed/fsdp/test_fsdp.py; distributed/test_local_state_dict_config_dist_error.py | 不纳入DTensor增强，走常规FSDP1测试 | — |
| 211 | `torch.distributed.fsdp.StateDictSettings` | C-不涉及DTensor(FSDP1配置/策略) | 否 | FSDP1常规API(LocalStateDict与DTensor互斥) | distributed/fsdp/test_fsdp.py | 不纳入DTensor增强，走常规FSDP1测试 | — |
| 215 | `torch.distributed.fsdp.wrap.always_wrap_policy` | C-不涉及DTensor(FSDP1配置/策略) | 否 | FSDP1常规API(LocalStateDict与DTensor互斥) | 无 | 不纳入DTensor增强，走常规FSDP1测试 | — |
| 264 | `torch.onnx.InputObserver.num_obs` | C-不涉及DTensor(ONNX/Package) | 否 | 导出/打包工具，无DTensor语义 | 无 | 不纳入DTensor增强，走常规ONNX/Package测试 | — |
| 265 | `torch.onnx.verification.VerificationInfo.asdict` | C-不涉及DTensor(ONNX/Package) | 否 | 导出/打包工具，无DTensor语义 | 无 | 不纳入DTensor增强，走常规ONNX/Package测试 | — |
| 276 | `torch.package.analyze.find_first_use_of_broken_modules.find_first_use_of_broken_modules` | C-不涉及DTensor(ONNX/Package) | 否 | 导出/打包工具，无DTensor语义 | 无 | 不纳入DTensor增强，走常规ONNX/Package测试 | — |
| 277 | `torch.package.analyze.trace_dependencies.trace_dependencies` | C-不涉及DTensor(ONNX/Package) | 否 | 导出/打包工具，无DTensor语义 | 无 | 不纳入DTensor增强，走常规ONNX/Package测试 | — |
| 299 | `torch.distributed.pipelining.schedules.PipelineActivationLiveness` | C-不涉及DTensor(PP静态分析) | 否 | 纯调度图生命周期静态计算 | 无 | 不纳入DTensor增强，走常规PP单卡静态测试 | — |
| 300 | `torch.distributed.pipelining.schedules.PipelineActivationLiveness.get_activation_lifetime` | C-不涉及DTensor(PP静态分析) | 否 | 纯调度图生命周期静态计算 | 无 | 不纳入DTensor增强，走常规PP单卡静态测试 | — |
| 301 | `torch.distributed.pipelining.schedules.PipelineActivationLiveness.slot_for` | C-不涉及DTensor(PP静态分析) | 否 | 纯调度图生命周期静态计算 | 无 | 不纳入DTensor增强，走常规PP单卡静态测试 | — |
| 302 | `torch.distributed.pipelining.schedules.analyze_pipeline_activation_liveness` | C-不涉及DTensor(PP静态分析) | 否 | 纯调度图生命周期静态计算 | 无 | 不纳入DTensor增强，走常规PP单卡静态测试 | — |
| 118 | `torch.distributed.Backend.register_backend` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_c10d_default_backend_type.py; distributed/test_new_group_backend.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 119 | `torch.distributed.HashStore` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_distributed_c10d_api.py; distributed/test_store_api.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 120 | `torch.distributed.HashStore.__init__` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 121 | `torch.distributed.ReduceOp.RedOpType` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 122 | `torch.distributed.ReduceOp.RedOpType.name` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 286 | `torch.distributed.ReduceOp.boxed` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | test_dispatch.py; test_npu.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 123 | `torch.distributed.ReduceOp.factor` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 287 | `torch.distributed.ReduceOp.unbox` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 124 | `torch.distributed.Store.__init__` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_store_api.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 125 | `torch.distributed.Store.append` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 126 | `torch.distributed.Store.barrier` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 127 | `torch.distributed.Store.check` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 128 | `torch.distributed.Store.clone` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 129 | `torch.distributed.Store.has_extended_api` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 130 | `torch.distributed.Store.list_keys` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 131 | `torch.distributed.Store.multi_set` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 132 | `torch.distributed.Store.queue_len` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 133 | `torch.distributed.Store.queue_pop` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 134 | `torch.distributed.Store.queue_push` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 135 | `torch.distributed.Store.timeout` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_store_api.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 136 | `torch.distributed.Work.block_current_stream` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 146 | `torch.distributed.algorithms.Join` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_zero_redundancy_optimizer.py; npu/test_compile_options_cold_start.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 147 | `torch.distributed.algorithms.JoinHook` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_zero_redundancy_optimizer.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 148 | `torch.distributed.algorithms.JoinHook.main_hook` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_zero_redundancy_optimizer.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 149 | `torch.distributed.algorithms.Joinable.join_process_group` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_zero_redundancy_optimizer.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 150 | `torch.distributed.algorithms.ddp_comm_hooks.ddp_zero_hook.hook_with_zero_step` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_zero_redundancy_optimizer.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 151 | `torch.distributed.algorithms.ddp_comm_hooks.ddp_zero_hook.hook_with_zero_step_interleaved` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_zero_redundancy_optimizer.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 152 | `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.bf16_compress_hook` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 153 | `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.bf16_compress_wrapper` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_bf16_compress_wrapper.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 154 | `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.fp16_compress_wrapper` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/algorithms/ddp_comm_hooks/test_fp16_compress_wrapper.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 155 | `torch.distributed.algorithms.ddp_comm_hooks.post_localSGD_hook.post_localSGD_hook` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 156 | `torch.distributed.algorithms.ddp_comm_hooks.powerSGD_hook.PowerSGDState.__setstate__` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 157 | `torch.distributed.algorithms.ddp_comm_hooks.quantization_hooks.quantization_perchannel_hook` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 158 | `torch.distributed.algorithms.ddp_comm_hooks.quantization_hooks.quantization_pertensor_hook` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 159 | `torch.distributed.algorithms.ddp_comm_hooks.register_ddp_comm_hook` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/algorithms/ddp_comm_hooks/test_allreduce_hook.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 160 | `torch.distributed.algorithms.model_averaging.utils.average_parameters` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 161 | `torch.distributed.algorithms.model_averaging.utils.average_parameters_or_parameter_groups` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 162 | `torch.distributed.algorithms.model_averaging.utils.get_params_to_average` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 163 | `torch.distributed.autograd.is_available` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 183 | `torch.distributed.collective_utils.all_gather_object_enforce_type` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 187 | `torch.distributed.distributed_c10d._get_reconfigure_handle` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 188 | `torch.distributed.distributed_c10d._reconfigure` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 189 | `torch.distributed.distributed_c10d._supports_reconfigure` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 289 | `torch.distributed.distributed_c10d._time_estimator` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 190 | `torch.distributed.distributed_c10d.is_initialized` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | _inductor/triton_experimental/test_import_lazy_device_queries.py; contrib/test_transfer_to_npu.py; contrib/test_transfer_to_npu_env.py (+19) | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 191 | `torch.distributed.distributed_c10d.is_torchelastic_launched` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 192 | `torch.distributed.distributed_c10d.shrink_group` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 290 | `torch.distributed.elastic.events.api.NodeState` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 291 | `torch.distributed.elastic.events.record_rdzv_event` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 193 | `torch.distributed.elastic.utils.api.get_env_variable_or_raise` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 194 | `torch.distributed.elastic.utils.log_level.get_log_level` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 216 | `torch.distributed.gather_single` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 217 | `torch.distributed.get_backend_config` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 218 | `torch.distributed.get_backend_impl` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 219 | `torch.distributed.get_default_backend_for_device` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_pg_wrapper.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 220 | `torch.distributed.get_pg_count` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 221 | `torch.distributed.launch.launch` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 222 | `torch.distributed.launch.parse_args` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 224 | `torch.distributed.rendezvous.register_rendezvous_handler` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_rendezvous.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 225 | `torch.distributed.rpc.backend_registry.backend_registered` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 226 | `torch.distributed.rpc.backend_registry.register_backend` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 227 | `torch.distributed.rpc.is_available` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 303 | `torch.distributed.run.config_from_args` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 304 | `torch.distributed.run.determine_local_world_size` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 305 | `torch.distributed.run.parse_args` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/test_run.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 306 | `torch.distributed.run.parse_min_max_nnodes` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 307 | `torch.distributed.run.run_script_path` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 228 | `torch.distributed.set_timeout` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | distributed/elastic/rendezvous/test_etcd_store_api.py; distributed/test_store_api.py; sample_torch_npu_run_store.py | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 229 | `torch.distributed.split_group` | C-不涉及DTensor(传统c10d/Store/DDP/RPC/Elastic) | 否 | 常规分布式/c10d API(不涉及DTensor封装) | 无 | 不纳入DTensor增强，走常规c10d/HCCL/Elastic单测 | — |
| 1 | `torch.Event.elapsed_time` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | _inductor/test_overlap_scheduling_npu.py; distributed/test_distributed.py; distributed/test_flight_recorder.py (+9) | 不纳入DTensor增强，走常规Core基础单测 | — |
| 2 | `torch.Event.query` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | profiler/test_profiler_interface.py | 不纳入DTensor增强，走常规Core基础单测 | — |
| 3 | `torch.Event.record` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | distributed/elastic/events/test_events_api.py; profiler/test_profiler_interface.py; test_accelerator.py | 不纳入DTensor增强，走常规Core基础单测 | — |
| 4 | `torch.Event.synchronize` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | profiler/test_profiler_interface.py | 不纳入DTensor增强，走常规Core基础单测 | — |
| 5 | `torch.Event.wait` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | profiler/test_profiler_interface.py; test_accelerator.py | 不纳入DTensor增强，走常规Core基础单测 | — |
| 6 | `torch.Stream.query` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | npu/test_torch_npu.py | 不纳入DTensor增强，走常规Core基础单测 | — |
| 7 | `torch.Stream.record_event` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | dynamo/test_ctx_manager.py; jit/test_npu.py; npu/test_npu.py (+3) | 不纳入DTensor增强，走常规Core基础单测 | — |
| 8 | `torch.Stream.synchronize` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 9 | `torch.Stream.wait_event` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | allocator/host/test_expandable_host_allocator.py; distributed/fsdp2/test_fully_shard_comm.py; dynamo/test_ctx_manager.py (+7) | 不纳入DTensor增强，走常规Core基础单测 | — |
| 10 | `torch.Stream.wait_stream` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | _inductor/triton_experimental/test_static_launcher_integration.py; dynamo/test_ctx_manager.py; dynamo/test_stream.py (+10) | 不纳入DTensor增强，走常规Core基础单测 | — |
| 11 | `torch.SymFloat.conjugate` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 12 | `torch.SymFloat.hex` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 13 | `torch.TypedStorage.bfloat16` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 14 | `torch.TypedStorage.complex_float` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 15 | `torch.TypedStorage.float8_e4m3fn` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 16 | `torch.TypedStorage.float8_e4m3fnuz` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 17 | `torch.TypedStorage.float8_e5m2` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 18 | `torch.TypedStorage.float8_e5m2fnuz` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 19 | `torch.UntypedStorage.bfloat16` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 20 | `torch.UntypedStorage.byteswap` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 21 | `torch.UntypedStorage.complex_double` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 22 | `torch.UntypedStorage.float8_e4m3fn` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 23 | `torch.UntypedStorage.float8_e4m3fnuz` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 24 | `torch.UntypedStorage.float8_e5m2` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 25 | `torch.UntypedStorage.float8_e5m2fnuz` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 26 | `torch.UntypedStorage.is_shared` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 27 | `torch.UntypedStorage.is_sparse_csr` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | 无 | 不纳入DTensor增强，走常规Core基础单测 | — |
| 28 | `torch.UntypedStorage.tolist` | C-不涉及DTensor(基础运行时对象) | 否 | 单卡Event/Stream/SymFloat/Storage对象 | test_untyped_storage_tolist.py | 不纳入DTensor增强，走常规Core基础单测 | — |
