# torch 2.7.1 vs 2.9.0 aclnnMm/aclnnMatmul 分发差异 —— 调查报告

> 结论日期：2026-08-29 ｜ 状态：已关账（根因实证 + workaround 验证通过）

---

## 1. 问题现象

qwen3-next 16K FSDP2 训练（`examples/fsdp2/qwen3_next/pretrain_qwen3_next_16k_fsdp2_A3.sh`，chunk_loss_size=1024），同一脚本分别在 torch 2.7.1 与 2.9.0 上训练，profiling 对比：

| | torch 2.7.1 | torch 2.9.0 |
|---|---|---|
| MatMulV2 内核 | aclnnMatmul 268 + aclnnMm 48 | aclnnMatmul 364 + aclnnMm **0** |
| MatMulV3 内核 | aclnnMatmul 123 + aclnnMm 96 | aclnnMatmul 171 + aclnnMm **0** |
| 合计 | 535 | 535 |
| 性能 | 基线 | 劣化（更多 event_wait） |

- 2.7.1：chunkloss（2D 投影）走 `aclnnMm`，backward 为 `MmBackward0 → 2×aclnnMm`；模型 body/LMHead（3D）走 `aclnnMatmul`
- 2.9.0：**全部** matmul 族调用走 `aclnnMatmul`，aclnnMm 消失，chunkloss 栈直接挂在 aclnnMatmul 上
- CANN 侧分析另指出：两版本下发数据的 format（NZ/ND）与 kernel 侧看到的输入 shape 存在差异

## 2. 结论速览（TL;DR）

1. **MindSpeed-LLM 无关**：两个版本的调用链逐点一致（535=535），无版本分支。
2. **根因 = torch 上游 commit `daff2630620`**（"[Functorch] Support Functorch for PrivateUse1 backend (#154700)"，2025-05-31，落在 v2.7.1 与 v2.9.0 之间）：functorch 的 TensorWrapper 开始向包装张量传播 `AutogradPrivateUse1` key。
3. 机制：torch_npu 在**具体 dispatch key `AutogradPrivateUse1`** 上注册了自己的 `VariableType::matmul`（两环境的包都有，默认生效）→ 命中则 matmul 整算子直发 `aclnnMatmul`。
   - 2.7.1：functorch 包装不带该 key → chunkloss（`grad_and_value` 上下文）的 matmul **绕过** torch_npu 注册 → 落到 vanilla CompositeImplicitAutograd（Blas.cpp 形状分解）→ `aten::mm` + `MmBackward0` → `aclnnMm`
   - 2.9.0：包装带该 key → 注册**在 functorch 场景也生效** → `aclnnMatmul` + `MatmulBackward0`
4. 性能劣化不是 aclnnMatmul/kernel 本身慢（body 的 391 个 aclnnMatmul 两版本都在跑），而是 chunkloss 的 144 个 2D 调用换到 aclnnMatmul host 后，CANN host 侧对同 shape 选了不同内核（V2/V3 分配翻转）并伴随更多 event_wait。
5. **Workaround（已验证）**：torch 2.9 训练环境 `export TORCH_NPU_USE_COMPATIBLE_IMPL=1`，无性能劣化。
6. **正向修复**：应用层把 chunkloss 的 2D 投影从 `F.linear` 改 `torch.mm`（一行，摆脱环境变量）；根治需向 Ascend/CANN 报 issue（证据链完整，见 §7）。

## 3. 环境与源码对应

| | torch27 环境 | torch29 环境 |
|---|---|---|
| torch | 2.7.1+cpu | 2.9.0+cpu |
| torch_npu | 2.7.1.post5 | 2.9.0.post7 |
| 对应 tag | v26.1.0-beta.1-pytorch2.7.1 | v26.2.0-beta.1-pytorch2.9.0 |
| op-plugin pin | cd39e98cb（2026-05-16） | 5045ad2a（2026-08-18） |

关键排除：两个 pin 之间 mm/matmul/bmm/linear 全部实现、OpUtils、EnvVariables、aclnn 转换层、autograd 代码生成器 **逐字节一致**（git diff 为空）→ 版本差异不来自 pta/op-plugin 源码。

## 4. 排查过程（推理链）

### 阶段一：调用链对比（MindSpeed-LLM 层 → 排除）
- trainer 无条件走 chunkloss（labels=None 反证：跳过会崩）；调用点计数 535=535
- 四个调用点映射（两版本相同）：模型 body(3D)→aclnnMatmul_V2；LMHead(3D, `qwen3_next.py:97`)→aclnnMatmul_V3；chunkloss(2D)→2.7.1 aclnnMm / 2.9 aclnnMatmul；backward 无 python 栈
- chunkloss 的 matmul 来源 = `chunkloss.py:216` `F.linear`（输入在 :212 已 reshape 为 2D）

### 阶段二：逐层源码排除
- 排除：MindSpeed 版本分支、API 入口选择（npu_linear 等）、op-plugin mm 路由变化、torch core linear/matmul/derivatives 分解变化（逐字相同）、functorch 差异（当时结论）、bf16、transfer_to_npu、autograd.Function 结构
- 弯路记录：早期单测（两环境）均显示 mm/MmBackward0，与 2.9 训练矛盾——后来确认是测试 shell 遗留 `export TORCH_NPU_USE_COMPATIBLE_IMPL=1` 所致（该变量会关闭 pta 注册使 eager 也变 MmBackward0），今日干净 shell 探针已澄清

### 阶段三：dispatcher 机制剖析（本地实证）
1. 本机 `_dispatch_dump_table('aten::matmul')`：vanilla torch 中 matmul **所有槽位（含 AutogradPrivateUse1）都是 CompositeImplicitAutograd math kernel** → `aten/src/ATen/native/LinearAlgebra.cpp:2002 _matmul_impl` 形状分解（2D→mm；3D×2D 且 should_fold→折叠 mm；≥3D×≥3D→bmm）；而 `aten::mm` 的 autograd 槽位是 VariableType（MmBackward0 来源）
2. `F.linear`（无 bias）两版本都走 `at::matmul(input, weight.t())`（Linear.cpp 无 2D 快速路径）
3. pta 的 OVERWRITE 机制：`torchnpugen/autograd/gen_variable_type.py:45-50` `OVERWRITE_API_LIST=[matmul, matmul.out, matmul_backward, matmul_double_backward]`；`:136-139` 用 `TORCH_NPU_USE_COMPATIBLE_IMPL != "1"` 门控；生成注册挂在 `torchnpugen/autograd/templates/VariableType.cpp:59` 的 **具体 key `AutogradPrivateUse1`**
4. 注册前提：op-plugin `op_plugin/config/derivatives.yaml:65-72` 有 matmul 条目（fc03aacf，2026-04-21 加入；torch_npu 侧配套开关 41374f1f8，2026-04-25）
5. 本地 `torch.library` 实证：**具体 key 注册覆盖 CompositeImplicitAutograd 的 alias 填充**；functorch 不绕过具体 key 注册（本机 2.12 行为）
6. 本地复现代码生成（沙箱：拷贝 pip torchgen + 注入 torch 2.7.1 yamls + op-plugin derivatives.yaml 过滤成 v2r7 格式，跑 `torchnpugen.autograd.gen_autograd`）：生成的 `VariableType::matmul` 体 = 标准 VariableType——记录 `MatmulBackward0`（保存 self/other）→ `AutoDispatchBelowADInplaceOrView` → `at::redispatch::matmul(ks & after_autograd_keyset)` → PrivateUse1（op-plugin）→ `EXEC_NPU_CMD(aclnnMatmul)`

### 阶段四：远程 dump + 决定性探针
**dispatch dump（两环境）**：
- `aten::matmul@AutogradPrivateUse1` = `../torch_npu/csrc/aten/VariableType_0.cpp [kernel]`（**两环境都生效**——推翻"torch27 老包无此注册"假设）
- `aten::mm@AutogradPrivateUse1` = vanilla VariableType（正常）
- 三个相关环境变量（COMPATIBLE / MM_BMM_ND_ENABLE / ALLOW_INTERNAL_FORMAT）在干净 shell 均未设置

**grad_fn 探针（干净 shell，NPUCachingAllocator 行号 :198/:204 确认环境）**：

| 探针 | torch27 | torch29 |
|---|---|---|
| eager matmul 2D / linear 2D / linear 3D | MatmulBackward0 ×3 | MatmulBackward0 ×3 |
| **grad_and_value 内层 F.linear** | **MmBackward0** | **MatmulBackward0** |

→ 2.7.1 的 functorch 会绕过具体 key 注册（落 composite→mm）；2.9 不会。

### 阶段五：定位 upstream commit
`git log v2.7.1..v2.9.0 -S "AutogradPrivateUse1"` → **`daff2630620`**：

```diff
// aten/src/ATen/functorch/TensorWrapper.cpp
-  DispatchKey::AutogradCPU, AutogradCUDA, AutogradXLA});
+  DispatchKey::AutogradCPU, AutogradCUDA, AutogradXLA,
+  DispatchKey::AutogradPrivateUse1});      // GradWrapper 传播 autograd key
// aten/src/ATen/functorch/BatchedTensorImpl.h
+  DispatchKey::PrivateUse1,                // kKeysToPropagateToWrapper 增加后端 key
```

### 阶段六：workaround 验证
torch29 训练环境 `export TORCH_NPU_USE_COMPATIBLE_IMPL=1` → **性能劣化消失**（用户实测）。

## 5. 根因机制详解

### 5.1 分发链对比

```
F.linear(2D, 无bias)
 └─ at::matmul(input, weight.t())          ← Linear.cpp，两版本相同
     ├─ 槽位 AutogradPrivateUse1：
     │   ├─ [pta 注册生效，默认] VariableType::matmul (torch_npu 生成)
     │   │    └─ MatmulBackward0 → redispatch → op-plugin matmul → aclnnMatmul
     │   └─ [COMPATIBLE=1 或未被命中] CompositeImplicitAutograd (Blas.cpp)
     │        └─ 形状分解：2D→at::mm(MmBackward0)→aclnnMm；≥3D×≥3D→bmm
     └─ functorch(grad_and_value) 上下文：
         ├─ 2.7.1：wrapper 不带 AutogradPrivateUse1 → pta 注册不可见 → composite → mm
         └─ 2.9.0（daff2630620 后）：wrapper 带该 key → pta 注册命中 → aclnnMatmul
```

其余调用点不受版本影响：
- 模型 body 的 nn.Linear：weight 是 **DTensor**（HF 代码不做 to_local）→ `__torch_dispatch__` 拦截直达后端 → 两版本都 aclnnMatmul
- LMHead（`modules.py` 先 `weight.to_local()` 转 plain tensor，`qwen3_next.py:97` 纯 eager）→ 两版本都走 pta 注册 → aclnnMatmul

### 5.2 训练算子对账（全部吻合）

| 调用点 | 2.7.1 | 2.9.0 |
|---|---|---|
| chunkloss forward 48 + backward 96 | aclnnMm：V2 48 + V3 96 | aclnnMatmul：V2 96 + V3 48（**V2:V3 整组翻转**） |
| body(DTensor) + LMHead(eager) 391 | aclnnMatmul 268 V2 + 123 V3 | 相同（shape/host 未变） |
| 合计 | 535 | 535 |

**V2/V3 翻转的意义**：同一批逻辑 shape，经 aclnnMm host 与 aclnnMatmul host 得到不同内核分配 → 证明劣化发生在 **CANN host 侧的 tiling/内核选择**（以及可能插入的 TransData 等辅助算子、event 处理），不是"matmul 内核天生慢"。matmul 族总数不变（535=535），2.9 多出的算子应在 aclnnMatmul host 插入的辅助算子里（可在 trace 中对比 chunkloss 栈前后事件清单确认）。

### 5.3 pta 侧 NZ/ND format 相关代码（CANN"format 差异"说法的落点）

- `op_plugin/ops/opapi/MmKernelNpuOpApi.cpp:44-49`：`is_nd_nz_format(self,mat2) ? aclnnMatmulWeightNz : aclnnMm`（**输入 format 直接切换 host 算子**）；matmul 同款分支在 `MatmulKernelNpuOpApi.cpp:97-102`
- `op_plugin/utils/OpUtils.cpp:119-141` `is_nd_nz_format`：weight 为 FRACTAL_NZ 且 self 非 NZ；2D×2D 或（3D×3D 且 SOC>910_9362）
- `op_plugin/utils/op_api_common.h:654` `DO_MATMUL_COMPATIBILITY`：非 base-format 输入 → SOC+dtype 检查 → WeightNz 路径 / aclop 回退 / 报错
- NZ 产生源（aclop 路径，shape 驱动）：`aclops/MmKernelNpu.cpp:306-326` 输出 format 由 `MM_BMM_ND_ENABLE`（默认 enable，`EnvVariables.cpp:292`）+ 内轴规则决定；`OpUtils.cpp:142` `is_nd_to_nz_on_fly`：内轴∈[128,65535] 或 <128 且 16 倍数→ND，否则 NZ；`aclops/BmmV2KernelNpu.cpp:92-94` fp16 输出直接 NZ
- V2/V3 选择本身在 CANN aclnn host（GetWorkspaceSize→tiling 表）内部

## 6. TORCH_NPU_USE_COMPATIBLE_IMPL 的完整作用面

| 作用点 | 位置 | =1 的效果 |
|---|---|---|
| autograd 注册（库加载时读一次） | `torchnpugen/autograd/gen_variable_type.py:136-139` + `templates/VariableType.cpp:59` | 跳过 matmul 家族在 `AutogradPrivateUse1` 的注册 → 全部回退原生分解 |
| bmm kernel 预处理 | `op_plugin/ops/opapi/BmmKernelNpuOpApi.cpp:47-50` `is_compatible_impl_enabled()` | bmm 做 broadcast 还原/stride 规整等兼容处理，避免 CANN 插多余 BroadcastTo/Transpose |
| python meta 注册 | `op_plugin/python/meta/_meta_registrations.py:132` | 跳过 `matmul_backward` meta kernel |

定位：pta 官方的"matmul 家族原生 PyTorch 兼容模式"总开关（commit 41374f1f8 "add COMPATIBLE for autograd"）。作为规避手段的局限：全局生效（连 aclnnMatmul 可能更优的 batched 场景也一并退回）、不解决 aclnnMatmul host 本身的问题、必须在启动环境设置（进程加载时读取）。

## 7. 修复建议（分层）

**应用层（推荐，立即可做）**：`mindspeed_llm/fsdp2/features/chunkloss.py:216`

```python
# 前：logits = F.linear(hidden_states, head_weight).float()
logits = torch.mm(hidden_states, head_weight.t()).float()
```

调用点天然 2D 无 bias，直接表达 mm 语义 → 两版本一致走 `aten::mm → VariableType::mm → aclnnMm` 快路径，不依赖环境变量。改后用 profiling 确认 aclnnMm（48+96）恢复。（独立优化：`qwen3_next.py:97` 的全量 lm_head 投影结果被丢弃，可直接删除。）

**上游层（根治，报 Ascend issue）**，证据链：
1. torch commit `daff2630620` 使 pta 的 `VariableType::matmul` 自 torch 2.9 起在 functorch 场景生效；
2. chunkloss 2D bf16 shape（[1024,2048]×[2048,151936] 及反向），aclnnMm host 选 V3 且快，aclnnMatmul host 选 V2 且慢（V2:V3 从 48:96 翻转为 96:48），event_wait 增多；
3. 修复方向：CANN 修 aclnnMatmul 对 2D bf16 shape 的 tiling/内核选择（对齐 aclnnMm、少插 transdata）为最优；或 pta 给直通路径加 shape 门控（2D 落回 mm）/ 修复前将 COMPATIBLE 设为默认。

## 附录 A：关键代码位置索引

| 内容 | 位置 |
|---|---|
| OVERWRITE_API_LIST + 环境门控 | pta `torchnpugen/autograd/gen_variable_type.py:45-50, 136-139` |
| 注册 key（具体 AutogradPrivateUse1） | pta `torchnpugen/autograd/templates/VariableType.cpp:59` |
| matmul derivatives 条目（注册前提） | op-plugin `op_plugin/config/derivatives.yaml:65-72` |
| 生成的 VariableType::matmul 体 | 构建产物 `torch_npu/csrc/aten/VariableType_0.cpp`（本次本地复现于 gen_sandbox/out27） |
| vanilla 形状分解 | torch `aten/src/ATen/native/LinearAlgebra.cpp:2002 _matmul_impl`；should_fold:1929 |
| functorch 关键变更 | torch `daff2630620`：`aten/src/ATen/functorch/TensorWrapper.cpp`、`BatchedTensorImpl.h` |
| op-plugin mm/matmul kernel | `op_plugin/ops/opapi/MmKernelNpuOpApi.cpp:44-49`、`MatmulKernelNpuOpApi.cpp:97-102` |
| NZ 判定/产生 | `op_plugin/utils/OpUtils.cpp:106-170`、`aclops/MmKernelNpu.cpp:306-326` |
| 环境变量注册 | pta `torch_npu/csrc/framework/interface/EnvVariables.cpp:292,299` |

## 附录 B：复现/验证脚本

**dispatch dump（两环境）**：
```python
import torch, torch_npu, os
print(torch.__version__, torch_npu.__version__)
for v in ('TORCH_NPU_USE_COMPATIBLE_IMPL','MM_BMM_ND_ENABLE','ALLOW_INTERNAL_FORMAT'):
    print(v, '=', os.environ.get(v))
for op in ('aten::matmul','aten::mm'):
    for line in torch._C._dispatch_dump_table(op).splitlines():
        k = line.split(':')[0].strip()
        if k in ('PrivateUse1','AutogradPrivateUse1'):
            print(op,'|',k,'|',line[line.find('registered at'):][:120])
```

**grad_fn 探针（定案实验）**：
```python
import torch, torch_npu
a  = torch.randn(4, 8, requires_grad=True, device='npu')
w  = torch.randn(3, 8, requires_grad=True, device='npu')
b  = torch.randn(8, 3, requires_grad=True, device='npu')
x3 = torch.randn(2, 4, 8, requires_grad=True, device='npu')
print('eager matmul 2D:', torch.matmul(a, b).grad_fn)
print('eager linear 2D:', torch.nn.functional.linear(a, w).grad_fn)
print('eager linear 3D:', torch.nn.functional.linear(x3, w).grad_fn)
from torch.func import grad_and_value
def f(x, y):
    o = torch.nn.functional.linear(x, y)
    print('  functorch inner:', o.grad_fn)
    return o.sum()
grad_and_value(f)(a, w)
# 预期：torch27 前三行 MatmulBackward0 / inner MmBackward0；torch29 四行全 MatmulBackward0
```
