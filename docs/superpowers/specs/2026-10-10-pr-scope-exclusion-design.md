# PR 分析范围排除设计(测试类 / 非 CUDA 后端 / 文档类)

**日期**: 2026-10-10
**作者**: brainstorming 会话
**状态**: 设计(待用户审阅)

## 1. 目标

把三类 PR 从 distributed-upstream-watch 的 PR 分析筛选范围中剔除,pta-adapt-agent 的同步任务也不处理:

1. **测试类**:纯测试 PR(全部改动文件在 `test/` 或 `torch/testing/_internal/` 下);
2. **其他后端**:除 CUDA 以外的后端专属代码(ROCm/HIP、XPU、MPS、MTIA、HPU);
3. **文档类**:说明文档 PR(全部文件为 `docs/` 路径或 `*.md`/`*.rst`)。

同步修改:distributed-upstream-watch 规则文件(英文)、`.pta_upstream_watch` 的 stage 脚本、pta-adapt-agent 规则文件,并同步 `~/.claude/skills` 已安装副本。

## 2. 约束(brainstorming 决策记录)

| 决策点 | 结论 |
|---|---|
| 测试类口径 | 纯测试 PR **全剔除**,无"测试使能类豁免"(TEST_ENABLEMENT 信号仅保留在实现+测试成对的 PR 内) |
| 后端口径 | **路径模式 + PR 标签 + 内容判断**三结合;CUDA/NCCL/NVSHMEM(NVIDIA 系)保留;openreg/OOT 注册机制、Gloo/MPI/UCC 等通用后端保留 |
| 文档类口径 | **仅路径判定**(`docs/`、`*.md`、`*.rst`);.py docstring-only 改动不剔除 |
| 门禁位置 | 方案 1:扩展 §3.0 硬门为"成员资格 ∧ 范围排除"两个子句,单一权威口径 |
| 报告呈现 | 漏斗计数 + Misc 节上下文列表(与现有 path-gate 失败、未合入 PR 的处理一致) |
| 历史数据 | 不动(09-13 报告/state.json/pr_notes 保持原样,规则从下次扫描生效) |
| agent 侧 | task-planning 加显式排除规则(含 Final Weekly Actions 遗留结转引用时跳过) |

## 3. 判定规则(normative)

### 3.1 跟踪目标的新定义

§3.0 硬门改为两个子句,PR 是跟踪目标当且仅当**同时**满足:

1. **成员资格**(现有):至少 1 个改动文件在 §3.0 路径前缀下;
2. **范围**:PR 未被范围排除——即**并非全部**改动文件都属于 §3.0.1 排除类。

### 3.2 排除类定义(新增 §3.0.1)

当 PR 的**每一个**改动文件都至少属于以下一类时,该 PR 被范围排除:

- **E1 测试类**:路径以 `test/` 或 `torch/testing/_internal/` 开头;
- **E2 其他后端**:文件属非 CUDA 后端实现路径(路径模式见下),或整 PR 改动经标签+内容判断确认为非 CUDA 后端专属(适用于路径为通用路径、但全部改动仅在该后端生效的情况,如 ROCm-only 分支、hip 化);
- **E3 文档类**:路径以 `docs/` 开头,或以 `.md` / `.rst` 结尾。

**组合规则**:只要有任何 1 个文件不属于 E1∪E2∪E3(通用路径文件、CUDA 路径文件等),PR 保留在范围内。混合 PR(如实现+测试成对、通用代码+文档)一律保留。

**判定方式**:E1/E3 纯路径判定,不做内容检查;E2 为路径模式 + 标签 + 内容判断三结合——路径模式与标签由脚本做候选标记,**内容判断以扫描 AI 的判定为准**(脚本只出候选,不终裁)。

### 3.3 E2 初始判定清单(实施时对照 pytorch main 树核实补全)

路径模式(目录段/后缀/文件名 token):

```text
aten/src/ATen/hip/          aten/src/ATen/native/hip/       *.hip
aten/src/ATen/xpu/          aten/src/ATen/native/xpu/
aten/src/ATen/mps/          aten/src/ATen/native/mps/
aten/src/ATen/native/mtia/  torch/csrc/{xpu,mps,mtia}/
c10/{hip,xpu}/              torch/utils/hipify/
torch/csrc/distributed/c10d/ProcessGroupXCCL*
文件名 token: _xpu / _mps / _mtia / _rocm / _hip(注意避免 hipify 类误匹配,用路径段精确匹配)
```

标签模式(子串匹配,大小写不敏感,作为 AI 判断的提示证据):

```text
rocm / module: rocm / ciflow/rocm* / module: xpu / ciflow/xpu /
module: mps / ciflow/mps / module: mtia / module: hpu
```

内容判断原则(AI):整 PR 的全部改动是否**仅针对该非 CUDA 后端生效**(ROCm-only 分支、hip 化、后端接线等);若包含任何对通用契约/通用路径的语义改动(无论动机),不剔除。HPU 基本 out-of-tree,主要靠标签+内容判断。

### 3.4 明确保留(不剔除)

- CUDA / NCCL / NVSHMEM(NVIDIA 系)——NCCL-only PR 是"通用 ProcessGroup 契约是否变化"四问检查的主要来源;
- openreg / out-of-tree 注册机制(通用机制,与 PrivateUse1/NPU 直接相关);
- Gloo / MPI / UCC(通用/跨后端);
- `.pyi` / build-file-only PR(路径上非文档,可能是接口声明变更)。

### 3.5 执行位置与后果

- 在 **Stage C**(§5.1 路径门)执行,位于 Stage D 合入验证**之前**——被剔 PR 不做合入验证(省 API 调用,合入状态未知,报告如实标注);
- 后果与 §3.1 现有排除项一致:不跟踪、不分析、不入 `state.json` / `pr_notes` / 报告正文;仅在报告的漏斗计数与 Misc 上下文列表中出现。

## 4. 与现有规则的一致性调整

- **§3.4(测试基础设施)**:改写——测试用例/测试基础设施改动在**实现+测试成对的范围 PR 内**仍是一等信号(仍进 Stage 2.5 缺口检查、测试用例分类、验证计划);纯测试 PR 出范围(§3.0.1 E1)。"解除 skip / 使能 PrivateUse1 是功能性测试暴露事件"规则限定在范围 PR 内适用。
- **§18 P3 示例**:去掉 "docs" 与泛化的 "backend-specific optimization",改为 CUDA/NCCL 专属优化等(P3 只承接范围 PR;文档类、其他后端类已不进分析)。
- **§27 报告格式**:
  - REPORT_STATUS 生产摘要:漏斗计数序列改为 `window closed base:main → 成员资格通过 → 范围剔除(测试 N / 其他后端 N / 文档 N) → merged / 未合入剔除`;
  - Executive Summary 第 (1) 条窗口覆盖陈述:加范围剔除计数;
  - Scan Statistics 漏斗表:在"成员资格通过"与"merged"之间加范围剔除子计数行(三分类);
  - Misc 模块描述:上下文列表增加"范围剔除"名单(同现有 path-gate 失败、未合入移除);
  - PR Change Classification:分类表覆盖范围改为"本期全部范围 PR";计数口径更新——test-only / docs-only 不再出现(已出范围),类别收敛为 纯原生 / 二者兼有(接口声明类保留);
  - Baseline Status 表 scan method 行:Stage C 描述更新为"路径门 + 范围排除"。
- **`reference/path-to-module.md`**:变更类型分类表加注——test-only / docs-only / 其他后端-only 的 PR 已被 §3.0.1 范围排除,不进入本表;`docs/... only` 行仅剩 `.pyi`/build-only 可达。

## 5. 文件改动清单

### 5.1 distributed-upstream-watch(英文规则文件)

| 文件 | 改动 |
|---|---|
| `skills/scope-and-discovery.md` | §3.0 加第二子句;新增 §3.0.1(排除类定义、E2 清单、组合规则、判定方式);§3.1 加三条排除条目(引用 §3.0.1);§3.4 改写;§5.1 Stage C 更新为"成员资格 ∧ 范围排除" |
| `skills/validation-output-state.md` | §27 上述五处(REPORT_STATUS / Executive Summary / Scan Statistics 漏斗 / Misc / PR Change Classification / scan method) |
| `skills/priority-and-action.md` | §18 P3 示例更新 |
| `reference/path-to-module.md` | 分类表加注 |
| `SKILL.md` | §0 使命或 §4 横切约定加一句范围排除说明 |
| `README.md`(中文) | 关键概念新增"范围排除(§3.0.1)"小节;监控范围相关描述同步 |

### 5.2 .pta_upstream_watch 脚本

| 文件 | 改动 |
|---|---|
| `stage_bc_pathgate.py` | 加 E1/E3 路径判定与 E2 路径模式判定;逐 PR 输出剔除类别与名单;汇总打印"成员资格通过 N → 范围剔除 M(测试 x/后端 y/文档 z)";剔除名单写入输出 JSON 供报告漏斗与 Misc 列表使用。标签/内容判断不做进脚本(AI 侧终裁) |

### 5.3 pta-adapt-agent

| 文件 | 改动 |
|---|---|
| `skills/task-planning.md` | §2.4 Exclusions 增加一条:范围排除类 PR(纯测试 / 非 CUDA 后端 / 文档类,按 watch §3.0.1)永不建任务——即使 Final Weekly Actions 遗留结转引用了该类 PR,也跳过并在 plan header 记 skip note;§6 自检清单加对应一项 |

## 6. 生效、历史与同步

- 规则从**下一次扫描**生效;09-13 报告、state.json、pr_notes 一律不动;
- 改完后同步 `~/.claude/skills/distributed-upstream-watch` 已安装副本(pta-adapt-agent 未安装,仅仓库内更新);
- 本 spec 与实施改动按仓库惯例提交。

## 7. 验证方案

1. **离线复算**:用已存的 `tmp_pathgate_2026-09-13.json`(含全部枚举 PR 的 `all_files` 与标签)跑新排除逻辑,预期:
   - 窗口内剔除 **#196225**(仅 `common_distributed.py`,E1)、**#196786**(test + `_internal/distributed/`,E1)、**#196409**(3 个 test 文件 E1 + `module: rocm` 标签 E2);
   - 其余 18 个窗口内 PR 全部保留;特别确认 #196563 / #189623 / #196159(纯注解 .py)保留(仅路径判定)、#196003 / #194279(symm_mem CUDA/NVSHMEM)保留、#180742(openreg 测试+autograd 实现)保留;
   - 与 `report_2026-09-13.md` 变更分类节对照:"纯测试 3 个"应恰好等于被剔集合,无 P0/P1 被剔,无误剔;
   - 未合入的 8 个 path-gate 通过项一并复算(其中若有纯测试类,同样计入剔除集——漏斗中"未合入剔除"计数相应减少)。
2. **规则一致性自查**:英文规则文件不出现 CJK(仓库惯例);§3.0/§3.1/§3.4/§5.1 与 §27 描述互不矛盾;task-planning §2.4/§6 与 §3.0.1 引用一致。
3. **同步后自查**:`~/.claude/skills` 副本与仓库一致。

## 8. 非目标

- 不做 .py docstring/注释-only 改动的剔除(文档类仅路径判定);
- 不做历史数据清理或已发布报告修订;
- 脚本不做内容判断(AI 终裁);
- 不改动 P0-P3 模型、四问检查、Stage 2.5 缺口机制、深度分析触发条件本体。

## 9. 风险与缓解

| 风险 | 缓解 |
|---|---|
| E2 内容判断误剔(把通用契约改动当后端专属) | 组合规则兜底:任何通用路径文件保留;Misc 上下文列表可审计;内容判断原则写明"含通用契约改动即保留" |
| 误剔高价值测试使能信号(如 PrivateUse1 使能) | 已确认口径:TEST_ENABLEMENT 信号仅保留在实现+测试成对 PR 内(用户决策);规则从下次扫描生效,首期报告可人工抽查剔除名单 |
| 脚本与 AI 判定不一致 | 脚本输出仅为候选,报告口径以 AI 终裁为准;复算验证步骤覆盖 |
| §3.4 改写引入矛盾 | 验证方案第 2 条做规则一致性自查 |
