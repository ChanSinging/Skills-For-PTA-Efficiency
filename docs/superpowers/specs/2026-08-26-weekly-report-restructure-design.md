# 周报层级化重构设计(按分布式模块组织)

**日期**: 2026-08-26
**作者**: brainstorming 会话
**状态**: 设计(待用户审阅)

## 1. 目标

解决周报反馈的两个问题:17 个平级编号节"分点太多,一眼看不出哪部分讲什么";缺少模块视角。重构为「总览 / 模块分析 / 跨模块结论」三段式层级结构;模块分析按分布式模块划分,每模块固定「输入:本周上游变更 → 输出:PTA 结论」因果子结构。同步修改周报本体(report_2026-08-16.md)与 distributed-upstream-watch 的格式定义,并保持 pta-adapt-agent 的解析锚点一致。

## 2. 约束(来自 brainstorming)

- **输入/输出含义**:模块内「输入」= 本周合入的上游变更(PR、语义变化、基线状态);「输出」= PTA 侧结论(影响判定、action、回植决策、验证计划、缺口标记)。
- **结构**:方案 A 三段式(H2 三大段、H3 模块、H4 输入/输出),仅列本期有变更的模块。
- **锚点契约**:每个 H2/H3 标题携带英文锚点(括号内固定字符串);agent 侧全英文 skill 文件引用英文锚点(不引入 CJK)。
- **信息零丢失**:旧 17 节内容全部映射到新位置,不删减(agent 与人工都依赖这些字段)。
- **语言规则**:周报中文;skill 规则文件英文。

## 3. 新报告骨架

```markdown
# PTA Distributed Upstream Weekly (<扫描窗口>)
## 一、总览 (Overview)
### 执行摘要 (Executive Summary)
### 基线状态 (Baseline Status)
### 扫描统计 (Scan Statistics)
## 二、模块分析 (Module Analysis)
### <模块名> (<module-anchor>)          ← 每个本期有变更的模块一节
#### 输入:本周上游变更 (Input)
#### 输出:PTA 结论 (Output)
## 三、跨模块结论 (Cross-module Conclusions)
### 测试文件缺口 (Test File Gaps)
### 最终动作 (Final Weekly Actions)
### 不同步清单 (Do-not-sync List)
### 下周观察 (Next Week Watchlist)
### 变更分类 (PR Change Classification)
```

**模块清单**(源自 `reference/path-to-module.md`,仅列本期有变更者,顺序按重要性:c10d → 测试基础设施 → DCP → DTensor → FSDP → PP → symm_mem → Elastic → RPC → 工具 → 其他):

| 模块 H3 标题 | 英文锚点 |
|--------------|----------|
| c10d / ProcessGroup | `c10d` |
| 测试基础设施 | `Test Infrastructure` |
| DCP / Checkpoint | `DCP` |
| DTensor / DeviceMesh | `DTensor` |
| FSDP / FSDP2 | `FSDP` |
| Pipeline Parallel | `PP` |
| symm_mem | `symm_mem` |
| Elastic / Rendezvous | `Elastic` |
| RPC | `RPC` |
| 其他:机械重构与噪声 | `Misc` |

**模块内部结构**(固定两 H4):

- `#### 输入:本周上游变更 (Input)`:本模块 PR 表(原 §5 行的列:优先级/PR/状态/改动文件/测试文件)+ 语义变化描述(原 §4)+ 基线内状态(exists in baseline)。
- `#### 输出:PTA 结论 (Output)`:按 PR 逐条给结论——PTA 影响(原 §9 PU1/§10 HCCL)、深挖(原 §6 P0/P1)、实现↔测试依赖(原 §7 行)、漂移判定(原 §8)、回植决策(原 §11 行)、验证计划 Layer 1-4(原 §12)、`PTA_MASTER_TEST_GAP` 标记。无变更判定的项省略,不写空节。

## 4. 旧节 → 新位置映射(信息零丢失)

| 旧节 | 新位置 |
|------|--------|
| §1 Executive Summary | 总览 / 执行摘要 |
| §2 Merged PR Statistics | 总览 / 扫描统计 |
| §3 Baseline Status | 总览 / 基线状态(**表格行原样保留**) |
| §4 Feature Evolution | 各模块 / 输入 |
| §5 Important PR Lifecycle | 各模块 / 输入(PR 表) |
| §6 P0/P1 Deep Dive | 对应模块 / 输出 |
| §7 Impl↔Test Dependency Watch | 对应模块 / 输出(依赖行) |
| §7.5 PTA 测试文件缺口 | 跨模块结论 / Test File Gaps(规则原样) |
| §8 Baseline Drift | 对应模块 / 输出(漂移行);执行摘要保留计数 |
| §9 PU1 / Backend Impact | 对应模块 / 输出 |
| §10 ProcessGroupHCCL Impact | 对应模块 / 输出(c10d 模块);无变更时执行摘要一句带过 |
| §11 Backport Decision Matrix | 对应模块 / 输出(回植行) |
| §12 Validation Plan | 对应模块 / 输出(验证计划) |
| §13 Next Week Watchlist | 跨模块结论 / Next Week Watchlist |
| §14 Do-not-sync List | 跨模块结论 / Do-not-sync List |
| §15 Noise Filtered | 模块分析 / 其他:机械重构与噪声(Misc) |
| §16 Final Weekly Actions | 跨模块结论 / Final Weekly Actions(**内容契约不变**) |
| §17 PR Change Classification | 跨模块结论 / PR Change Classification(表列不变) |

## 5. 不变量(契约冻结)

1. `torch baseline tag` 表格行格式一字不动——`pta-adapt-agent/tools/env_check.py` 以 `^\|\s*torch baseline tag\s*\|` 正则解析,与标题无关。
2. `PTA_MASTER_TEST_GAP` token 及其标记规则原样(§7.5 规则文本随节名换锚)。
3. Final Weekly Actions 三段式内容块(PTA actions / Do-not-sync / Watch next)不变——agent S1 主解析源。
4. PR Change Classification 表列(PR / Priority / Module / Key files)与 counts 行不变。
5. state.json schema 不动。
6. agent skill 文件保持全英文——引用一律用英文锚点。

## 6. 锚点替换表(agent 侧引用更新依据)

| 旧引用 | 新引用(英文锚点) |
|--------|---------------------|
| report §3(baseline table) | the report's `Baseline Status` section |
| report §4 / §5(classification/lifecycle) | the PR's module section under `Module Analysis`(Input 表存 PR 行,Output 存 action 列) |
| report §6(deep dive) | the module's `Output` subsection |
| report §7(dependency watch) | the module's `Output` dependency rows |
| report §7.5 | the report's `Test File Gaps` section |
| report §8(drift) | the module's `Output` drift rows |
| report §11(backport set) | the module's `Output` backport rows |
| report §12(validation layers) | the module's `Output` validation plan |
| report §14 | the report's `Do-not-sync List` section |
| report §16 | the report's `Final Weekly Actions` section |
| report §17 | the report's `PR Change Classification` section |

## 7. 改动面

| 文件 | 变更 |
|------|------|
| `distributed-upstream-watch/skills/validation-output-state.md` | §27 报告格式整节重写为新骨架(三段式 + 模块模板 + 模块清单 + 锚点表 + 映射说明);§6.5 等对报告节的引用改锚点 |
| `distributed-upstream-watch/skills/enrichment-and-dependency.md` | §6.5 中报告节引用(§7.5/§16/§6/§14/§17)改英文锚点 |
| `distributed-upstream-watch/SKILL.md` / `README.md` | 章节引用与结构描述更新 |
| `.pta_upstream_watch/report_2026-08-16.md` | 整体迁移到新骨架(信息零丢失) |
| `pta-adapt-agent/skills/task-planning.md` | ~21 处 §N → 英文锚点 |
| `pta-adapt-agent/skills/per-pr-iteration.md` | ~15 处 §N → 英文锚点 |
| `pta-adapt-agent/skills/output-and-report.md` | ~7 处 §N → 英文锚点 |
| `pta-adapt-agent/skills/baseline-and-build.md` | §3 → `Baseline Status` |

## 8. 验证方式

1. **迁移完整性**:迁移后周报逐项对照旧版(每个旧节至少一个检查点:8 个新分析 PR 各自出现在所属模块输入表中;§16 四条动作逐条在 Final Weekly Actions;缺口 10 PR 表在 Test File Gaps;统计数字一致)。
2. **agent 解析演练**:用迁移后周报按更新后的 task-planning.md 跑 S1 解析,确认能重建与现 plan 等价的任务行(含 4 个 held)。
3. **env_check.py 实测**:`python tools/env_check.py --report <迁移后周报>` 输出 `report_baseline_tag = 2.14.0.dev20260719`。
4. **全英文检查**:改动的 agent/watch skill 文件零 CJK。
5. **token 检查**:迁移后周报 `PTA_MASTER_TEST_GAP` 出现次数与迁移前一致(27)。

## 9. 非目标

- 不改 state.json schema、agent 工具代码(env_check.py 零改动)。
- 不改扫描流程(Stage 1-7)与缺口检测逻辑,只改呈现层。
- 不为历史周报(report_2026-08-14.md)做迁移。
- 不引入新数据字段。
