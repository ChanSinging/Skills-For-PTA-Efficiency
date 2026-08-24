# PTA 自主适配 Agent

每周自主将 PyTorch distributed 上游变更适配到 NPU(Ascend)。本 skill 消费
[distributed-upstream-watch](../distributed-upstream-watch/SKILL.md) 的周报,把 PTA action 规划成任务,
升级基线、backport/适配 PR、启用测试、对齐构建与依赖版本——全部在 NPU 机器上执行。每周交付物是一组本地
`adapt/*` 分支加一份合并验证报告,在唯一的人工审批点交给人(agent 永不 push、永不创建 PR)。

## 快速开始

前置条件:

- **Claude Code**,skill 目录可用(以 `/pta-adapt-agent` 调用)。
- **NPU 机器**:已安装 CANN 且 `npu-smi info` 可见 NPU 卡;`env_check.py` 必须通过卡数/版本检查。
- **会话启动时导出 `PTA_AGENT_ROOT`** —— 运行时根目录(本仓库的 `.pta_adapt_agent/` 目录)的绝对路径,例如 `export PTA_AGENT_ROOT="$(pwd)/.pta_adapt_agent"`。所有运行时产物都在它之下,每个阶段都以绝对路径传给工具(SKILL.md §1)——S3/S4 在 fork clone 内执行,相对路径会解析到错误目录。
- **pytorch fork + torch_npu checkout** —— 每周工作的运行仓库(路径在首次构建 pilot 时持久化到 `$PTA_AGENT_ROOT/build_cmd.sh`;见 `skills/baseline-and-build.md` §4.2)。
- **`PTA_BUILD_CMD` 配方** —— `tools/build.sh` 从 `PTA_BUILD_CMD` 环境变量读取构建命令,未设置时以 `ERROR: PTA_BUILD_CMD not set` 退出(exit 1);可用的配方按机器持久化在 `$PTA_AGENT_ROOT/build_cmd.sh`(见 `skills/baseline-and-build.md` §4)。

调用每周运行:

```
"/pta-adapt-agent for week 2026-08-16"
```

周标签即报告日期戳——agent 消费 `.pta_upstream_watch/report_2026-08-16.md`,状态写入
`$PTA_AGENT_ROOT/state.json`,产出 `$PTA_AGENT_ROOT/plan_2026-08-16.md` 和
`$PTA_AGENT_ROOT/reports/report_2026-08-16.md`。

## 首次运行(Dry Run)

首次运行必须是 `--dry-run` 方式:agent 只完成 S1-S2 并打印任务计划——不构建、不测试
(SKILL.md §4)。人工确认计划后,才运行完整循环(S3-S6):基线升级/构建、逐 PR 适配、验证、合并报告。

## 目录结构

| 路径 | 用途 |
|------|------|
| `SKILL.md` | 编排器入口——使命、6 阶段流程、交叉引用、调用方式、安全边界 |
| `README.md` | 本文件——快速开始与结构说明 |
| `skills/task-planning.md` | S1-S2:解析周报 → 任务、对 state 去重、排序、产出 `plan_<week>.md` |
| `skills/baseline-and-build.md` | S3:基线判定(`BASELINE_READY`/`BASELINE_FAILED`)、环境预检、构建、DEP_CHECK |
| `skills/per-pr-iteration.md` | S4:逐 PR 工作单元循环(adapt_pr.sh)、失败分类、尝试计数、验证分层 |
| `skills/output-and-report.md` | S5-S6:逐任务收尾、state 合并、合并报告、分支清单、人工交接 |
| `skills/failure-and-gate.md` | 共享失败处理表 + 安全硬规则 + 尝试上限(全阶段) |
| `reference/action-task-mapping.md` | PTA action → 任务类型映射(S1 权威) |
| `tools/env_check.py` | 环境自检(CANN/NPU/版本) |
| `tools/build.sh` | 基线构建入口(分支 checkout、日志、错误摘要;`PTA_BUILD_CMD`) |
| `tools/adapt_pr.sh` | 单 PR 工作单元:分支 → apply → 构建 → 测试 → result.json |
| `tools/run_tests.py` | NPU pytest 运行器(JUnit XML + 结果 JSON、等卡) |
| `tools/report_gen.py` | 合并周报生成器(任务表、BLOCKED 行、分支清单) |
| `tools/tests/` | 工具单元测试 + fixture |

## 与 distributed-upstream-watch 的关系

本 skill **消费** [distributed-upstream-watch](../distributed-upstream-watch/SKILL.md) 的周报——
`.pta_upstream_watch/report_<date>.md` 是 S1-S2 的主输入,也是 S3-S6 的基线/验证权威。
它**不**替代该 skill:distributed-upstream-watch 仍负责每周上游扫描与 PTA action 分类;
适配 agent 在 NPU 机器上执行这些动作。

测试文件在 PTA fork master 缺失的 PR 会在周报中被标记 `PTA_MASTER_TEST_GAP`;S1-S2 将其挡在执行队列之外
(plan 的 "Held for human review" 区),直到人工在计划评审时放行。
