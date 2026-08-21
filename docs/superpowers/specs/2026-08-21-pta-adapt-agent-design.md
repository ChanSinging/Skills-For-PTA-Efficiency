# PTA 自主适配 Agent 设计

**日期**: 2026-08-21
**作者**: brainstorming 会话
**状态**: 设计（待用户审阅）

## 1. 目标

构建一个 agent 工具，消费 `distributed-upstream-watch` 生成的每周报告（`.pta_upstream_watch/report_*.md`），在 NPU 机器上自主完成每周的 PyTorch 分布式升级与适配工作：基线升级、Ascend pytorch fork 中的上游 PR backport/适配、torch_npu 扩展适配、测试启用/修正、构建与依赖对齐。产出：本地分支 + 验证报告，供人工审阅后推送。

## 2. 约束（来自 brainstorming）

- **全自动闭环**：agent 端到端完成当周适配工作，不暂停等待人工确认；唯一的人工门禁是最终报告 + 分支 diff 审阅（推送前）。
- **交付物**：本地分支 + 验证报告。agent 永不推送、永不创建 PR。
- **环境**：agent 与 NPU 硬件在同一台机器上。
- **适配工作面**：pytorch fork 分支、torch_npu 扩展、测试启用/修正、构建/依赖对齐——四项全覆盖。
- **技术栈**：Claude Code 技能体系（orchestrator 技能 + 子技能），复用现有 `explain-code`（torch_npu 源码分析）与 `torch_npu`（环境检查/部署）技能。
- **方案形态**：B——orchestrator 技能 + 确定性脚本工具层。AI 做判断；脚本执行长耗时确定性步骤并回报结构化结果。

## 3. 非目标

- 不做自主推送/创建 PR（刻意保留给人）。
- 不做远程调度/多机编排（agent 跑在 NPU 机器上）。
- 不替代 `distributed-upstream-watch`——上游分析仍由规则书技能负责；本 agent 只消费其产出。
- 不引入通用 agent 框架（LangGraph/CrewAI 等）；仅用 Claude Code 技能体系。
- 不改动 P0–P3 优先级模型与 PTA action 枚举。

## 4. 架构

```
┌──────────────────────────────────────────────────────────┐
│            Claude Code 会话（agent 大脑）                  │
│  pta-adapt-agent/SKILL.md（orchestrator，6 阶段）          │
│   ├─ 复用 explain-code（torch_npu 源码分析）               │
│   ├─ 复用 torch_npu（环境检查/部署指引）                   │
│   └─ 输入: distributed-upstream-watch 周报                │
├──────────────────────────────────────────────────────────┤
│  tools/ 脚本工具层（确定性执行）                           │
│  ├─ env_check.py      环境自检（CANN/HCCL/卡数）           │
│  ├─ build.sh          构建 pytorch fork + torch_npu       │
│  ├─ run_tests.py      pytest → JUnit XML + JSON 结果      │
│  ├─ adapt_pr.sh       单 PR 工作单元（分支/apply/          │
│  │                     构建/测试封装）                     │
│  └─ report_gen.py     合并各任务结果 → 报告                │
├──────────────────────────────────────────────────────────┤
│  状态与工作区                                             │
│  ├─ .pta_adapt_agent/   state.json + workdirs/ + logs/    │
│  ├─ 分支: adapt/<周>/<PR>_<优先级>                        │
│  └─ 产出: 合并报告 + 分支 diff（人工审阅后推送）            │
└──────────────────────────────────────────────────────────┘
```

### 4.1 组件职责

| 组件 | 职责 | 关键接口 |
|-----------|----------------|---------------|
| Orchestrator SKILL | 决策与修复：解析周报 → 规划 → 调度 → 失败分析 → 输出报告 | 读周报 + state.json；调用 tools/* |
| `env_check.py` | 输出环境 JSON：CANN/HCCL/torch 版本、卡数、与周报 baseline 的差异 | stdout JSON |
| `build.sh` | 构建 pytorch fork + torch_npu；输出构建日志 + 错误摘要（前约 50 行错误） | 入参：branch、增量标志；出参：exit code + 日志路径 |
| `run_tests.py` | 在 NPU 上跑 pytest；处理超时与卡占用锁；输出 JUnit XML + 结构化 JSON（每测试 pass/fail/skip + 截断 stderr） | 入参：测试列表、卡数、环境变量；出参：结果 JSON |
| `adapt_pr.sh` | 单 PR 工作单元：建分支 → apply 上游 PR（cherry-pick/patch）→ 构建 → 测试 → 汇总 | 入参：PR、action；出参：failure_report.json |
| `report_gen.py` | 将各任务验证结果合并为最终 markdown 报告 | 入参：state.json |

### 4.2 边界原则

agent 永不直接执行长耗时确定性步骤（构建、全量测试）——只调脚本、读结构化结果、改代码。脚本不做判断——只执行并如实报告。

## 5. 每周执行流程

### 5.1 阶段

```
周报 report_*.md + state.json
 └→ S1 解析: action 枚举 → 任务类型映射
 └→ S2 排序: 基线升级优先 → P0 → P1 → 测试启用（P2/P3 按需）
 └→ S3 基线就绪: env_check.py → build.sh（仅首次或基线变更周）
 └→ S4 逐任务迭代循环（每任务独立分支）:
        adapt_pr.sh → run_tests.py → 失败?
        ├─ 是 → agent 读结构化失败 → 修代码 → 重试（≤ 3 次）
        └─ 否 → 记录通过证据
 └→ S5 收口: 每任务验证报告（对齐周报 §12 Layer 1-4 分层）
 └→ S6 输出: 合并报告 + 分支 diff 清单 → 人工审阅 → 推送
```

### 5.2 action → 任务类型映射（reference/action-task-mapping.md）

| PTA action 枚举 | 任务类型 | 执行位置 |
|-----------------|-----------|-------------|
| `PTA_ADAPTATION_REQUIRED` | ADAPT（torch_npu / fork 代码） | S4 循环 |
| `TEST_ENABLEMENT_REQUIRED` | TEST_ENABLE（启用 + 修正 NPU 测试） | S4 循环 |
| `BACKPORT_CANDIDATE` / `FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER` | BACKPORT（实现 + 测试作为一个整体） | S4 循环 |
| `CANN_HCCL_DEPENDENCY_CHECK` | DEP_CHECK（版本核对任务） | S3 + 报告 |
| `MUST_FOLLOW` | FOLLOW（跟踪；基线追上后适配） | 观察清单，不执行 |
| `TESTCASE_TOO_NEW_FOR_BASELINE` | DEFER（do-not-sync，见报告 §14） | do-not-sync 清单 |
| `MONITOR_UPSTREAM` / `NO_ACTION` | OBSERVE | 观察清单，不执行 |

## 6. 状态模型

### 6.1 `state.json`

```json
{
  "weeks": {
    "2026-08-16": {
      "input_report": ".pta_upstream_watch/report_2026-08-16.md",
      "tasks": [
        {
          "id": "T-001",
          "pr": 189863,
          "action": "TEST_ENABLEMENT_REQUIRED",
          "task_type": "TEST_ENABLE",
          "priority": "P1",
          "branch": "adapt/2026-W34/189863_P1",
          "status": "pending|in_progress|done|failed|deferred",
          "attempts": 0,
          "max_attempts": 3,
          "result": { "build": "ok", "tests": {}, "evidence": "" },
          "notes": ""
        }
      ]
    }
  },
  "baseline": { "tag": "2.14.0.dev20260719", "commit": "", "last_built_at": "" },
  "known_issues": { "pattern": "action" },
  "failure_memory": [ { "pr": 189863, "pattern": "", "solution": "" } ]
}
```

### 6.2 分支策略

- 每任务独立分支：`adapt/<周>/<PR>_<优先级>`，从当周基线点切出——任务间互不干扰，失败分支可整体丢弃。
- 基线升级本身独立分支：`adapt/<周>/baseline_upgrade`；任务分支只在其构建验证通过后切出。
- 分支只留在本机，永不推送；报告附带 `git diff --stat` 与关键 diff 摘录。

### 6.3 跨周记忆

`failure_memory` 记录"失败模式 → 解决方案"对，后续周可直接引用（例如：symm_mem 谓词类 PR 已知 PTA 无后端 → 直接观察级，跳过构建）。

## 7. 失败处理与门禁

| 场景 | 处理 |
|----------|----------|
| 单任务修复尝试 > 3 次 | status=`deferred`；记录失败原因 + 剩余工作；**不阻塞其他任务**；报告标 BLOCKED + 建议 |
| 基线升级构建失败 | **本周全部任务暂停**（适配依赖新基线）；报告给出 ROOT_CAUSE 分析；人工介入 |
| P0/P1 任务失败 | 降级为报告记录；P2/P3 继续；一颗坏螺丝不拖垮整周 |
| flaky 测试失败 | 单次重跑；仍失败按真实失败处理 |
| NPU 卡占用 / 资源锁 | `run_tests.py` 检测并等待（带超时）；超时 → 报告标 RESOURCE_BLOCKED |
| 中途需要人工判断的事 | 全自动：按规则决策，不暂停；只有基线失败/安全边界留下人工标记 |

### 安全硬规则（写入 SKILL.md）

不 push。不覆盖已有分支。不改 git config。不删除他人工作。所有产物在 `.pta_adapt_agent/` 与工作区内。唯一人工审批点：最终报告 + 分支 diff。

## 8. 验证策略

- 工具层自带 pytest 单测（`tools/tests/`），脚本可独立验证。
- 空跑模式：`--dry-run` 只解析周报生成任务清单，不执行任何构建。
- 试点路径：拿真实历史周报 `report_2026-08-16.md` 跑通一期闭环（#189863 是明确的 TEST_ENABLEMENT_REQUIRED 任务）。
- 每任务验证遵循周报 §12 的 Layer 1-4 分层（mock → gloo → NCCL 参照 → NPU/HCCL）。

## 9. 交付物 / 目录布局

```
pta-adapt-agent/
├── SKILL.md                      # orchestrator 入口（6 阶段）
├── README.md
├── skills/
│   ├── task-planning.md          # S1-2: 周报解析、action→任务映射、排序
│   ├── baseline-and-build.md     # S3: 基线升级、构建、依赖对齐
│   ├── per-pr-iteration.md       # S4: 单 PR 适配循环、失败分析、修复指引
│   ├── failure-and-gate.md       # 失败处理、迭代上限、门禁、安全规则
│   └── output-and-report.md      # S5-6: 验证报告、分支整理、人工审阅说明
├── tools/
│   ├── env_check.py
│   ├── build.sh
│   ├── run_tests.py
│   ├── adapt_pr.sh
│   ├── report_gen.py
│   └── tests/                    # 工具层单测
└── reference/
    └── action-task-mapping.md    # action 枚举 → 任务类型映射（含反查）
```

运行时数据在 `.pta_adapt_agent/`（state.json、workdirs/、logs/、reports/）——与 `.pta_upstream_watch/` 并列，技能内容与运行数据分离，沿用现有约定。

## 10. 可行性评估与风险

**已验证的部分**：周报格式结构化、可机器消费（§16 actions、§6 deep dive、§12 验证计划）；9 值 action 枚举干净地映射到 6 类任务；NPU 环境已存在；两个现有技能（`explain-code`、`torch_npu`）已覆盖源码分析与环境指引。

**需要试点实测的部分**：
- pytorch fork 真实构建耗时（数小时？）与增量构建可行性——决定 S3 是每周跑还是仅在基线变更周跑。
- NPU 分布式测试时长——可能需要按任务做测试范围裁剪。
- 前 2-3 周的失败模式分布——为 `failure_memory` 提供种子数据。

**风险**：
- 任务繁重的周，长会话可能逼近上下文上限——由脚本层（结构化结果替代原始日志）、任务隔离、`state.json` 外部记忆共同缓解。
- NPU 分布式测试偶发 flaky 产生噪声——由单次重跑策略缓解。
- 无基线变更的周成本低（仅 backport/测试任务）；有基线升级的周成本占主导。
