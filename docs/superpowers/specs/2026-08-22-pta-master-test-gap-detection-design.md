# PTA master 测试文件缺口检测设计

**日期**: 2026-08-22
**作者**: brainstorming 会话
**状态**: 设计(待用户审阅)

## 1. 目标

在 `distributed-upstream-watch` 周扫描中加入缺口检测:若本周报告涉及的上游 PR 改动了测试域文件(`test/` 与 `torch/testing/_internal/`),而该文件在 **PTA master(Ascend/pytorch master 分支)** 对应路径不存在,则在周报中标明,要求开发者人工 review;并在报告导入 `pta-adapt-agent` 前再次人工 review。缺口 PR 默认不进入 agent 自动执行队列,人工确认后才放行。

动机:测试文件缺失意味着 agent 的 TEST_ENABLE/BACKPORT 任务无法直接 apply patch 或运行测试(新文件回编依赖链不明),自动化风险高,必须由人先判断处理方式。

## 2. 约束(来自 brainstorming)

- **检查范围**:PR 改动文件中路径匹配 `test/` 或 `torch/testing/_internal/` 前缀的所有文件(added/modified/removed 均查——removed 文件缺失同样导致删除 patch 打不上)。
- **检查参照(双参照,2026-08-24 修订)**:演练发现 Ascend/pytorch master 实为 TorchNPU 适配器仓库——torch 本体是 pip 依赖(`requirements.txt` 钉 `torch==2.14.0.dev20260719+cpu`),**仓库里没有 `torch/` 源码目录**,`test/` 是裁剪过的 NPU 测试树。因此两类路径各有参照:`test/` 路径查 Ascend/pytorch **master 分支**(PTA 自己的测试树);`torch/testing/_internal/` 路径查**上游 pytorch baseline commit**(基线源码,patch 的落点)。经 GitHub Contents API(200=存在 / 404=缺失)。
- **报告呈现**:新增专节 + 现有表格行级标记,两者都做。
- **agent 侧硬门禁**:同时修改 `pta-adapt-agent` 的 S1 规则,带标记 PR 默认不进 S4 执行队列。
- **编号冻结**:不重排周报 § 编号(agent skill 硬引用 §3/§6/§7/§8/§12/§14/§16/§17);不改 plan 七列 schema;不新增 status/action 枚举值。
- **语言规则**:skill 文件全英文;周报中文;跨技能契约 token `PTA_MASTER_TEST_GAP` 两侧拼写一致。

## 3. 非目标

- 不检查实现文件(`torch/` 下非 testing 路径)的缺失——实现文件缺失主要由基线升级自然解决。
- 不做文件内容 diff(只查存在性;patch 上下文不匹配属于 agent S4 的 apply-mismatch 失败分类,已有规则处理)。
- 不修改 P0-P3 优先级模型、PTA action 枚举、五状态模型。
- 不为存量历史 PR(不在本周报告中的 seen_prs)补测。

## 4. 检测机制

**时机与输入**:Stage B 已逐 PR 拉取 files 列表;检测作为 enrichment 的收尾步骤(Stage 2.5)运行,输入 = 本周报告会列出的 PR 集合(本周新分析 + §16 遗留复令 + §6/§14/§17 gap-fill 进入报告的 PR)。

**过程**:

```text
对每个报告内 PR:
  test_scope_files = files 中路径以 test/ 或 torch/testing/_internal/ 开头的条目
  对每个文件(同路径跨 PR 去重,单次扫描内缓存 200/404 结果):
    test/ 路径:            GET /repos/Ascend/pytorch/contents/<path>?ref=master
    torch/testing/_internal/ 路径: GET /repos/pytorch/pytorch/contents/<path>?ref=<baseline_commit>
      200 → 存在
      404 → 缺失,记入该 PR 的 test_file_gap
      其余(403 限流/5xx/网络) → 该文件记 UNKNOWN
  PR 的 test_file_gap = 缺失文件列表;含 UNKNOWN 时整体标 unknown=true
```

**fail-safe**:API 检查失败的文件按"有缺口"处理(宁可多人工 review,不静默放行);报告中注明检查失败原因。

**成本**:仅报告内 PR 的测试域文件,同文件去重后通常每期 < 30 次 API 调用;走现有 GITHUB_TOKEN。

## 5. 数据流与持久化

- `.pta_upstream_watch/state.json` 的 `seen_prs.<pr>` 增加字段:

```json
"test_file_gap": ["test/distributed/foo.py"],
"test_file_gap_unknown": true
```

无缺口时两字段省略。`first_seen` 之后每周被报告重新列出的 PR 重查并覆盖该字段(PTA master 随 fork 推进,缺失状态会变化)。
- agent S1 的 §2.3 遗留 PR 解析本就读 `seen_prs`,标记天然可达,无需额外传递通道。

## 6. 周报呈现(validation-output-state.md §27)

1. **新增 §7.5「PTA 测试文件缺口(需人工 review)」**,置于 §7 依赖表之后(避免重编号):表格列出 PR / 缺失文件(或 UNKNOWN)/ 该 PR 是否出现在 §16;节末固定提示语:「上表 PR 导入 pta-adapt-agent 前需人工 review 确认处理方式(回编整文件/随基线升级/人工处理)」。无缺口时输出一行「本期无 PTA master 测试文件缺口」。
2. **行级标记**:§5(Important PR Lifecycle)、§7(Dependency Watch)、§14(Do-not-sync)、§16(Final Weekly Actions)、§17(PR Change Classification)中受影响行/条目追加 token `PTA_MASTER_TEST_GAP` + 中文简注。§16 条目文本必须带 token(agent 以 §16 为 S1 主解析源)。
3. **§1 Executive Summary** 增加一条缺口计数。

## 7. agent 侧门禁(pta-adapt-agent/task-planning.md)

- **S1 新规则**:候选行命中任一条件 → 行带 `held` 性质:
  - §16 条目文本含 `PTA_MASTER_TEST_GAP`,或
  - `seen_prs.<pr>.test_file_gap` 非空(遗留 PR 经 §2.3 解析时)。
- **plan 呈现**:held 行单列在「Held for human review」区(位于执行队列与非执行 watchlist 之间);七列 schema 不变,branch 照常规划。state.json 中的 status 仍为 `pending`(五状态枚举不变),held 只体现在 plan 表格单元格渲染 `pending (held)` 与 notes 中的缺失文件清单 + "PTA master test gap — human review required"。
- **放行机制**:复用现有唯一审批点——首轮 dry-run 产出 plan 后的人工确认。人工对 held 行逐条表态:放行的行由 agent 在确认后移入执行队列(更新 plan 与 state.json);不放行的保持 held 并在 S6 报告中带「需人工确认」标记。不新增 status 枚举值、不新增审批点。
- **S6 渲染**:仍 held 的任务在合并周报中输出人工确认标记(与 BLOCKED 并列的提示行)。
- task-planning.md 自检清单增补一项:held 行均带缺口依据,无 held 行漏标。

## 8. 错误处理

| 场景 | 处理 |
|------|------|
| Contents API 限流/网络失败 | 该文件记 UNKNOWN,PR 按有缺口处理;报告 §7.5 注明 |
| Ascend/pytorch 仓库不可访问 | 同上,报告头部 REPORT_STATUS 注明 PARTIAL 项 |
| PR 无测试域文件 | 不检查、不标记 |
| 缺口 PR 同时是 NO_ACTION/OBSERVE | 仅 §7.5/§17 行标记,无 agent 门禁意义(本就不进执行队列) |

## 9. 验证方式

- 用本周真实数据演练:对 report_2026-08-16 涉及的 8 个新分析 PR + §16 遗留 PR 跑一次检测,人工核对 200/404 结果与 PTA master 实际内容一致。
- agent 侧:构造含 `PTA_MASTER_TEST_GAP` 标记的样例报告,跑 S1-S2 dry-run,确认 held 行落在「Held for human review」区且不进执行队列;确认无标记报告的 plan 与现行为完全一致(回归)。
- 语言检查:改动后的 skill 文件无 CJK 字符。

## 10. 涉及文件清单

| 文件 | 变更 |
|------|------|
| `distributed-upstream-watch/skills/enrichment-and-dependency.md` | 新增 Stage 2.5 缺口检测规则(检查范围、API、UNKNOWN fail-safe) |
| `distributed-upstream-watch/skills/validation-output-state.md` | §27 报告格式:新增 §7.5 小节定义、行级标记规则、Executive Summary 缺口计数;§25 state schema 增 `test_file_gap` 字段 |
| `distributed-upstream-watch/reference/pta-action-enum.md` | 不改(action 语义不变;缺口是叠加门禁,不是新动作) |
| `pta-adapt-agent/skills/task-planning.md` | S1 held 规则、plan「Held for human review」区、放行机制、自检项 |
| `pta-adapt-agent/skills/output-and-report.md` | S6 渲染仍 held 行的「需人工确认」标记 |
| `distributed-upstream-watch/README.md` / `pta-adapt-agent/README.md` | 各加一句新能力说明 |
