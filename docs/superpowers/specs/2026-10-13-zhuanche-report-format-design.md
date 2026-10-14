# 转测文档报告格式设计(reports/ 按正式转测文档输出)

**日期**: 2026-10-13
**作者**: brainstorming 会话
**状态**: 设计(待用户审阅)

## 1. 目标

`.pta_adapt_agent/reports/` 的产出从「单份周报」改为「每执行任务一份正式转测文档」(模板由用户提供),使 agent 的适配结果可直接作为转测材料交付测试团队。周报取消。

## 2. 约束(来自 brainstorming)

- **结构**: 每 PR 一份转测文档,去掉周报。
- **覆盖**: 所有执行任务(`task_type ∈ {ADAPT, TEST_ENABLE, BACKPORT}`)无论成败都生成一份,自验结论按实际状态填;OBSERVE/NO_ACTION 不生成。
- **填充**: agent 能拿到的一律自动填;人类字段(需求链接、需求负责人、转测人/自验人、2.3 上库代码)保留 `【填写：…】` 占位符。
- **§4.1–4.3**: 保留章节,填「不涉及」+ 原因(适配/测试启用类变更,自验为上游分布式测试套件,不产出 loss/吞吐/显存数据;功能验证见 4.4)。
- **实现路线 A**: `report_gen.py` 渲染骨架(机器字段全自动填 + 叙述槽位 `【S6-FILL：…】`),S6 按更新后的 stage 文档填槽并追加标记。

## 3. 文档结构(工具渲染的目标骨架)

以 T-001 / #193023 为例(槽位与占位符逐字示意):

```markdown
# PR 转测文档 — #193023 (T-001, ADAPT, P0)

> PTA adapt agent 生成 | 周: 2026-08-16 | 输入周报: .pta_upstream_watch/report_2026-08-16.md

| 项目 | 内容 |
| --- | --- |
| 需求链接 | 【填写：需求总览链接】 |
| 需求背景 | 【S6-FILL：一句话概述(来源: §1.1)】 |
| PR 信息 | [#193023](https://github.com/pytorch/pytorch/pull/193023) |
| 需求负责人 | 【填写】 |
| 转测人 / 自验人 | 【填写】 |
| 自验环境 | PyTorch 2.14.0.dev20260719 @ e7003ce30196；【S6-FILL：torch_npu/CANN/Ascend 设备(来源: env_check.py)】 |
| 测试范围 | 【S6-FILL：本 PR 验证套件(来源: §3.3/3.4)】 |
| 转测时间 | 2026-10-13(生成日期) |
| 自验结论 | 未执行(本轮未执行) |

## 一、需求背景
### 1.1 需求来源与背景
【S6-FILL(来源: 上游周报模块分析 + pr_notes)】
### 1.2 需求目标
①精度目标：持平基线(适配/测试启用类变更不改变数值语义)
②性能目标：持平基线
③功能目标：【S6-FILL】
### 1.3 需求验收方法及标准
【S6-FILL：验收标准 = 上游对应测试套件在 NPU 通过(见 §3 用例)】
## 二、代码修改内容及原理
### 2.1 修改文件清单
| # | 修改文件/仓库 | 修改内容概述 |
| --- | --- | --- |
【S6-FILL：git diff --stat <baseline.commit>..<branch>(来源: 分支 diff)】
### 2.2 修改原理与设计实现
【S6-FILL(来源: 上游周报分析 + S4 修复记录/failure_memory)】
### 2.3 上库代码
【填写：上库 PR 链接(push 后)】
## 三、自验用例运行方法
### 3.1 自验环境
| 组件 | 版本/commit |
| --- | --- |
| PyTorch 基线 | 2.14.0.dev20260719 @ e7003ce30196 |
| torch_npu | 【S6-FILL(来源: env_check.py)】 |
| CANN | 【S6-FILL(来源: env_check.py)】 |
| Ascend 设备 | 【S6-FILL(来源: env_check.py)】 |
### 3.2 前置步骤
【S6-FILL(来源: build_cmd.sh / adapt_pr.sh 流程)】
### 3.3 用例 1：<名称>
【S6-FILL：实际执行命令】
### 3.4 用例 2：<名称>
【S6-FILL：实际执行命令(如多层验证)】
## 四、自验通过结果和证据
### 4.1 精度对比
| 对比项 | 修改前/基线 | 修改后/本次 | 结论 |
| --- | --- | --- | --- |
| — | — | — | 不涉及(适配/测试启用类变更，不产出 loss 数据；功能验证见 4.4) |
### 4.2 性能对比
| — | — | — | 不涉及(适配/测试启用类变更，不产出吞吐数据；功能验证见 4.4) |
### 4.3 显存对比
| — | — | — | 不涉及(适配/测试启用类变更，不产出显存数据；功能验证见 4.4) |
### 4.4 功能验证
| 验证项 | 结果 | 说明/证据 |
| --- | --- | --- |
| build | apply | — |
| test/distributed/... | pass=N fail=N skip=N error=N | junit: <path>；日志: logs/... |
【S6 追加：Layer 1-4 层证据块(挂在本表下方、4.5 之前)】
### 4.5 自验结论
未执行(本轮未执行)。【S6-FILL：补充说明】
## 五、转测说明
测试范围：【S6-FILL】
遗留问题/问题单：<task notes 原文；无则「无」>
【S6 追加：BLOCKED 人工介入推荐 / RESOURCE_BLOCKED / held 标记 / baseline 失败根因 / 安全边界违规】
附件：分支 `adapt/2026-W34/193023_P0`(本地，未推送；审阅后由人工推送)；日志 `logs/build_<branch>.log`；结果 `workdirs/193023/result.json`；diff stat：【S6-FILL】
```

**渲染规则**

- 无 result.json 时 §4.4 渲染单行「| — | 本轮未执行 | — |」;build/tests 计数来自 result.json(`build` 字段、`tests.summary`)。
- 有失败测试时 §4.4 追加失败明细行(name + class)。
- notes 为空时 §5 遗留问题渲染「无」。
- 生态适配:§3.1 表行固定为 PyTorch 基线 / torch_npu / CANN / Ascend 设备(模板中 MindFormers/MindSpore 为示例,不采用)。

**状态 → 自验结论映射(表头与 §4.5 一致)**

| task status | 自验结论 |
|---|---|
| done | 自验通过 |
| failed | 自验未通过 |
| deferred | 自验未完成(已阻塞) |
| pending | 未执行(本轮未执行) |
| in_progress | 未完成(进行中) —— S6 时刻出现即违反入口门,渲染兜底 |

## 4. 文件与命名

- 文件名:`reports/report_<date>_<pr>.md`,如 `report_2026-08-16_193023.md`。
- `<date>` = state.json 的周键(工具渲染 max week,与 plan 同戳)。
- 覆盖对象:`task_type ∈ {ADAPT, TEST_ENABLE, BACKPORT}` 的全部任务(含 held / gated / failed / deferred)。OBSERVE/NO_ACTION 不生成文档。

## 5. 字段填充矩阵

| 模板字段 | 填充者 | 来源 |
|---|---|---|
| 需求链接、需求负责人、转测人/自验人、2.3 上库代码 | 人工 | `【填写：…】` 占位符 |
| PR 信息、自验环境基线行、转测时间、自验结论 | 工具 | task.pr、state.baseline、生成日期、状态映射 |
| §1.1 需求背景、§1.2 功能目标、§1.3 验收标准 | S6 | 上游周报模块分析 + pr_notes + PR 本体 |
| §2.1 修改文件清单 | S6 | `git diff --stat <baseline.commit>..<branch>` |
| §2.2 修改原理 | S6 | 周报分析 + S4 修复记录/failure_memory |
| §3.2/3.3/3.4 前置步骤与用例命令 | S6 | 实际执行的 adapt_pr.sh / run_tests.py 命令 |
| §4.4 功能验证表 | 工具 | result.json(build + tests.summary + 失败明细) |
| §4.4 层证据块 | S6 | 现有 §2.1 层证据,挂到 §4.4 表下方 |
| §5 测试范围 | S6 | 实际验证套件路径 |
| §5 遗留问题(notes 原文) | 工具 | task notes |
| §5 遗留问题(BLOCKED/RESOURCE_BLOCKED/held/baseline 失败根因) | S6 | 现有 §3.1/3.2/3.4/3.5 行为,改挂 §5 |
| §5 附件(diff stat) | S6 | 现有 §4 git 查询 |

槽位标记规范:`【S6-FILL: <字段>(来源: …)】` 为 agent 槽位——ASCII 令牌 `S6-FILL` 使全英文 stage 文档能精确引用、自查清单能 grep 自检(交接前文档中不得残留 `S6-FILL` 令牌);`【填写：…】` 为人工占位符(与用户模板一致)。两者前缀不同,人和 agent 都能区分待办。

## 6. 工具改造 `report_gen.py`

- CLI:`--state`(必填)/ `--workdir`(默认 `.pta_adapt_agent/workdirs`)/ `--out-dir`(必填,替代 `--out`;S6 先 `mkdir -p`,工具不建父目录)。
- 新 API:`render_all(state, workdir) -> dict[str, str]`(filename → 内容,仅执行任务);`render_task(state, week, task, result) -> str`(单份);`main()` 逐份写出到 `--out-dir`。
- 删除周报渲染逻辑(概览表/逐任务详情/观察列表/分支清单/结尾安全说明)。安全说明并入每份文档 §5 附件行。
- 保留 `_is_blocked` 语义?——不需要:自验结论直接由状态映射表达;BLOCKED 推荐由 S6 追加(§5)。

## 7. S6 流程改造 `output-and-report.md`

- **§3 改名「S6 — 转测文档生成」**:新调用命令(`--out-dir "$PTA_AGENT_ROOT/reports"`);逐槽位填写规则(每个槽位标注来源);标记挂载位置:
  - BLOCKED 人工介入推荐 → 该 PR 文档 §5 遗留问题
  - RESOURCE_BLOCKED → 该 PR 文档 §5 遗留问题
  - Layer 1-4 层证据 → 该 PR 文档 §4.4 表下方(§2.1 规则不变,仅换锚点)
  - held 标记 → 该 PR 文档 §5 遗留问题
  - baseline 失败根因(BASELINE_FAILED) → 本周每份文档 §5 遗留问题(逐份自含;无周报承载)
  - 安全边界违规 → 本周每份文档 §5 遗留问题 + 终端交接
- **§4 分支核对**:每个 `adapt/*` 任务分支必须出现在其任务文档 §5 附件中;无任务记录的 `baseline_upgrade` 分支仅在终端交接清单呈现;任务分支缺文档或文档缺分支 = 不一致,停并上报。
- **§5 人工交接**:文档集路径(`reports/report_<date>_*.md`)+ 分支清单与 diff stat(终端)+ 逐分支 diff 命令;唯一审批点 = 文档集 + 分支 diff。
- **§6 演练与自查清单**:演练 = fixture(2 执行任务 + 1 OBSERVE + 1 deferred)必须恰好渲染 2 份文档、OBSERVE 无文档、deferred 文档自验结论=未完成(已阻塞)且 notes 在 §5、全部模板章节与两类标记在场;自查清单第 4/6 条按新产物改写。

## 8. 测试 `test_report_gen.py`

重写为:

1. `render_all` 对 fixture 恰好产出 2 份文档(189863、190672),OBSERVE(193115)无文档;文件名 `report_2026-08-16_<pr>.md`。
2. 每份文档含全部模板章节(表头 9 行 + 一~五章 + 4.1–4.3)。
3. deferred → 表头与 §4.5 自验结论=「自验未完成(已阻塞)」,§5 含 notes「hccl init failed 3x」。
4. in_progress → 「未完成(进行中)」(渲染兜底覆盖)。
5. 人工占位符(`【填写`)与 S6 槽位(`【S6-FILL`)均在文档中出现;PR 信息为 pytorch/pytorch URL;§3.1 含基线 tag@commit。
6. `main()` 按 `--out-dir` 写出文件。

## 9. 文档与种子同步

- `README.md`:§6「周报与状态同步」、交付物描述(report_<week>.md → 转测文档集)、工具表 `report_gen.py` 描述同步。
- `SKILL.md`:S6 行输出「merged report + branches」→「per-PR 转测文档 + branches」;§5 安全段的「final report」措辞同步。
- 种子报告:用新工具从种子 `state.json` 重新生成 7 份转测文档,替换被 git 跟踪的旧周报 `.pta_adapt_agent/reports/report_2026-08-16.md`(内容可由 state 完全复现,旧文件保留在 git 历史)。

## 10. 非目标

- 不改 S1–S4 流程与工具(`task-planning.md`、`baseline-and-build.md`、`per-pr-iteration.md`、`adapt_pr.sh`、`run_tests.py`、`env_check.py`)。
- 不改上游 watch 周报格式(`distributed-upstream-watch`)。
- 不接入 benchmark/精度数据(§4.1–4.3 预留结构,将来有数据可回填)。
- 不做文档索引/汇总文件(周报取消,无替代总览)。

## 11. 风险与缓解

- **槽位漏填**:S6 自查清单要求逐槽检查;漏填的槽位在文档中显式可见(`【S6-FILL`),人工审阅可发现。
- **pr_notes 缺失**(如 #187901):S6 以周报模块分析为主源,pr_notes 为辅;缺失时不影响骨架。
- **旧周报引用残留**:`docs/superpowers/plans/2026-08-21-pta-adapt-agent.md` 等历史计划中的旧格式引用属历史记录,不回改;现行引用(README/SKILL/stage 文档)全部同步。
