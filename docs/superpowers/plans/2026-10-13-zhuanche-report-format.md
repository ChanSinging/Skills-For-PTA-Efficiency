# 转测文档报告格式 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `.pta_adapt_agent/reports/` 的产出从单份周报改为每执行任务一份正式转测文档（模板由用户提供），周报取消。

**Architecture:** 路线 A —— `report_gen.py` 渲染每任务骨架（机器字段全自动填 + 叙述槽位 `【S6-FILL: …】`），S6 按更新后的 `output-and-report.md` 填槽并在指定锚点插入标记（BLOCKED/RESOURCE_BLOCKED/层证据/held/baseline 失败）。格式契约留在可测试的工具里，叙述归 agent。

**Tech Stack:** Python 3（stdlib only）、pytest、bash；设计文档 `docs/superpowers/specs/2026-10-13-zhuanche-report-format-design.md`（commit c9b100d）为规格权威。

---

### Task 1: 重写 report_gen.py 为转测文档生成器（TDD）

**Files:**
- Create: `pta-adapt-agent/tools/tests/fixtures/workdirs_sample/189863/result.json`
- Rewrite: `pta-adapt-agent/tools/tests/test_report_gen.py`
- Rewrite: `pta-adapt-agent/tools/report_gen.py`

- [ ] **Step 1: 创建 fixture result.json（供 §4.4 渲染路径测试）**

Write `pta-adapt-agent/tools/tests/fixtures/workdirs_sample/189863/result.json`:

```json
{
  "task": "T-189863",
  "pr": 189863,
  "branch": "adapt/2026-W34/189863_P1",
  "action": "TEST_ENABLEMENT_REQUIRED",
  "priority": "P1",
  "status": "done",
  "build": "ok",
  "tests": {
    "tests": [
      {"name": "test_all_reduce", "class": "TestFunctionalApi", "status": "pass", "duration": 1.2, "stderr_tail": ""},
      {"name": "test_reduce_scatter", "class": "TestFunctionalApi", "status": "fail", "duration": 0.8, "stderr_tail": "AssertionError: expected 2 got 1"}
    ],
    "summary": {"pass": 1, "fail": 1, "skip": 0, "error": 0},
    "timeout": false,
    "resource_blocked": false,
    "junit": ".pta_adapt_agent/logs/junit_results.xml",
    "crash": false
  },
  "attempts": 1,
  "notes": ""
}
```

（schema 与 `adapt_pr.sh` 的 `result()` 及 `run_tests.py` 输出一致；189863 在 fixture state 中为 in_progress，190672 无 workdir —— 覆盖"有结果/无结果"两条渲染路径。）

- [ ] **Step 2: 重写测试文件（先失败）**

Rewrite `pta-adapt-agent/tools/tests/test_report_gen.py`:

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_gen

FIXTURE = Path(__file__).parent / "fixtures" / "state_sample.json"
WORKDIR = FIXTURE.parent / "workdirs_sample"
DATE = "2026-10-13"


def render():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return report_gen.render_all(state, WORKDIR, gen_date=DATE)


def test_one_doc_per_execution_task():
    docs = render()
    assert set(docs) == {"report_2026-08-16_189863.md", "report_2026-08-16_190672.md"}


def test_template_sections_present():
    for text in render().values():
        for sec in (
            "| 需求链接 |", "| 需求负责人 |", "| 转测人 / 自验人 |", "| 自验结论 |",
            "## 一、需求背景", "### 1.1", "### 1.2", "### 1.3",
            "## 二、代码修改内容及原理", "### 2.1", "### 2.2", "### 2.3",
            "## 三、自验用例运行方法", "### 3.1", "### 3.2", "### 3.3", "### 3.4",
            "## 四、自验通过结果和证据", "### 4.1", "### 4.2", "### 4.3", "### 4.4", "### 4.5",
            "## 五、转测说明",
        ):
            assert sec in text


def test_observe_task_has_no_doc():
    assert not any("193115" in name for name in render())


def test_deferred_conclusion_and_notes():
    text = render()["report_2026-08-16_190672.md"]
    assert "自验未完成(已阻塞)" in text
    assert "hccl init failed 3x" in text


def test_in_progress_conclusion():
    text = render()["report_2026-08-16_189863.md"]
    assert "未完成(进行中)" in text


def test_human_placeholders_and_s6_slots():
    text = render()["report_2026-08-16_189863.md"]
    assert "【填写：需求总览链接】" in text
    assert "【填写：上库 PR 链接(push 后)】" in text
    assert "【S6-FILL" in text
    assert "https://github.com/pytorch/pytorch/pull/189863" in text


def test_not_involved_rows():
    text = render()["report_2026-08-16_189863.md"]
    assert text.count("不涉及(") == 3


def test_baseline_in_env_tables():
    text = render()["report_2026-08-16_189863.md"]
    assert text.count("2.14.0.dev20260719 @ e7003ce") == 2


def test_functional_table_from_result():
    text = render()["report_2026-08-16_189863.md"]
    assert "pass=1 fail=1 skip=0 error=0" in text
    assert "↳ test_reduce_scatter" in text


def test_absent_result_renders_not_executed():
    text = render()["report_2026-08-16_190672.md"]
    assert "| — | 本轮未执行 | — |" in text


def test_main_writes_out_dir(tmp_path):
    report_gen.main(["--state", str(FIXTURE), "--workdir", str(WORKDIR), "--out-dir", str(tmp_path)])
    assert (tmp_path / "report_2026-08-16_189863.md").exists()
    assert (tmp_path / "report_2026-08-16_190672.md").exists()
    assert not (tmp_path / "report_2026-08-16_193115.md").exists()
```

- [ ] **Step 3: 运行测试确认失败**

Run: `cd pta-adapt-agent && python -m pytest tools/tests/test_report_gen.py -v`
Expected: FAIL — `AttributeError: module 'report_gen' has no attribute 'render_all'`（当前工具只有 `render`）。

- [ ] **Step 4: 重写 report_gen.py**

Rewrite `pta-adapt-agent/tools/report_gen.py`:

```python
#!/usr/bin/env python3
"""Render one test-handover document per execution task (ADAPT / TEST_ENABLE / BACKPORT)."""
import argparse
import json
from datetime import date
from pathlib import Path

EXECUTION_TYPES = ("ADAPT", "TEST_ENABLE", "BACKPORT")

CONCLUSION = {
    "done": "自验通过",
    "failed": "自验未通过",
    "deferred": "自验未完成(已阻塞)",
    "pending": "未执行(本轮未执行)",
    "in_progress": "未完成(进行中)",
}

NOT_INVOLVED = {
    "4.1": "不涉及(适配/测试启用类变更，不产出 loss 数据；功能验证见 4.4)",
    "4.2": "不涉及(适配/测试启用类变更，不产出吞吐数据；功能验证见 4.4)",
    "4.3": "不涉及(适配/测试启用类变更，不产出显存数据；功能验证见 4.4)",
}


def load_state(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_result(workdir, pr):
    rp = Path(workdir) / str(pr) / "result.json"
    if rp.exists():
        return json.loads(rp.read_text(encoding="utf-8"))
    return None


def _conclusion(task):
    status = task.get("status", "pending")
    return CONCLUSION.get(status, status)


def _baseline_line(state):
    b = state.get("baseline", {})
    return f"PyTorch {b.get('tag', '?')} @ {b.get('commit', '?')}"


def _env_slot():
    return "【S6-FILL: torch_npu/CANN/Ascend 设备(来源: env_check.py)】"


def _functional_rows(result):
    if not result:
        return ["| — | 本轮未执行 | — |"]
    rows = [f"| build | {result.get('build', '—')} | — |"]
    tests = result.get("tests") or {}
    summary = tests.get("summary")
    if isinstance(summary, dict):
        rows.append(
            f"| 测试套件 | pass={summary.get('pass', 0)} fail={summary.get('fail', 0)} "
            f"skip={summary.get('skip', 0)} error={summary.get('error', 0)} "
            f"| junit: {tests.get('junit') or '—'} |"
        )
    for t in tests.get("tests") or []:
        if t.get("status") in ("fail", "error"):
            rows.append(f"| ↳ {t.get('name')} | {t.get('status')} | {t.get('class') or '—'} |")
    return rows


def _log_path(branch):
    return f"logs/build_{branch.replace('/', '_')}.log" if branch else "—"


def render_task(state, week, task, result, gen_date):
    branch = task.get("branch") or ""
    notes = task.get("notes") or ""
    conclusion = _conclusion(task)
    lines = [
        f"# PR 转测文档 — #{task['pr']} ({task['id']}, {task['action']}, {task['priority']})",
        "",
        f"> PTA adapt agent 生成 | 周: {week} | 输入周报: {state['weeks'][week].get('input_report', '')}",
        "",
        "| 项目 | 内容 |",
        "| --- | --- |",
        "| 需求链接 | 【填写：需求总览链接】 |",
        "| 需求背景 | 【S6-FILL: 一句话概述(来源: 1.1)】 |",
        f"| PR 信息 | [#{task['pr']}](https://github.com/pytorch/pytorch/pull/{task['pr']}) |",
        "| 需求负责人 | 【填写】 |",
        "| 转测人 / 自验人 | 【填写】 |",
        f"| 自验环境 | {_baseline_line(state)}；{_env_slot()} |",
        "| 测试范围 | 【S6-FILL: 本 PR 验证套件(来源: 3.3/3.4)】 |",
        f"| 转测时间 | {gen_date} |",
        f"| 自验结论 | {conclusion} |",
        "",
        "## 一、需求背景",
        "### 1.1 需求来源与背景",
        "【S6-FILL: 需求来源与背景(来源: 上游周报模块分析 + pr_notes)】",
        "### 1.2 需求目标",
        "①精度目标：持平基线(适配/测试启用类变更不改变数值语义)",
        "②性能目标：持平基线",
        "③功能目标：【S6-FILL: 本任务功能目标】",
        "### 1.3 需求验收方法及标准",
        "【S6-FILL: 验收标准 = 上游对应测试套件在 NPU 通过(见 3.3/3.4 用例)】",
        "## 二、代码修改内容及原理",
        "### 2.1 修改文件清单",
        "| # | 修改文件/仓库 | 修改内容概述 |",
        "| --- | --- | --- |",
        "【S6-FILL: git diff --stat <baseline.commit>..<branch>(来源: 分支 diff)】",
        "### 2.2 修改原理与设计实现",
        "【S6-FILL: 修改原理(来源: 上游周报分析 + S4 修复记录/failure_memory)】",
        "### 2.3 上库代码",
        "【填写：上库 PR 链接(push 后)】",
        "## 三、自验用例运行方法",
        "### 3.1 自验环境",
        "| 组件 | 版本/commit |",
        "| --- | --- |",
        f"| PyTorch 基线 | {_baseline_line(state)} |",
        "| torch_npu | 【S6-FILL: 版本(来源: env_check.py)】 |",
        "| CANN | 【S6-FILL: 版本(来源: env_check.py)】 |",
        "| Ascend 设备 | 【S6-FILL: 设备型号(来源: env_check.py)】 |",
        "### 3.2 前置步骤",
        "【S6-FILL: 构建与打补丁步骤(来源: build_cmd.sh / adapt_pr.sh 流程)】",
        "### 3.3 用例 1：<名称>",
        "【S6-FILL: 实际执行命令】",
        "### 3.4 用例 2：<名称>",
        "【S6-FILL: 实际执行命令(如多层验证；无则删除本节)】",
        "## 四、自验通过结果和证据",
        "### 4.1 精度对比",
        "| 对比项 | 修改前/基线 | 修改后/本次 | 结论 |",
        "| --- | --- | --- | --- |",
        f"| — | — | — | {NOT_INVOLVED['4.1']} |",
        "### 4.2 性能对比",
        "| 对比项 | 修改前/基线 | 修改后/本次 | 结论 |",
        "| --- | --- | --- | --- |",
        f"| — | — | — | {NOT_INVOLVED['4.2']} |",
        "### 4.3 显存对比",
        "| 对比项 | 修改前/基线 | 修改后/本次 | 结论 |",
        "| --- | --- | --- | --- |",
        f"| — | — | — | {NOT_INVOLVED['4.3']} |",
        "### 4.4 功能验证",
        "| 验证项 | 结果 | 说明/证据 |",
        "| --- | --- | --- |",
        *_functional_rows(result),
        "【S6-FILL: Layer 1-4 层证据块(挂在本表下方、4.5 之前)】",
        "### 4.5 自验结论",
        f"{conclusion}。【S6-FILL: 补充说明】",
        "## 五、转测说明",
        "测试范围：【S6-FILL: 实际验证套件路径】",
        f"遗留问题/问题单：{notes or '无'}",
        "【S6-FILL: BLOCKED/RESOURCE_BLOCKED/held/baseline 失败根因/安全边界违规(按需追加)】",
        f"附件：分支 `{branch or '—'}`(本地，未推送；审阅后由人工推送)；日志 `{_log_path(branch)}`；"
        f"结果 `workdirs/{task['pr']}/result.json`；diff stat：【S6-FILL: 来源: 分支 diff】",
    ]
    return "\n".join(lines)


def render_all(state, workdir, gen_date=None):
    date_str = gen_date or date.today().isoformat()
    weeks = state.get("weeks", {})
    week = max(weeks)
    docs = {}
    for t in weeks[week]["tasks"]:
        if t.get("task_type") not in EXECUTION_TYPES:
            continue
        result = _load_result(workdir, t["pr"])
        docs[f"report_{week}_{t['pr']}.md"] = render_task(state, week, t, result, date_str)
    return docs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render one test-handover document per execution task")
    ap.add_argument("--state", required=True)
    ap.add_argument("--workdir", default=".pta_adapt_agent/workdirs")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    docs = render_all(load_state(args.state), args.workdir)
    out = Path(args.out_dir)
    for name, text in docs.items():
        (out / name).write_text(text, encoding="utf-8")
    print(f"docs written: {len(docs)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 运行测试确认通过**

Run: `cd pta-adapt-agent && python -m pytest tools/tests/test_report_gen.py -v`
Expected: 11 passed。

- [ ] **Step 6: CLI 演练（stage 文档 §6 drill 的命令形式）**

Run:

```bash
cd pta-adapt-agent
DRILL=$(mktemp -d)
python tools/report_gen.py --state tools/tests/fixtures/state_sample.json --workdir tools/tests/fixtures/workdirs_sample --out-dir "$DRILL"
ls "$DRILL"
```

Expected: 输出 `docs written: 2 -> <tmp>`；目录内恰有 `report_2026-08-16_189863.md`、`report_2026-08-16_190672.md`（无 193115）。抽查 189863 文档含 `pass=1 fail=1 skip=0 error=0` 与 `【S6-FILL` 槽位。

- [ ] **Step 7: Commit**

```bash
git add pta-adapt-agent/tools/report_gen.py pta-adapt-agent/tools/tests/test_report_gen.py pta-adapt-agent/tools/tests/fixtures/workdirs_sample/189863/result.json
git commit -m "feat(adapt-agent): report_gen 改为每执行任务一份转测文档(槽位 S6-FILL)"
```

---

### Task 2: 重写 S5-S6 stage 文档 output-and-report.md

**Files:**
- Rewrite: `pta-adapt-agent/skills/output-and-report.md`

- [ ] **Step 1: 全文替换为以下内容（英文、无 CJK；规格：设计文档 §7）**

```markdown
---
name: output-and-report
description: PTA adapt agent stages S5-S6 — per-task wrap-up validation aligned with the weekly report's Layer 1-4 (what ran per layer, result, classification), merging workdir results back into state.json, generating one test-handover document per execution task with report_gen.py (S6-FILL slots filled by the agent; BLOCKED / RESOURCE_BLOCKED / held markers and human recommendations inserted into the document's transfer-notes section), branch cleanup that lists adapt branches and diff stats but deletes nothing, and the human review handoff with reference push commands that only a human executes
---

# Output and Report (S5-S6)

S5-S6 close the weekly run. S5 wraps up every task: per-task validation evidence aligned with the weekly report's module Output validation plans (Layer 1-4), then the workdir results are merged back into `state.json`. S6 generates one test-handover document per execution task, fills the agent slots, inserts the BLOCKED recommendations and any RESOURCE_BLOCKED markers into the documents' transfer-notes sections, lists the local branches with their diff stats (deleting nothing), and hands the week to a human at the single approval point: the document set + the branch diff. If any rule below is ambiguous, stop and ask the orchestrator — never invent a result, a recommendation, or a git action.

## 1. Input

Resolve all inputs before acting. Missing input = stop, do not close the week.

1. **Adapt-agent state**: `$PTA_AGENT_ROOT/state.json` — the task records of the week (`weeks[<week>].tasks`; schema sample: `tools/tests/fixtures/state_sample.json`), the `baseline` object, `known_issues`, and `failure_memory`.
2. **Workdir results**: `$PTA_AGENT_ROOT/workdirs/<pr>/result.json` per task — written by S4 (`per-pr-iteration.md` Section 2 step 9). All runtime paths use the absolute `$PTA_AGENT_ROOT` (SKILL.md §1) — S4 wrote these files with the same root while running inside the fork clone, so S5-S6 must read them with the same absolute root, never a relative `.pta_adapt_agent`.
3. **Weekly report**: `.pta_upstream_watch/report_<date>.md` — module Output validation plans (Layer 1-4 test lists), the Baseline Status table (tag + commit; the commit is the `<baseline.commit>` diff base), and the per-PR module Input/Output rows that the Section 3.1 slot filling reads.
4. **Task plan**: `$PTA_AGENT_ROOT/plan_<week>.md` — the branch names per row (S5-S6 never modify the plan; it is consumed read-only).
5. **Tools and machine state**: `tools/report_gen.py` in the pta-adapt-agent repo; the fork clone at `$PTA_TORCH_FORK_DIR` (from `$PTA_AGENT_ROOT/build_cmd.sh`) for the branch queries of Section 4 and the file-list slots of Section 3.1.

**Entry gate**: S5 starts only when S4 handed control — `baseline.status == "BASELINE_READY"` AND no execution task record (task_type ∈ {ADAPT, TEST_ENABLE, BACKPORT}) has `status: "in_progress"` (an in_progress execution row means S4 did not finish its loop; stop and ask the orchestrator, UNKNOWN per `failure-and-gate.md` Section 7.3). The single exception: `baseline.status == "BASELINE_FAILED"` — then no S5 merge happens and S6 appends the baseline-failure paragraph per Section 3.2.

## 2. S5 — Per-Task Wrap-up and State Merge

Process the tasks of `weeks[<week>].tasks` in plan order. For each task:

### 2.1 Validation evidence (module Output validation plan, Layer 1-4)

For every execution task (ADAPT / TEST_ENABLE / BACKPORT), the validation evidence follows the module Output validation-plan layer list of the task's PR in the fixed order: **Layer 1 Python/Mock → Layer 2 CPU/Gloo → Layer 3 NCCL reference → Layer 4 NPU/HCCL**. For each layer the task actually ran, record exactly:

```text
Layer <N> (<layer name>): <test path from the module Output validation-plan layer list>
Result: <pass / fail / skip, with the counts from result.json tests.summary>
Classification: <class per per-pr-iteration.md Section 3; only when the layer failed, N/A on pass>
```

Rules:

- Never claim a layer result that is not in the evidence. A layer that did not run is not recorded (except where a rule below requires the gap note).
- Layer 1 failure (mock-level: signature, decorator, control flow, grouping) is a testcase/baseline mismatch verdict — STOP: no Layer 4 evidence may be claimed (`per-pr-iteration.md` Section 7).
- Layer 3 is the upstream/NCCL reference; an HCCL result is never an NCCL reference.
- Layer 4 (real HCCL) evidence exists only when Layers 1-3 are consistent.
- A skip is never a failure: record the skip reason as a layer gap in the task's notes.
- The verdicts must be reproducible from `result.json.tests` alone — same evidence, same verdict.

### 2.2 Merge workdir results into state.json

Load `$PTA_AGENT_ROOT/workdirs/<pr>/result.json` for the task. A missing file while the task record claims `done` or `in_progress` is a state inconsistency — stop and ask the orchestrator (UNKNOWN, `failure-and-gate.md` Section 7.3); the doc generator itself renders a missing result as a not-executed functional-verification row without failing (verified by the Section 6 drill). Write to the task record:

- `status` — the merged outcome: `done` when `result.json.status == "done"` and no failing test in `tests.summary`; `deferred` when the record is already deferred (S4 wrote it); `failed` only for a degraded P0/P1 failure record (`failure-and-gate.md` Section 3 row 3). Only the five status values of `failure-and-gate.md` Section 5 are ever written.
- `attempts` — `result.json.attempts`.
- `result` — the result.json object, extended with `validation` (the Section 2.1 evidence).
- `notes` — the finalized notes (flaky verdicts, layer gaps, deferral reasons, remaining work).

The task record in state.json is the source of the BLOCKED marker: S6 decides it from the TASK RECORD (`status == "deferred"`, or `attempts >= max_attempts` with `status != "done"`), NOT from the workdir result file. Keep the record and the result.json consistent — a deferred record with a stale result.json status is a rendering error, not a tool bug.

Never modify the plan file; never push.

## 3. S6 — Handover-Doc Generation

Run the generator (from the pta-adapt-agent repo root; create the reports directory first — `report_gen.py` writes into `--out-dir` directly and does not create it):

```bash
cd "<pta-adapt-agent>"
mkdir -p "$PTA_AGENT_ROOT/reports"
python tools/report_gen.py \
  --state "$PTA_AGENT_ROOT/state.json" \
  --workdir "$PTA_AGENT_ROOT/workdirs" \
  --out-dir "$PTA_AGENT_ROOT/reports"
```

- The tool renders ONE document per execution task (`task_type` in {ADAPT, TEST_ENABLE, BACKPORT}), named `report_<date>_<pr>.md` — `<date>` is the week key in state.json (the same stamp as the plan file, e.g. `2026-08-16`; the tool renders the max week key). Non-execution tasks (OBSERVE / DEFER / FOLLOW / DEP_CHECK) get no document.
- `--state` and `--out-dir` are required; `--workdir` defaults to `.pta_adapt_agent/workdirs` (tool fallback; S6 always passes the absolute `$PTA_AGENT_ROOT/workdirs`).
- The tool fills every machine field: the PR link, the baseline environment line, the generation date, the self-verification conclusion from the task-record `status` (done → passed; failed → not passed; deferred → not completed / blocked; pending → not executed this round; in_progress → in progress), the three not-involved comparison rows, the functional-verification table from `result.json` (build status, pass/fail/skip/error counts, failing-test rows), the task notes in the remaining-issues line, and the attachment line (branch, build log, result path).
- The tool leaves two kinds of explicit gaps, both visible in the rendered document:
  - **`S6-FILL` slots** — bracketed markers carrying the ASCII token `S6-FILL`; S6 fills every one (Section 3.1) before the handoff. The Section 6 self-check greps for the token — it must be gone from every document.
  - **human placeholders** — the requirement link, the requirement owner, the transfer person / verifier, and the upstream-PR link. These are for the human reviewer; the agent NEVER fills them.
- The documents are rendered in Chinese; this skill file is English.

### 3.1 Slot filling (S6)

Fill every `S6-FILL` slot from the records only — never invent content. Slot → source:

| Slot (document location) | Source |
|---|---|
| Header background line; Section 1.1 background; Section 1.2 functional goal; Section 1.3 acceptance | the PR's module Input/Output rows of the weekly report, plus the watch-side per-PR note `.pta_upstream_watch/pr_notes/<pr>.md` when present; the acceptance standard is the upstream test suite passing on NPU, pointing at the Section 3 use cases |
| Section 2.1 file list | `git -C "$PTA_TORCH_FORK_DIR" diff --stat <baseline.commit>..<branch>` — one row per changed file |
| Section 2.2 implementation principle | the weekly report's analysis of the PR + the task record's notes / the failure_memory fix record |
| Section 3.1 env rows (torch_npu / CANN / device) | the `env_check.py` output of this week's run; when a value is unavailable, replace the slot with a human-visible placeholder instead of guessing |
| Section 3.2 prerequisites; Sections 3.3/3.4 use cases | the commands actually executed this week (the `adapt_pr.sh` invocation with its `--tests` path; the `run_tests.py` rerun command); delete the 3.4 section when only one use case ran |
| Section 4.4 layer evidence block | the Section 2.1 evidence, inserted below the rendered functional-verification table, before the 4.5 heading |
| Section 4.5 supplementary note | the outcome summary for non-passed conclusions (deferral reason / remaining work from the notes) |
| Section 5 test scope | the layer test paths actually run this week |
| Section 5 attachment diff stat | the branch diff stat from Section 4 step 2 |

### 3.2 Marker insertion

For every task, insert the following into its document at the stated anchor — content from the records only:

- **BLOCKED recommendation** (task record `status == "deferred"`, or `attempts >= max_attempts` with `status != "done"`): below the remaining-issues line of Section 5, append the human-intervention point — the remaining-work text from the task's `notes`, extended by a matching `failure_memory` solution when one exists (`failure-and-gate.md` Section 6). When the notes are empty and no memory entry matches, append the generic report-language marker stating that manual confirmation is required — never invent technical content beyond the records.
- **RESOURCE_BLOCKED marker** (`result.json` `tests.resource_blocked == true`, `failure-and-gate.md` Section 3 row 5): append the marker with the resource reason S4 recorded (`per-pr-iteration.md` Sections 3.2/3.3) below the remaining-issues line.
- **Layer evidence** (Section 2.1): insert the evidence block below the Section 4.4 table, before the Section 4.5 heading — anchor by the headings the tool rendered.
- **Held-row marker** (never released at the plan review): append the held marker below the remaining-issues line — the missing-file list and the report-language phrase stating that human confirmation is still required before the task can execute; content from the task record's `notes` only. Released rows render normally.
- **Baseline failure** (`baseline.status == "BASELINE_FAILED"`, never recovered in S3 — no S5 merge happened): append the baseline-failure paragraph to Section 5 of EVERY document generated this week — the ROOT_CAUSE from the `failure_memory` baseline entry (`root_cause` + `log` path) and the human-intervention note (`baseline-and-build.md` Section 6). No automatic retry.
- **Safety-boundary violation** (flagged during the run): append the safety-boundary paragraph (`failure-and-gate.md` Sections 3 row 7 / 7.2) to Section 5 of every document generated this week AND to the handoff message. No further work until a human resolves it.

### 3.3 Edit boundary

Only slot filling and marker insertion are allowed on the generated documents. Never edit a tool-rendered machine field, a human placeholder, or another task's document; never add a document for a non-execution task; never invent a test path, a count, or a recommendation.

## 4. Branch Cleanup

Lists everything, deletes NOTHING. S5-S6 performs no branch deletion, no checkout, no reset — only read-only git queries. The ONLY branch deletion anywhere in the run is S4's leftover-branch cleanup of the SAME task before re-running that task's work unit (`failure-and-gate.md` Section 6 rule 2); it never happens in S5-S6.

1. **List**: `git -C "$PTA_TORCH_FORK_DIR" branch --list 'adapt/*'` — every local adapt branch.
2. **Diff stat**: for each branch, record the summary against the baseline — `git -C "$PTA_TORCH_FORK_DIR" diff --stat <baseline.commit>..<branch>` — the summary line (files changed / insertions / deletions).
3. **Cross-check**: every `adapt/*` task branch appears in its task's document attachment line; every branch listed in a document exists locally; non-task branches (e.g. `adapt/<week>/baseline_upgrade`, which has no task record) appear only in the handoff branch list. A task branch missing from its document, a document missing its branch, or a local task branch without a document is an inconsistency — stop and ask the orchestrator.
4. **Delete nothing. Push nothing.**

## 5. Human Review Handoff

The ONLY human approval point of the whole weekly run is the document set + the branch diff (`failure-and-gate.md` Section 6 rule 6). The agent never pushes, never merges, never creates a PR (rule 1). S5-S6 ends by presenting to the human:

1. The handover-doc set: `$PTA_AGENT_ROOT/reports/report_<date>_*.md` — one document per execution task, every `S6-FILL` slot filled, the human placeholders left intact.
2. The branch list with diff stats (Section 4).
3. The per-branch diff for review: `git -C "$PTA_TORCH_FORK_DIR" diff <baseline.commit>..adapt/<week>/<pr>_<priority>`.

After approval, the HUMAN executes the pushes. Reference commands — one per branch in the branch list, `<remote>` being the fork's remote the human configured:

```bash
# HUMAN-EXECUTED — review the document set and the branch diffs first; the agent never runs these.
git -C "$PTA_TORCH_FORK_DIR" push <remote> adapt/<week>/<pr>_<priority>
```

Merging and PR creation are human steps as well. The agent's deliverable for the week is the local branches plus the handover-doc set — nothing more.

## 6. Dry-run / Self-check

The dry-run of this stage IS the doc drill: run the generator against the fixture state and fixture workdir — the tool must render exactly one document per execution task and exit 0:

```bash
cd "<pta-adapt-agent>"
python tools/report_gen.py --state tools/tests/fixtures/state_sample.json --workdir tools/tests/fixtures/workdirs_sample --out-dir <any dir>
```

Verify the rendered output: exactly two documents (`189863`, `190672`) and NO document for the OBSERVE task (`193115`); every template section present; the deferred task renders the blocked conclusion with its notes carried; the in-progress task renders its conclusion; the fixture result (189863) renders the build status and the test counts with the failing-test row; the task without a workdir (190672) renders the not-executed functional-verification row; the human placeholders and the `S6-FILL` slots are present (the drill runs the tool only — the slots stay unfilled by design); the baseline tag renders in both environment tables.

Self-check checklist — every item must hold before the weekly run hands the week to a human:

1. S5 ran only after the entry gate passed (baseline READY, no in_progress execution row); on BASELINE_FAILED the Section 3.2 failure branch was used instead (Section 1).
2. Every execution task's result.json was merged into its task record — status / attempts / result / notes; validation evidence recorded per §12 Layer 1-4 with results and classifications (Section 2).
3. Layer ordering held: no Layer 4 evidence after a Layer 1 verdict; no HCCL result passed as an NCCL reference; skips recorded as gaps (Section 2.1).
4. The doc set was generated by the exact invocation with `--out-dir "$PTA_AGENT_ROOT/reports"`; exactly one document per execution task; every `S6-FILL` slot filled and no `S6-FILL` token left in any document; the human placeholders left intact; no document for non-execution tasks (Section 3).
5. Every BLOCKED row carries a recommendation from the records (notes / failure_memory); every resource-blocked result carries the RESOURCE_BLOCKED marker; every never-released held row carries the held marker (Section 3.2).
6. Branch cleanup listed every `adapt/*` branch with its diff stat and deleted NOTHING; every task branch appears in its task document; the doc set and the local branches are consistent (Section 4).
7. The human handoff names the doc set, the branch list, and the reference push commands labeled HUMAN-EXECUTED; the only approval point is the doc set + branch diff (Section 5).
8. This file contains no CJK characters (English-only skill text).
9. No machine field, human placeholder, or other task's document was edited; every slot filled from the records only (Section 3.3).

If any check fails, fix the state (or escalate per the referenced section). Only a passing S5-S6 closes the week.
```

- [ ] **Step 2: 验证无 CJK 且无旧格式残留**

Run:

```bash
grep -nP '[\x{4e00}-\x{9fff}]' pta-adapt-agent/skills/output-and-report.md; echo "cjk_rc=$?"
grep -n 'merged report\|merged weekly\|--out \|report_<date>.md\b' pta-adapt-agent/skills/output-and-report.md; echo "stale_rc=$?"
```

Expected: 第一条无输出（`cjk_rc=1`，即无匹配）；第二条无输出（`stale_rc=1`）。注意 `--out-dir` 会匹配 `--out ` 前缀吗——不会（`--out ` 带空格，`--out-dir` 后是 `-`）；若出现 `--out ` 匹配行需人工确认是否残留。

- [ ] **Step 3: 交叉核对（文档引用的工具行为一致）**

Run: `grep -c 'S6-FILL' pta-adapt-agent/skills/output-and-report.md`
Expected: ≥ 5（§3/§3.1/§5/§6 均引用该令牌）。

- [ ] **Step 4: Commit**

```bash
git add pta-adapt-agent/skills/output-and-report.md
git commit -m "feat(adapt-agent): S5-S6 改为逐任务转测文档生成(槽位填写+标记改挂 §5/§4.4)"
```

---

### Task 3: 同步 README.md 与 SKILL.md 的报告描述

**Files:**
- Modify: `pta-adapt-agent/README.md`
- Modify: `pta-adapt-agent/SKILL.md`

- [ ] **Step 1: README.md 六处替换**

替换 1（交付物总述）：

old: `` `adapt/*` 分支加一份合并验证报告,在唯一的人工审批点交给人 ``
new: `` `adapt/*` 分支加每个执行任务的转测文档,在唯一的人工审批点交给人 ``

替换 2（产出路径示例）：

old: `` `$PTA_AGENT_ROOT/reports/report_2026-08-16.md`。 ``
new: `` `$PTA_AGENT_ROOT/reports/report_2026-08-16_<pr>.md`(每个执行任务一份转测文档)。 ``

替换 3（dry-run 段）：

old: `逐 PR 适配、验证、合并报告。`
new: `逐 PR 适配、验证、转测文档生成。`

替换 4（人工把关点）：

old: `② 最终报告 + `adapt/*` 分支 diff 终审`
new: `② 转测文档集 + `adapt/*` 分支 diff 终审`

替换 5（例行周运行段）：

old: `` `$PTA_AGENT_ROOT/reports/report_<week>.md` + `adapt/*` 分支清单。终审后由人推送/建 PR。 ``
new: `` `$PTA_AGENT_ROOT/reports/report_<week>_<pr>.md` 转测文档集(每个执行任务一份)+ `adapt/*` 分支清单。终审后由人推送/建 PR。 ``

替换 6（目录结构表两行）：

old: `| `skills/output-and-report.md` | S5-S6:逐任务收尾、state 合并、合并报告、分支清单、人工交接 |`
new: `| `skills/output-and-report.md` | S5-S6:逐任务收尾、state 合并、转测文档生成(每执行任务一份)、分支清单、人工交接 |`

old: `| `tools/report_gen.py` | 合并周报生成器(任务表、BLOCKED 行、分支清单) |`
new: `| `tools/report_gen.py` | 转测文档生成器(每执行任务一份:机器字段自动填 + S6 槽位) |`

- [ ] **Step 2: SKILL.md 两处替换**

替换 1（S6 行）：

old: `| S6 | skills/output-and-report.md | report_gen.py | merged report + branches |`
new: `| S6 | skills/output-and-report.md | report_gen.py | per-PR handover docs + branches |`

替换 2（§5 安全段）：

old: `Single human approval point: final report + branch diff.`
new: `Single human approval point: the handover-doc set + branch diff.`

- [ ] **Step 3: 验证无旧描述残留**

Run:

```bash
grep -n '合并周报\|merged report\|合并验证报告\|最终报告' pta-adapt-agent/README.md pta-adapt-agent/SKILL.md; echo "rc=$?"
```

Expected: 无输出（`rc=1`）。另确认 README §6「周报与状态同步」仅描述 watch 周报的 dev→服务器同步，无 agent 报告引用（设计 §9 所列该节确认无需改动；上述 grep 覆盖全文件，§6 若有残留会被列出）。

- [ ] **Step 4: Commit**

```bash
git add pta-adapt-agent/README.md pta-adapt-agent/SKILL.md
git commit -m "docs(adapt-agent): README/SKILL 同步转测文档交付物描述"
```

---

### Task 4: 种子报告重生成（替换旧周报）

**Files:**
- Create: `.pta_adapt_agent/reports/report_2026-08-16_<pr>.md` × 7（T-001..T-007 执行任务）
- Delete: `.pta_adapt_agent/reports/report_2026-08-16.md`（旧周报；内容可由 state 复现，保留在 git 历史）

- [ ] **Step 1: 用新工具从种子 state 生成**

Run:

```bash
python pta-adapt-agent/tools/report_gen.py --state .pta_adapt_agent/state.json --workdir .pta_adapt_agent/workdirs --out-dir .pta_adapt_agent/reports
```

Expected: `docs written: 7 -> .pta_adapt_agent/reports`（T-001..T-007 为执行任务；T-008..T-013 为 OBSERVE 不生成）。

- [ ] **Step 2: 抽查生成的文档**

Run: `ls .pta_adapt_agent/reports/ && head -30 .pta_adapt_agent/reports/report_2026-08-16_193023.md`

Expected: 7 份新文档 + 旧文件 `report_2026-08-16.md` 仍在；抽查文档含表头 9 行、`## 一、需求背景` 起各章节、`【S6-FILL` 槽位（种子为工具直出，槽位按设计保留未填）、§5 遗留问题含该任务的 notes（T-001 的 held/PTA_MASTER_TEST_GAP 文本）。

- [ ] **Step 3: 删除旧周报（git rm，历史保留）**

Run: `git rm .pta_adapt_agent/reports/report_2026-08-16.md`
Expected: `rm '.pta_adapt_agent/reports/report_2026-08-16.md'`。

- [ ] **Step 4: Commit**

```bash
git add .pta_adapt_agent/reports/
git commit -m "feat(adapt-agent): 种子报告改为 7 份转测文档,移除旧周报"
```

---

### Task 5: 全量验证

**Files:** 无（只读验证）

- [ ] **Step 1: 工具单测全绿**

Run: `cd pta-adapt-agent && python -m pytest tools/tests/ -q`
Expected: 全部 passed（含新 test_report_gen.py 的 11 项与既有 env_check/run_tests 测试）。

- [ ] **Step 2: bash 工具测试**

Run: `cd pta-adapt-agent && bash tools/tests/test_adapt_pr.sh && bash tools/tests/test_build.sh`
Expected: 两个脚本以 0 退出（输出其自身断言 PASS）。

- [ ] **Step 3: stage 文档 §6 drill 复跑（与文档命令逐字一致）**

Run:

```bash
cd pta-adapt-agent
DRILL=$(mktemp -d)
python tools/report_gen.py --state tools/tests/fixtures/state_sample.json --workdir tools/tests/fixtures/workdirs_sample --out-dir "$DRILL"
ls "$DRILL"
```

Expected: 恰 2 份文档（189863、190672），无 193115。

- [ ] **Step 4: 仓库级一致性检查**

Run:

```bash
grep -rn 'report_gen' pta-adapt-agent/ --include='*.md' --include='*.sh' --include='*.py' | grep -v '.pytest_cache'
grep -n 'reports/report_' pta-adapt-agent/README.md pta-adapt-agent/skills/*.md pta-adapt-agent/SKILL.md
```

Expected: 第一条的匹配行全部属于四类——output-and-report.md 的新调用（`--out-dir`）、SKILL.md（§1 的 S6 示例行与 S6 阶段表行）、README 工具表行、tools/tests/test_report_gen.py；无 `--out `（单文件）残留。第二条列出 README 的 `report_<week>_<pr>.md` 与 stage 文档的 `report_<date>_*.md`；无 `report_<date>.md`（单文件）引用。

- [ ] **Step 5: 最终状态确认**

Run: `git status --short && git log --oneline -5`
Expected: 工作区无本次改动残留（除仓库原有未跟踪文件）；最近 5 条提交含本计划 4 个 commit。

---

## 备注（执行者须知）

- 设计文档 `docs/superpowers/specs/2026-10-13-zhuanche-report-format-design.md`（commit c9b100d）是规格权威；本计划与其冲突时以设计文档为准并停下报告。
- 语言规则：skill 规则文件（SKILL.md/skills/reference）全英文；工具输出（转测文档）中文；README 中文。
- 种子文档中保留未填的 `S6-FILL` 槽位是设计行为（工具直出、无 S6 会话）；真实周运行时 S6 必须全部填掉（stage 文档 §6 自查第 4 条）。
- `docs/superpowers/plans/2026-08-21-pta-adapt-agent.md` 等历史计划中的旧报告引用是历史记录，不回改。
