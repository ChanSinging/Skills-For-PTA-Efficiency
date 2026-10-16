#!/usr/bin/env python3
"""Render the week's report folder: the weekly summary report plus one test-handover
document per execution task (ADAPT / TEST_ENABLE / BACKPORT), under <out-dir>/<week>/."""
import argparse
import json
from datetime import date
from pathlib import Path

EXECUTION_TYPES = ("ADAPT", "TEST_ENABLE", "BACKPORT")

# Execution tasks carry the structured PR test-porting & verification summary as their
# notes (template: skills/output-and-report.md Section 2.2); watch tasks keep a one-line
# 备注. Both render as their own markdown block, never inline.
SUMMARY_HEADING = "**PR 测试移植与验证小结**"


def _notes_lines(task_type, notes):
    if task_type in EXECUTION_TYPES:
        return [SUMMARY_HEADING, "", notes]
    return [f"备注: {notes}"]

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


def _week(state):
    weeks = state.get("weeks", {})
    return max(weeks) if weeks else "UNKNOWN"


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


# --- weekly summary report (report_<week>.md, machine-rendered only) ---

def _task_row(task, result):
    status = result.get("status", "pending") if result else task.get("status", "pending")
    return f"| {task['id']} | #{task['pr']} | {task['priority']} | {task['task_type']} | {status} | {task['attempts']}/{task['max_attempts']} |"


def _is_blocked(task):
    # BLOCKED is decided from the TASK record in state.json (updated by S5),
    # not from the workdir result file.
    return task.get("status") == "deferred" or (task["attempts"] >= task["max_attempts"] and task.get("status") != "done")


def render_week(week, input_report, tasks, results):
    lines = ["# PTA 自主适配周报（agent 生成）", ""]
    lines.append(f"> 输入周报: {input_report}")
    lines.append("")
    lines.append(f"## 本周任务概览（{week}）")
    lines.append("| 任务 | PR | 优先级 | 类型 | 状态 | 尝试 |")
    lines.append("|------|----|--------|------|------|------|")
    for t in tasks:
        lines.append(_task_row(t, results.get(t["pr"])))
    lines.append("")
    lines.append("## 详细结果")
    for t in tasks:
        lines.append(f"### {t['id']} — #{t['pr']} {t['action']}（{t['priority']}）")
        lines.append("")
        r = results.get(t["pr"])
        if not r:
            lines.append("状态: pending（本轮未执行）")
        else:
            lines.append(f"状态: {r.get('status')} | build: {r.get('build')}")
            branch = r.get("branch", t.get("branch")) or ""
            if branch:
                lines.append(f"分支: `{branch}`")
            else:
                lines.append("分支: —（验证类任务，无需提交代码）")
            tests = r.get("tests") or {}
            if isinstance(tests, dict) and "summary" in tests:
                s = tests["summary"]
                lines.append(f"测试: pass={s.get('pass')} fail={s.get('fail')} skip={s.get('skip')} error={s.get('error')}")
        if _is_blocked(t):
            lines.append("**BLOCKED**: 达到迭代上限，建议人工介入。")
        if t.get("notes"):
            lines.append("")
            lines.extend(_notes_lines(t.get("task_type", ""), t["notes"]))
        lines.append("")
    lines.append("## 观察与 do-not-sync")
    for t in tasks:
        if t["task_type"] in ("OBSERVE", "DEFER", "FOLLOW"):
            lines.append(f"- #{t['pr']} [{t['task_type']}] {t['action']}")
    lines.append("")
    lines.append("## 分支清单")
    for t in tasks:
        if t.get("branch"):
            lines.append(f"- `{t['branch']}` — 本地，未推送；审阅后由人工推送")
    lines.append("")
    lines.append("> 安全规则: agent 不 push。以上分支与报告审阅通过后，由人工完成推送/合入。")
    return "\n".join(lines)


# --- per-task test-handover document (report_<week>_<pr>.md) ---

def render_task(state, week, task, result, gen_date):
    # The result is the unit's own record of what ran; the task record is the
    # fallback for tasks without a result. Empty branch = verify-handling task
    # (single test run, no code committed).
    branch = ((result.get("branch") if result is not None else task.get("branch")) or "")
    notes = task.get("notes") or ""
    conclusion = _conclusion(task)
    if branch:
        file_list_slot = "【S6-FILL: git diff --stat <baseline.commit>..<branch>(来源: 分支 diff)】"
        attachment = (
            f"附件：分支 `{branch}`(本地，未推送；审阅后由人工推送)；日志 `{_log_path(branch)}`；"
            f"结果 `workdirs/{task['pr']}/result.json`；diff stat：【S6-FILL: 来源: 分支 diff】"
        )
    else:
        file_list_slot = "【S6-FILL: 无代码变更(验证类任务)；如临时套用了上游测试补丁，列出来源 PR 的测试文件(来源: PR diff)】"
        attachment = (
            f"附件：无代码变更（验证类任务，无需提交代码）；日志 `—`；"
            f"结果 `workdirs/{task['pr']}/result.json`"
        )
    lines = [
        f"# PR 转测文档 — #{task['pr']} ({task['id']}, {task['task_type']}, {task['priority']})",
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
        file_list_slot,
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
    ]
    if notes:
        lines.append("")
        lines.extend(_notes_lines(task["task_type"], notes))
        lines.append("")
    else:
        # An execution task without notes is a state inconsistency (S5 must author
        # them, template in output-and-report.md Section 2.2); still render the
        # summary heading with a visible placeholder instead of the legacy label.
        lines.append("")
        lines.extend(_notes_lines(task["task_type"], "【处理结论】\n- （未记录小结——状态不一致，请人工确认）"))
        lines.append("")
    lines.extend([
        "【S6-FILL: BLOCKED/RESOURCE_BLOCKED/held/baseline 失败根因/安全边界违规(按需追加)】",
        attachment,
    ])
    return "\n".join(lines)


def render_all(state, workdir, gen_date=None):
    """Return {filename: text} for the week folder: report_<week>.md (weekly summary)
    plus one document per execution task."""
    date_str = gen_date or date.today().isoformat()
    weeks = state.get("weeks", {})
    week = max(weeks) if weeks else "UNKNOWN"
    week_state = weeks.get(week, {})
    tasks = week_state.get("tasks", [])
    results = {t["pr"]: _load_result(workdir, t["pr"]) for t in tasks}
    docs = {f"report_{week}.md": render_week(week, week_state.get("input_report", ""), tasks, results)}
    for t in tasks:
        if t.get("task_type") not in EXECUTION_TYPES:
            continue
        docs[f"report_{week}_{t['pr']}.md"] = render_task(state, week, t, results[t["pr"]], date_str)
    return docs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render the week's report folder (weekly summary report + one test-handover document per execution task)")
    ap.add_argument("--state", required=True)
    ap.add_argument("--workdir", default=".pta_adapt_agent/workdirs")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    state = load_state(args.state)
    docs = render_all(state, args.workdir)
    out = Path(args.out_dir) / _week(state)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in docs.items():
        (out / name).write_text(text, encoding="utf-8")
    print(f"docs written: {len(docs)} -> {out}")


if __name__ == "__main__":
    main()
