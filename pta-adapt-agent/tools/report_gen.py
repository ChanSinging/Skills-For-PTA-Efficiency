#!/usr/bin/env python3
"""Merge per-task results into the final weekly adaptation report."""
import argparse, json
from pathlib import Path

def load_state(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _task_row(t, result):
    status = result.get("status", "pending") if result else t.get("status", "pending")
    return f"| {t['id']} | #{t['pr']} | {t['priority']} | {t['task_type']} | {status} | {t['attempts']}/{t['max_attempts']} |"

def _is_blocked(t):
    # BLOCKED is decided from the TASK record in state.json (updated by S5),
    # not from the workdir result file.
    return t.get("status") == "deferred" or (t["attempts"] >= t["max_attempts"] and t.get("status") != "done")

def render(state, workdir):
    weeks = state.get("weeks", {})
    week = max(weeks) if weeks else "UNKNOWN"
    tasks = weeks[week]["tasks"]
    wd = Path(workdir)
    results = {}
    for t in tasks:
        rp = wd / str(t["pr"]) / "result.json"
        if rp.exists():
            results[t["pr"]] = json.loads(rp.read_text(encoding="utf-8"))
    lines = ["# PTA 自主适配周报（agent 生成）", ""]
    lines.append(f"> 输入周报: {weeks[week].get('input_report', '')}")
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
            lines.append(f"分支: `{r.get('branch', t.get('branch'))}`")
            tests = r.get("tests") or {}
            if isinstance(tests, dict) and "summary" in tests:
                s = tests["summary"]
                lines.append(f"测试: pass={s.get('pass')} fail={s.get('fail')} skip={s.get('skip')} error={s.get('error')}")
        if _is_blocked(t):
            lines.append("**BLOCKED**: 达到迭代上限，建议人工介入。")
        if t.get("notes"):
            lines.append(f"备注: {t['notes']}")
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

def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate merged weekly adaptation report")
    ap.add_argument("--state", required=True)
    ap.add_argument("--workdir", default=".pta_adapt_agent/workdirs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    text = render(load_state(args.state), args.workdir)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"report written: {args.out}")

if __name__ == "__main__":
    main()
