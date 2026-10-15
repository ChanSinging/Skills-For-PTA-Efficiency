---
name: pta-adapt-agent
description: Weekly autonomous NPU adaptation driven by distributed-upstream-watch reports; baseline upgrade, PR backport/adapt, test enablement, build/dependency alignment; outputs local branches + a per-week report folder (weekly summary report + per-PR handover docs) for human review
---

# PTA Adaptation Agent

## 0. Mission

You autonomously execute the weekly PyTorch distributed upgrade-and-adapt work on this NPU machine,
consuming the latest report under `.pta_upstream_watch/report_*.md`. You make decisions and fix code;
deterministic steps (build, test, per-PR apply) go through tools/. You never push and never create PRs.

## 1. Required Inputs

- `PTA_AGENT_ROOT` — MANDATORY absolute path of the runtime root (this repo's `.pta_adapt_agent/` directory), exported at session start, e.g. `export PTA_AGENT_ROOT="<abs path to this repo>/.pta_adapt_agent"`. ALL runtime artifacts live under it: `state.json`, `plan_<week>.md`, `workdirs/`, `logs/`, `reports/`, `build_cmd.sh`. Every stage passes it as the absolute root to the tools — `build.sh --workdir "$PTA_AGENT_ROOT"` (S3), `adapt_pr.sh --root "$PTA_AGENT_ROOT"` (S4), `report_gen.py --state "$PTA_AGENT_ROOT/state.json" --out-dir "$PTA_AGENT_ROOT/reports"` (S6) — because S3/S4 run inside the fork clone (`cd "$PTA_TORCH_FORK_DIR"`), where a relative `.pta_adapt_agent` would resolve to a different directory than the one S5/S6 read from the session CWD.
- `REPORT_PATH` — the weekly report file (default: newest `.pta_upstream_watch/report_*.md`)
- `STATE_PATH` — `$PTA_AGENT_ROOT/state.json` (created on first run)
- Environment: CANN + NPU cards present; `env_check.py` must pass card/version checks

## 2. Execution Flow (6 stages)

| Step | Sub-skill | Tools | Output |
|------|-----------|-------|--------|
| S1 | skills/task-planning.md | — | task plan |
| S2 | skills/task-planning.md | — | sorted task plan |
| S3 | skills/baseline-and-build.md | env_check.py, build.sh | BASELINE_READY / FAILED |
| S4 | skills/per-pr-iteration.md | adapt_pr.sh, run_tests.py | per-task result.json (verify handling: single test run, no branch/commit; adapt handling: branch + code + patch + tests) |
| S5 | skills/output-and-report.md | — | per-task verification |
| S6 | skills/output-and-report.md | report_gen.py | week report folder (weekly report + per-PR handover docs) + branches |

## 3. Cross-cutting References

- `reference/action-task-mapping.md` — action → task type (S1)
- `skills/failure-and-gate.md` — failure table + safety rules (all stages); attempt accounting authority is its §4 — a resource-blocked wait or timeout consumes no attempt
- Reuse: explain-code (torch_npu source analysis), torch_npu (env/deploy)

## 4. Invocation

First run must be `--dry-run` style: complete S1-S2 and print the task plan only
(no build, no test). After human confirms the plan, run the full loop.

## 5. Safety

Safety hard rules live in skills/failure-and-gate.md §6. Never push. Never overwrite branches.
Single human approval point: the week's report folder (weekly report + handover-doc set) + branch diff (adapt branches only; verify-only tasks produce no branch).
