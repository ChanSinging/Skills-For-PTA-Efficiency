# PTA Adaptation Agent

Weekly autonomous adaptation of PyTorch distributed upstream changes to NPU (Ascend). The skill consumes the
[distributed-upstream-watch](../distributed-upstream-watch/SKILL.md) weekly report, plans the PTA actions into tasks,
upgrades the baseline, backports/adapts PRs, enables tests, and aligns build/dependency versions — all on the NPU
machine. Its deliverable per week is a set of local `adapt/*` branches plus a merged verification report, handed to a
human at the single approval point (the agent never pushes and never creates PRs).

## Quick Start

Prerequisites:

- **Claude Code** with the skill directory available (invoke as `/pta-adapt-agent`).
- **NPU machine** with CANN installed and NPU cards visible (`npu-smi info`); `env_check.py` must pass card/version checks.
- **`PTA_AGENT_ROOT` exported at session start** — the absolute path of the runtime root (this repo's `.pta_adapt_agent/` directory), e.g. `export PTA_AGENT_ROOT="$(pwd)/.pta_adapt_agent"`. All runtime artifacts live under it and every stage passes it to the tools as the absolute root (SKILL.md §1) — S3/S4 run inside the fork clone, where a relative path would resolve to the wrong directory.
- **pytorch fork + torch_npu checkouts** — the repos the weekly work runs in (paths persisted in `$PTA_AGENT_ROOT/build_cmd.sh` during the first build pilot; see `skills/baseline-and-build.md` §4.2).
- **`PTA_BUILD_CMD` recipe** — `tools/build.sh` reads the build command from the `PTA_BUILD_CMD` env var and exits 1 with `ERROR: PTA_BUILD_CMD not set` when it is unset; the working recipe is persisted per machine in `$PTA_AGENT_ROOT/build_cmd.sh` (see `skills/baseline-and-build.md` §4).

Invoke the weekly run:

```
"/pta-adapt-agent for week 2026-08-16"
```

The week label is the report date stamp — the agent consumes `.pta_upstream_watch/report_2026-08-16.md`, writes its
state to `$PTA_AGENT_ROOT/state.json`, and produces `$PTA_AGENT_ROOT/plan_2026-08-16.md` and
`$PTA_AGENT_ROOT/reports/report_2026-08-16.md`.

## First Run (Dry Run)

The first run must be `--dry-run` style: the agent completes S1-S2 only and prints the task plan — no build, no test
(SKILL.md §4). After a human confirms the plan, the full loop (S3-S6) runs: baseline upgrade/build, per-PR
adaptation, verification, and the merged report.

## Directory Structure

| Path | Purpose |
|------|---------|
| `SKILL.md` | Orchestrator entry — mission, 6-stage flow, cross-cutting references, invocation, safety |
| `README.md` | This file — quick start and structure |
| `skills/task-planning.md` | S1-S2: parse report → tasks, dedup vs state, sort, emit `plan_<week>.md` |
| `skills/baseline-and-build.md` | S3: baseline decision (`BASELINE_READY`/`BASELINE_FAILED`), env preflight, builds, DEP_CHECK |
| `skills/per-pr-iteration.md` | S4: per-PR work-unit loop (adapt_pr.sh), failure classification, attempts, validation layers |
| `skills/output-and-report.md` | S5-S6: per-task wrap-up, state merge, merged report, branch listing, human handoff |
| `skills/failure-and-gate.md` | Shared failure table + safety hard rules + attempt cap (all stages) |
| `reference/action-task-mapping.md` | PTA action → task type mapping (S1 authority) |
| `tools/env_check.py` | Environment self-check (CANN/NPU/versions) |
| `tools/build.sh` | Baseline build entry point (branch checkout, log, error summary; `PTA_BUILD_CMD`) |
| `tools/adapt_pr.sh` | Single-PR work unit: branch → apply → build → test → result.json |
| `tools/run_tests.py` | NPU pytest runner (JUnit XML + result JSON, card wait) |
| `tools/report_gen.py` | Merged weekly report generator (task table, BLOCKED lines, branches) |
| `tools/tests/` | Unit tests + fixtures for the tools |

## Relationship to distributed-upstream-watch

This skill **consumes** the weekly report of [distributed-upstream-watch](../distributed-upstream-watch/SKILL.md) —
`.pta_upstream_watch/report_<date>.md` is the primary input of S1-S2 and the baseline/validation authority for S3-S6.
It does **not** replace that skill: distributed-upstream-watch still performs the weekly upstream scan and PTA action
classification; the adapt agent executes those actions on the NPU machine.

PRs whose test files are missing from the PTA fork master are marked `PTA_MASTER_TEST_GAP` in the report; S1-S2 holds them out of the execution queue (plan "Held for human review" section) until a human releases them at the plan review.
