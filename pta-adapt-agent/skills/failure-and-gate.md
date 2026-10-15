---
name: failure-and-gate
description: PTA adapt agent shared authority for failure handling and gating across all stages S1-S6 — the spec-section-7 failure-handling table, the attempt cap (max_attempts = 3) that per-pr-iteration (S4) implements, the five status values, the safety hard rules, and the only human-flag escalation classes (baseline failure, safety boundary, UNKNOWN)
---

# Failure Handling and Gate

This file is the authoritative, shared failure-handling and gating reference for every stage of the adapt agent (S1-S6). The stage skills (`task-planning.md`, `baseline-and-build.md`, `per-pr-iteration.md`, `output-and-report.md`) implement its rules locally; where a stage skill's local wording differs from this file, THIS file wins. If a failure matches no row of Section 3 and no stage-skill rule, it is UNKNOWN — escalate (Section 7), never invent a rule, a fix, or a status.

## 1. Authority and Scope

1. Applies to all stages: S1-S2 planning (dedup/status), S3 baseline (BASELINE_FAILED), S4 per-PR loop (attempt accounting, deferral), S5-S6 handover docs (BLOCKED / RESOURCE_BLOCKED markers, human-approval output).
2. Section 4 is THE definition of the attempt cap; `per-pr-iteration.md` Section 5 implements it against this file.
3. Every failure observed anywhere in the weekly run is resolved against Section 3 before any other decision. Any failure that cannot be resolved by the table or by the referencing stage skill is UNKNOWN (Section 7.3).
4. The rules are deterministic: the same failure, at the same point, always takes the same branch of the table. No discretionary pauses.

## 2. Core Semantics

Two invariants hold for every row below and override any stage-local reading:

- **Baseline failure halts everything.** A baseline upgrade build failure pauses ALL tasks of the week — adaptation, test enablement, and backport work all depend on the new baseline (Section 3 row 2). Nothing in S4 starts while the baseline is not ready.
- **A single-task failure never blocks other tasks.** Any task-level failure (row 1, row 3, row 5-timeout, environment escalation) ends in a record, a deferred status, and a handover-doc marker — never in stopping the loop. The loop moves to the next plan row.

## 3. Failure Handling Table

Transcribed from the design spec section 7, row by row, without omission or alteration. Rows 1-6 are the spec's table verbatim; row 7 is the safety-boundary class the spec names in row 6's decision text and in its safety hard rules (Section 6) — a safety boundary violation is also a failure condition and follows the same gate.

| # | Scenario | Handling |
|---|----------|----------|
| 1 | Single-task fix attempts exceed 3 | status = `deferred`; record the failure reason AND the remaining work; **NEVER blocks other tasks**; the handover doc marks BLOCKED + recommendation |
| 2 | Baseline upgrade build failure | **ALL tasks of the week pause** (adaptation depends on the new baseline); every handover doc carries the ROOT_CAUSE analysis; human intervention |
| 3 | P0/P1 task failure | degraded to a failure record; P2/P3 continue; one bad screw does not sink the week |
| 4 | Flaky test failure | single rerun; still failing is treated as a real failure |
| 5 | NPU card busy / resource lock | `run_tests.py` detects and waits (with timeout); on timeout the handover doc marks RESOURCE_BLOCKED |
| 6 | A matter that would need human judgement mid-flight | full-auto: decide by the rules, do not pause; only baseline failure / safety boundary leave a human mark |
| 7 | Safety boundary violation (Section 6) | stop immediately; flag for a human; no further work until resolved; every handover doc records the violation |

### 3.1 Operational notes per row (implementation, does not alter the handling)

- **Row 1 — deferral contract.** Deferred write happens when `attempts >= max_attempts` AND the task is not `done` (Section 4). `notes` = the failure reason AND the remaining work (what the next attempt must do). Deferred rows are re-evaluated by S1-S2 next week: re-created with `attempts` reset to 0 when the deferral condition is resolved or the current report re-commands the action (`task-planning.md` Section 3).
- **Row 2 — no automatic retry.** S3 writes `state.json.baseline.status = "BASELINE_FAILED"`, appends a `failure_memory` entry with the root cause (from the build error summary, first ~50 error lines), and does not retry — the spec requires human intervention (`baseline-and-build.md` Section 6). S4 does not start. After the human resolves the cause, S3 re-runs from the build step; the recipe file is reused.
- **Row 3 — degraded record.** The failed task keeps its record (status `failed`, Section 5) and the failure is carried into the task's handover doc; rows of lower priority continue in plan order. The task is not silently dropped.
- **Row 4 — exactly one rerun.** Tests only, no rebuild; the rerun consumes no attempt and is not a retry budget (`per-pr-iteration.md` Section 4). A rerun that still fails is classified as a real failure; if the failure still matches no class, it is UNKNOWN (Section 7.3).
- **Row 5 — wait, then escalate.** `run_tests.py` waits inside its bounded wait window for a free card; the wait consumes no attempt. Timeout → the handover doc marks RESOURCE_BLOCKED, the task is deferred with the resource reason (`per-pr-iteration.md` Sections 3.2/3.3), and the environment path of Section 7.2 applies.
- **Row 6 — no pause.** Mid-flight items a human "would like to see" are resolved by this table and the stage skills, automatically. The ONLY conditions that pause or leave a human mark are the two named classes (baseline failure, safety boundary) plus an agent-detected UNKNOWN (Section 7).
- **Row 7 — boundary check.** Before every script invocation and every git command, the agent checks the action against Section 6; an action that would violate a hard rule is refused and escalated.

## 4. Attempt Cap (max_attempts = 3) — authoritative definition

Every task record in `state.json` carries `max_attempts: 3` (spec section 6.1). This section is the single definition of how attempts are consumed and when the cap fires; `per-pr-iteration.md` Section 5 implements it.

1. **What consumes one attempt**: exactly one attempt per `adapt_pr.sh` work-unit invocation that runs the build and/or the tests for a task (`per-pr-iteration.md` Section 2 steps 5/6.3; either handling mode — a verify run is a work unit like an adapt run). The consumed attempt is written both to the exported `ATTEMPTS` (so `result.json.attempts` records it) and to the task record's `attempts` in `state.json`.
2. **What consumes NO attempt**:
   - Script errors — `adapt_pr.sh` exit 1/2 with no `result.json` (usage error, leftover branch, missing baseline ref): fix the invocation or the git state and re-run; not a PR failure.
   - The single flaky rerun (tests only, row 4).
   - The resource-lock wait inside `run_tests.py` (row 5).
   - **Environment failures do NOT burn attempts.** When `env_check.py` confirms an environment problem (`npu_cards == 0`, `baseline_matches == false`, non-empty `errors`, versions `UNKNOWN`) the failure is not PR-adaptation work: write the `failure_memory` entry, mark the task `deferred` with note "environment issue, escalated to a human", and escalate — attempts are NOT burned on it (the attempt increment made at invocation time is rolled back in the task record; the classification happens after the result.json read, `per-pr-iteration.md` Section 5). Resource-blocked timeouts follow the same no-burn path.
3. **Cap firing**: when `attempts >= max_attempts` (3) AND the task is not `done` → write `status: "deferred"`, `notes` = the failure reason AND the remaining work (what the next attempt must do), then move to the next plan row. A deferred task never blocks other tasks (Section 2). The row's handover doc marks BLOCKED + recommendation (row 1).
4. **Next week**: S1-S2 re-evaluate deferred rows — `attempts` reset to 0 when the deferral condition is resolved or the report re-commands the action (`task-planning.md` Section 3). `max_attempts` is never changed.

## 5. Status Model

A task record's `status` is one of exactly five values (spec section 6.1):

| Value | Meaning | Written by |
|-------|---------|------------|
| `pending` | planned, not started (new, or carried, or gated on the baseline upgrade) | S1-S2 |
| `in_progress` | a work unit is actively running for the task | S4 |
| `done` | verified pass, evidence recorded in `result` | S4 |
| `failed` | a task-level failure recorded without deferral — e.g. a P0/P1 failure degraded to a failure record (row 3); never blocks other tasks | S4-S5 |
| `deferred` | terminal: attempts exhausted (row 1), environment escalation (Section 4.2), resource-blocked timeout (row 5), or a carried deferral condition | S4 / S1-S2 carry |

The terminal task statuses are `done` and `deferred`; `pending`/`in_progress`/`failed` are non-terminal records. The work-unit `result.json.status` (`failed`/`done`) is the unit outcome, distinct from the task record's status.

## 6. Safety Hard Rules

From the spec's Global Constraints and section 7 safety hard rules. These bind every stage, every script invocation, every git command. A violation is the safety-boundary failure of Section 3 row 7.

1. **Never push.** No `git push`, no remote modification, no PR creation. Branches stay local; the agent's deliverable is the local adapt branches (only adaptation-handling tasks create one — verification-handling tasks produce a test-run conclusion, no branch, no commit) + the week's report folder (weekly summary report + handover-doc set).
2. **Never overwrite an existing branch.** A work unit never reuses a branch that already carries prior work. The only allowed branch deletion is removing a leftover branch of the SAME task (`adapt/<week>/<pr>_<priority>`) before re-running that task's work unit (`per-pr-iteration.md` Section 2 step 6.2) — never another branch, never a remote branch.
3. **Never change git config.** No `git config` modifications of any kind.
4. **Never delete other people's work.** Only the agent's own leftover task branches (rule 2) may be deleted; no other file, branch, or commit.
5. **All artifacts live in `$PTA_AGENT_ROOT/` and the workspace.** Runtime data (`state.json`, `workdirs/`, `logs/`, `reports/`, `build_cmd.sh`, plan files) goes under `$PTA_AGENT_ROOT` — the absolute runtime root, i.e. this skill's `.pta_adapt_agent/` directory, exported at session start (SKILL.md §1); every stage passes it to the tools as the absolute root, so S3/S4 (inside the fork clone) and S5/S6 (in the repo) touch the same files. Branches and patches stay inside the local repos of the workspace. Nothing is written outside these boundaries.
6. **The ONLY human approval point is the week's report folder + branch diff (adapt branches).** The weekly run's single gate before any push (which the agent never performs) is human review of the week's report folder (weekly summary report + handover-doc set) and the branch diff, as the output stage S6 describes.

## 7. Human Flag Conditions (escalation classes)

Exactly two named classes of failure leave a human mark; a third residual class covers anything the rules cannot classify. No other condition pauses the run (row 6).

1. **Baseline failure** — the baseline upgrade build fails (S3 `BASELINE_FAILED`): all tasks pause, every handover doc carries the ROOT_CAUSE analysis, a human intervenes; no automatic retry (row 2).
2. **Safety boundary** — an action would violate (or has violated) a Section 6 hard rule: stop, refuse the action, flag for a human, record the violation in every handover doc; no further work until resolved (row 7).
3. **UNKNOWN** — the agent detects a failure it cannot classify: it matches no row of Section 3 and no stage-skill rule (e.g. a failure that stays in `per-pr-iteration.md`'s classification row 4 after its single rerun, or a plan row `UNRESOLVED` at S1-S2). Escalate through the orchestrator as UNKNOWN and flag for a human — never invent a rule, a fix, or a status.

Everything else is decided by the rules, full-auto, with no pause: mid-flight judgement items are resolved by Section 3 row 6 and the stage skills.

## 8. Dry-run / Self-check

The dry-run of this stage IS the gate drill: take a failure scenario (e.g. `hccl init failed 3x`, a resource-blocked timeout, a baseline build error) and trace it through Section 3; the verdict must be reproducible from the rule text alone. Self-check checklist — every item must hold before the weekly run ends:

1. Section 3 covers every spec-section-7 scenario row verbatim — rows 1-6 identical to the spec, no omission, no altered handling; row 7 is the safety-boundary class the spec names in its row-6 decision text and hard rules.
2. `max_attempts = 3` everywhere; exactly what burns an attempt and what does not matches `per-pr-iteration.md` Section 5 (script errors, flaky rerun, resource wait, and environment failures consume none).
3. Only five status values are ever written: `pending` / `in_progress` / `done` / `failed` / `deferred` (Section 5).
4. All six safety hard rules hold; no push, no branch overwrite, no git config change, no deletion of others' work, no artifacts outside `$PTA_AGENT_ROOT/` + workspace; the only human approval point is the week's report folder + branch diff (Section 6).
5. Exactly two named human-flag classes (baseline failure, safety boundary) plus UNKNOWN; no other condition paused the run (Section 7).
6. Both core semantics hold: a baseline failure halted everything; no single-task failure blocked any other task (Section 2).
7. This file contains no CJK characters (English-only skill text).

If any check fails, fix the state (or escalate per the referenced section). Only a passing gate hands the week to the output stage.
