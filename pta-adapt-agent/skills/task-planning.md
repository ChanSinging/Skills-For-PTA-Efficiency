---
name: task-planning
description: PTA adapt agent stages S1-S2 — parse the distributed-upstream-watch weekly report into tasks, dedupe against state.json, sort, and emit the weekly task plan (plan_<week>.md) that is the single input for stages S3-S6
---

# Task Planning (S1-S2)

Produces the weekly task plan. The plan is the single input consumed by every later stage (S3 baseline/build, S4 per-PR iteration, S5-S6 output/report) and by the orchestrator SKILL.md. If any rule below is ambiguous, stop and ask the orchestrator — never invent an action or a task.

## 1. Input

Resolve all four inputs before parsing. Missing input = stop, do not plan.

1. **Weekly report**: `.pta_upstream_watch/report_<date>.md` — the report produced by the distributed-upstream-watch skill for this week (e.g. `report_2026-08-16.md`). The report is Chinese; the plan is English. Structural headings are bilingual — `<Chinese title> (<English anchor>)`; key on the parenthesized English anchor tokens (e.g. `(Final Weekly Actions)`), never on the Chinese title. The report may carry Test File Gaps rows and `PTA_MASTER_TEST_GAP` markers — PRs whose test-scope files are missing from the PTA fork master (Section 2.6).
2. **Upstream state**: `.pta_upstream_watch/state.json` — carries `seen_prs` (PR → priority + `pta_action` + `first_seen` + the Stage 2.5 gap fields `test_file_gap` / `test_file_gap_unknown`). Used only to resolve the action/priority of legacy PRs referenced by Final Weekly Actions that are NOT in this week's PR Change Classification.
3. **Adapt-agent state**: `$PTA_AGENT_ROOT/state.json` — the task records per week (schema sample: `tools/tests/fixtures/state_sample.json`). Task record fields: `id`, `pr`, `action`, `task_type`, `priority`, `branch`, `status`, `attempts`, `max_attempts`, `result`, `notes`. `status` is one of `pending` / `in_progress` / `done` / `deferred`. Used by the dedup rule (Section 3). All runtime paths use the absolute `$PTA_AGENT_ROOT` (SKILL.md §1) — the plan and state live under it, so S3-S6 read the same files regardless of the CWD they run from.
4. **Baseline status**: the report's Baseline Status table (torch baseline tag + commit) vs. the `baseline` object in adapt-agent `state.json`. A baseline change (tag or commit differs from last week) is what gates the "baseline upgrade" row and the execution ordering (Section 4).

Mapping authority: `../reference/action-task-mapping.md` — the forward table (PTA action → task type) and the reverse table (task type → source actions) are the ONLY legal way to convert report actions into task types. Every task must have a task_type.

## 2. S1 Parsing Rules

Extract action items from the report and convert each into a candidate task row `(pr, action, priority)`.

### 2.1 Primary source — Final Weekly Actions "PTA actions this week"

Final Weekly Actions is the PRIMARY parse source. Every bullet under "PTA actions this week" is exactly one action item. For each item:

1. Extract the PR number (e.g. `#189863`) — the numeric part of the PR reference.
2. Extract the PTA action verb from the item wording, and cross-check it against the report's per-module sections (Module Analysis Input/Output) and the PR Change Classification section, and/or upstream `state.json` `seen_prs` (for legacy PRs). The action must be one of the enum values in `../reference/action-task-mapping.md` (e.g. `TEST_ENABLEMENT_REQUIRED`, `PTA_ADAPTATION_REQUIRED`, `MONITOR_UPSTREAM`, `NO_ACTION`, ...).
3. Extract the priority (P0/P1/P2/P3) from the report's module Output conclusions and PR Change Classification (or `seen_prs` for legacy PRs).
4. Map the action → task_type with the forward table of `../reference/action-task-mapping.md` (e.g. `TEST_ENABLEMENT_REQUIRED` → `TEST_ENABLE`, `PTA_ADAPTATION_REQUIRED` → `ADAPT`, `MONITOR_UPSTREAM` → `OBSERVE`, `NO_ACTION` → `OBSERVE`).

An item's action wording wins over its literal text only when the wording does not resolve to an enum value; then consult the classification tables. Precedence: an item that COMMANDS running or verifying a test (wording such as "run", "verify", "confirm it passes" → `TEST_ENABLEMENT_REQUIRED`; "adapt" → `PTA_ADAPTATION_REQUIRED`) overrides a passive `MONITOR_UPSTREAM`/`NO_ACTION` classification of the same PR in the module tables or upstream `seen_prs`; the row's source is then Final Weekly Actions (the report's final engineering actions), not the overridden table. The override does not fire against an active classification — e.g. #189863 stays `TEST_ENABLEMENT_REQUIRED` per its module Output conclusion even though its Final Weekly Actions wording discusses adapting the backend-reflection path. If an item still has no resolvable action, mark it `UNRESOLVED` and escalate — never invent an action.

### 2.2 Gap-fill — module deep dives and PR Change Classification

Items NOT covered by Final Weekly Actions are filled from, in order:

1. **Module Output deep dive**: every P0/P1 PR deep-dived in a module's Output subsection that does not already appear in Final Weekly Actions becomes a candidate row with the action/priority stated in the deep dive.
2. **Final Weekly Actions do-not-sync block**: every PR in the `Do-not-sync list:` block of Final Weekly Actions that does not already appear in the `PTA actions this week:` block becomes an `OBSERVE` or `DEFER` candidate (`NO_ACTION` → `OBSERVE`; `TESTCASE_TOO_NEW_FOR_BASELINE` → `DEFER`; `MONITOR_UPSTREAM` with explicit no-sync verdict → `OBSERVE`).
3. **PR Change Classification rows**: every row of the classification table that is not already covered by Final Weekly Actions (or by module deep dives / the Final Weekly Actions do-not-sync block) becomes a candidate row — priority from the classification row, action from the PR's module Output conclusion. This is how purely-observed P2/P3 PRs (e.g. `MONITOR_UPSTREAM`/`NO_ACTION`) reach the plan.

An item is "covered" by Final Weekly Actions when the same PR appears there with an action — never create two rows for one PR. When Final Weekly Actions and PR Change Classification disagree on action or priority, Final Weekly Actions (the report's final engineering actions) wins; note the discrepancy in the row's notes.

### 2.3 Legacy references in Final Weekly Actions

Final Weekly Actions routinely carries forward last week's actions (e.g. "#193023 capability bitset compile-time adaptation"). For such an item:

1. If the PR appears in upstream `state.json` `seen_prs`, use its `pta_action` + `priority` (first recorded week) as the action/priority.
2. Otherwise look it up in the previous week's report (PR Change Classification or Final Weekly Actions of `report_<prev>.md`).
3. If it is in neither, mark `UNRESOLVED` and escalate to the orchestrator — except scope-excluded PRs (Section 2.4), which are skipped with a plan-header note.

The item's own wording is a tiebreaker for the action when `seen_prs` is missing (e.g. wording like "compile-time adaptation" → `PTA_ADAPTATION_REQUIRED` → `ADAPT`).

### 2.4 Exclusions — never become tasks

- Unmerged PRs (`merge_commit_sha` null / closed-without-merge, e.g. `#191476`, `#182233`): per the Final Weekly Actions do-not-sync block they are not reported and not persisted; the scanner will pick them up if they ever merge. No row.
- Scope-excluded PRs (test-only / non-CUDA-backend-only / docs-only per the watch skill's §3.0.1) never become tasks — not even when a Final Weekly Actions legacy carry-over (Section 2.3) references them. Skip the row and record a skip note in the plan header (e.g. `skipped #<pr>: scope-excluded (§3.0.1)`).
- Final Weekly Actions do-not-sync-block "carry forward, do not re-analyze" PRs that were already analyzed last week: they appear in this week's report only for context; create a row only if Final Weekly Actions explicitly re-commands an action on them (e.g. "re-run the four test paths").
- Final Weekly Actions "Watch next" triggers that are not PRs (baseline-upgrade event, RC branch cut date, etc.): not task rows. The baseline-upgrade trigger is handled by the baseline row (Section 4); other triggers become notes in the plan's header.

### 2.5 Output of S1

The complete candidate list: every row has `(pr, action, task_type, priority)`. Rows may additionally carry `source` (`actions` / `module-output` / `do-not-sync` / `classification` / `legacy-actions`) for traceability in notes.

**Handling assignment (verify vs adapt)** — every execution row (ADAPT / TEST_ENABLE / BACKPORT) additionally carries a provisional handling, rendered in the plan's branch column (Section 5) and re-confirmed by S4 at execution time (`per-pr-iteration.md` Section 2 step 2, the triage authority):

- `verify` — the task needs no NPU-side code work: a single test run + conclusion, NO branch, NO code commit. Case 1: the PR updates only test material (its PTA-relevant diff is test files). Case 2: the PR adds non-test code and the NPU-side check finds nothing to add or change — no functionality to add in `torch_npu/csrc/distributed`, no test cases to add or modify in `torch_npu/distributed` (the upstream semantics reach NPU unchanged through the existing adapter).
- `adapt` — the PR genuinely needs NPU adaptation (new functionality in `torch_npu/csrc/distributed`, an adapter source fix, and/or new or modified test cases in `torch_npu/distributed`): the task creates a branch, adds code, adds the patch, adds the test cases.

Evidence: the report's per-PR deep-dive verdict fields (adaptation-needed / verification-needed), the module Output conclusion and analysis, and `.pta_upstream_watch/pr_notes/<pr>.md`; planning decides provisionally from the report. Defaults when the report leaves it open: TEST_ENABLE → verify; ADAPT / BACKPORT → adapt.

### 2.6 PTA master test-file gap hold

A candidate row whose PR carries a PTA master test-file gap is HELD: it must not enter the S4 execution queue until a human releases it at the plan review (the dry-run approval point, SKILL.md §4).

Hold trigger — either of:

- the Final Weekly Actions item text for the PR contains the token `PTA_MASTER_TEST_GAP`, or
- upstream `state.json` `seen_prs.<pr>.test_file_gap` is non-empty (checked when §2.3 resolves legacy PRs).

A held row keeps its task_type (the action → task mapping is unchanged — the gap is a gate on who executes, not a new engineering action), keeps its planned branch, and is emitted in the plan's "Held for human review" section (Section 5) — never inside the execution queue. The task record's `status` stays `pending` (the five-value status model is unchanged); the hold renders as `pending (held)` in the plan cell and is recorded in `notes`: "PTA master test gap: <missing files> — human review required before execution". The hold applies only to execution-type rows (ADAPT / TEST_ENABLE / BACKPORT); OBSERVE / DEFER / FOLLOW rows for gap PRs just note the gap in `notes`.

Release: at the plan review the human approves specific held rows; the orchestrator then moves each approved row into the execution queue (update the plan file and append to the task record `notes`: "gap reviewed and released by human at plan review <date>"). Unapproved rows stay held for the whole run and render with the human-confirmation marker in S6 (skills/output-and-report.md Section 3.2). A held row is NOT deferred: next week S1-S2 re-evaluates it against the fresh report and the refreshed `test_file_gap` state (a closed gap drops the hold).

## 3. Dedup

Dedup runs against the task records of the previous week in adapt-agent `state.json` (`weeks[<prev_week>].tasks`). The dedup key is **`(pr, action)`** — same PR number AND same PTA action string.

For each candidate row from S1:

| Previous-week record (same pr + action) | Action |
|------------------------------------------|--------|
| `status: done` | **Do NOT re-create.** Drop the candidate row. A task finished in a previous week is not redone because the report re-mentions it. |
| `status: deferred` | **Re-evaluate** the deferral condition recorded in `notes`/`result` (e.g. "hccl init failed 3x" = attempts exhausted; baseline upgrade required; blocker PR merged). Re-create as a NEW task — new `id` (next free `T-0NN`), `attempts` reset to 0, `max_attempts` preserved, `status: pending`, deferral note carried into `notes` — when EITHER holds: (a) the deferral condition is resolved (e.g. baseline upgraded to the required nightly, blocker PR merged); or (b) the condition is NOT resolved but the current report re-commands the action on the same PR (e.g. §16 re-issues "run X after the baseline upgrade"). Case (b) rows re-enter the execution queue, gated per Section 4 (`status: pending`, note "await baseline upgrade"). Only when the condition is unresolved AND the report does not re-command the action: keep it out of the execution queue this week (carry as `pending` with note "await <condition>", or drop and let the next week's report re-raise it — choose drop only when the report itself no longer commands the action). |
| `status: pending` / `in_progress` | **Carry forward.** Keep the same `id`, same `branch`, same `status`, same `attempts`; update only `priority` if the report changed it. Do not create a duplicate row. A held row (Section 2.6) carries forward with its hold note; re-check the fresh `test_file_gap` state — a closed gap drops the hold. |
| No record | **New task.** Assign the next free `id` (`T-0NN`), `attempts: 0`, `status: pending`. |

Fields that always come from the report/this week, never from history: `action` (unless §2.3 resolved it from `seen_prs`), `task_type` (via mapping), `priority`, `branch` (Section 5).

## 4. S2 Sorting Rules

First split the rows into two sets:

- **Execution queue**: task_type ∈ {ADAPT, TEST_ENABLE, BACKPORT, DEP_CHECK} — these run in S4 (and S3 for DEP_CHECK); adapt-handling rows get a branch, verify-handling rows run without one (Section 2.5).
- **Non-execution**: task_type ∈ {OBSERVE, DEFER, FOLLOW} — these NEVER enter the execution queue and NEVER get a branch (per `../reference/action-task-mapping.md` non-goals). They are listed after the execution queue for the orchestrator's watchlist only.

Held rows (Section 2.6) are excluded from the execution-queue ordering entirely — they are listed in their own section after the execution queue and before the non-execution watchlist.

Then order the plan rows:

```
baseline upgrade → P0 → P1 → TEST_ENABLE → BACKPORT → ADAPT → DEP_CHECK
```

Concretely, assign each execution row a rank:

1. `BASELINE_UPGRADE` row (emitted only when the baseline tag/commit changed vs. last week's state — Section 1 input 4).
2. priority `P0` rows (any task_type).
3. priority `P1` rows (any task_type).
4. remaining `TEST_ENABLE` rows (P2/P3).
5. `BACKPORT` rows (P2/P3).
6. `ADAPT` rows (P2/P3).
7. `DEP_CHECK` rows.

Rationale: the baseline upgrade comes first because every adaptation and test-enablement depends on the new baseline — the report's Final Weekly Actions items are themselves phrased "after baseline upgrade…". Nothing executes until the baseline is right. Rows with identical rank sort by `pr` ascending. OBSERVE / DEFER / FOLLOW rows follow at the end, sorted by priority then `pr`, explicitly marked "not in S4".

If the baseline did NOT change this week: no baseline row; execution rows whose report action is gated on the upgrade (e.g. "baseline upgrade ≥ 08-16 nightly then run X") keep `status: pending` with the note "await baseline upgrade". They still enter the execution queue ordering (so the orchestrator sees them in priority order) but must not be executed before S3 confirms the new baseline.

## 5. Output Format

Write the plan to **`$PTA_AGENT_ROOT/plan_<week>.md`** where `<week>` is the report date stamp, matching the state.json week key — e.g. for report `report_2026-08-16.md` → `$PTA_AGENT_ROOT/plan_2026-08-16.md`. (`<week>` for branches inside the plan follows the existing convention in state.json samples: execution-week ISO label, e.g. `2026-W34` for this cycle.)

Header block (3 lines):

```markdown
> week: <YYYY-MM-DD> | source report: .pta_upstream_watch/report_<date>.md
> baseline: <tag> @ <commit> — <CHANGED|UNCHANGED> vs previous week
> baseline upgrade task: <T-0NN or none>
```

Additional `>` note lines may follow the 3-line block (e.g. non-PR Watch-next trigger notes, `skipped #<pr>: scope-excluded (§3.0.1)` lines — both per Section 2.4).

Then the task-plan table with EXACTLY these columns:

```markdown
| id | pr | action | task_type | priority | branch | status |
```

- `id` — `T-001`-style, must match the id written to state.json records later (dedup/plan keep ids stable across weeks for carried tasks).
- `pr` — PR number (integer). The baseline-upgrade row uses `—`.
- `action` — the PTA action enum value (e.g. `TEST_ENABLEMENT_REQUIRED`).
- `task_type` — the mapped type (`TEST_ENABLE` / `ADAPT` / `BACKPORT` / `DEP_CHECK` / `OBSERVE` / `DEFER` / `FOLLOW`; baseline row: `BASELINE_UPGRADE`).
- `priority` — P0/P1/P2/P3.
- `branch` — `adapt/<week-label>/<pr>_<priority>` for adapt-handling execution rows (e.g. `adapt/2026-W34/189863_P1`), matching the branch the S4 tooling creates; `—` for verify-handling execution rows (single test run, no branch, no commit — Section 2.5) and for OBSERVE/DEFER/FOLLOW rows (Section 4). Execution rows blocked on the baseline upgrade keep their planned branch (or `—`) — they sit in the execution queue as `pending` with the note "await baseline upgrade" (Section 4), so S4 can pick them up once S3 confirms the new baseline.
- `status` — `pending` (new), `in_progress` (carried), `deferred` (carried). `done` rows never appear in the plan (Section 3).

Row order: the execution queue in Section 4 order, then a separator, then the non-execution (OBSERVE/DEFER/FOLLOW) rows marked `(not in S4)`. Optionally append a short "Notes" column — but never change the mandated seven-column schema; put traceability (source §16/§17, gating notes) in the row's status-adjacent note or in a legend below the table. The branch column carries the provisional handling (Section 2.5): a named branch = adapt (branch + code + patch + tests), `—` = verify (single test run, no commit). Record the per-row handling rationale (the deep-dive verdict fields, the NPU-side check) in the legend below the table, one bullet per execution row.

Then the "Held for human review" section (between the execution queue and the non-execution watchlist): the same seven-column table, one row per held row (Section 2.6), status rendered as `pending (held)`, branch as planned, notes carrying the missing-file list. The section ends with a one-line legend: "held rows enter the execution queue only after human release at the plan review".

The plan is the contract for S3-S6: S3 consumes the baseline row + DEP_CHECK rows, S4 consumes the execution queue, S5-S6 write back results into state.json task records (same ids).

## 6. Dry-run

The dry-run of this stage IS the plan file itself — no scripts are called in S1-S2 (the tools under `tools/` run from S3 onward). A dry-run "pass" is: the plan file is produced and survives the self-check below.

Self-check checklist — every item must hold before the plan is accepted:

1. Every Final Weekly Actions "PTA actions this week" item maps to exactly one row (or is explicitly marked dropped-by-dedup in the notes).
2. Every module Output deep-dive item and every PR Change Classification row not covered by Final Weekly Actions maps to a row (Section 2.2).
3. Dedup applied: no row for a (pr, action) pair that was `done` last week; `deferred` pairs re-created with attempts reset only when (a) the deferral condition is resolved, or (b) the current report re-commands the action (Section 3).
4. Every row has a task_type from the mapping file — no `UNRESOLVED` rows remain.
5. Sort order matches Section 4 exactly; no OBSERVE/DEFER/FOLLOW row sits inside the execution queue or has a branch.
6. Every execution row carries a provisional handling (Section 2.5): verify rows show `—` in the branch column, adapt rows show the planned branch, and the legend carries the per-row handling rationale.
7. Baseline row present iff the baseline changed; gated rows carry the "await baseline upgrade" note otherwise.
8. Table has exactly the seven columns: id / pr / action / task_type / priority / branch / status.
9. Every held row (Section 2.6) carries gap evidence (the Final Weekly Actions `PTA_MASTER_TEST_GAP` token or `seen_prs.test_file_gap`); no gap-marked execution row sits in the execution queue; no held row was released without recorded human approval.
10. No scope-excluded PR (test-only / non-CUDA-backend-only / docs-only, watch §3.0.1) has a task row — including legacy carry-overs referenced by Final Weekly Actions; each skip is recorded as a skip note in the plan header.

If any check fails, fix the plan (or escalate per Section 1). Only a passing plan proceeds to S3.
