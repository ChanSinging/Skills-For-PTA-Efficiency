---
name: output-and-report
description: PTA adapt agent stages S5-S6 — per-task wrap-up validation aligned with the weekly report's Layer 1-4 (what ran per layer, result, classification), merging workdir results back into state.json, generating the merged weekly report with report_gen.py (BLOCKED / RESOURCE_BLOCKED markers and human recommendations), branch cleanup that lists adapt branches and diff stats but deletes nothing, and the human review handoff with reference push commands that only a human executes
---

# Output and Report (S5-S6)

S5-S6 close the weekly run. S5 wraps up every task: per-task validation evidence aligned with the weekly report's module Output validation plans (Layer 1-4), then the workdir results are merged back into `state.json`. S6 generates the merged weekly report, appends the BLOCKED recommendations and any RESOURCE_BLOCKED markers, lists the local branches with their diff stats (deleting nothing), and hands the week to a human at the single approval point: the final report + the branch diff. If any rule below is ambiguous, stop and ask the orchestrator — never invent a result, a recommendation, or a git action.

## 1. Input

Resolve all inputs before acting. Missing input = stop, do not close the week.

1. **Adapt-agent state**: `$PTA_AGENT_ROOT/state.json` — the task records of the week (`weeks[<week>].tasks`; schema sample: `tools/tests/fixtures/state_sample.json`), the `baseline` object, `known_issues`, and `failure_memory`.
2. **Workdir results**: `$PTA_AGENT_ROOT/workdirs/<pr>/result.json` per task — written by S4 (`per-pr-iteration.md` Section 2 step 9). All runtime paths use the absolute `$PTA_AGENT_ROOT` (SKILL.md §1) — S4 wrote these files with the same root while running inside the fork clone, so S5-S6 must read them with the same absolute root, never a relative `.pta_adapt_agent`.
3. **Weekly report**: `.pta_upstream_watch/report_<date>.md` — module Output validation plans (Layer 1-4 test lists) and the Baseline Status table (tag + commit; the commit is the `<baseline.commit>` diff base).
4. **Task plan**: `$PTA_AGENT_ROOT/plan_<week>.md` — the branch names per row (S5-S6 never modify the plan; it is consumed read-only).
5. **Tools and machine state**: `tools/report_gen.py` in the pta-adapt-agent repo; the fork clone at `$PTA_TORCH_FORK_DIR` (from `$PTA_AGENT_ROOT/build_cmd.sh`) for the branch queries of Section 4.

**Entry gate**: S5 starts only when S4 handed control — `baseline.status == "BASELINE_READY"` AND no execution task record (task_type ∈ {ADAPT, TEST_ENABLE, BACKPORT}) has `status: "in_progress"` (an in_progress execution row means S4 did not finish its loop; stop and ask the orchestrator, UNKNOWN per `failure-and-gate.md` Section 7.3). The single exception: `baseline.status == "BASELINE_FAILED"` — then no S5 merge happens and S6 emits the baseline-failure report branch (Section 3.4).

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

Load `$PTA_AGENT_ROOT/workdirs/<pr>/result.json` for the task. A missing file while the task record claims `done` or `in_progress` is a state inconsistency — stop and ask the orchestrator (UNKNOWN, `failure-and-gate.md` Section 7.3); the report generator itself renders a missing result as "not executed this round" without failing (verified by the Section 6 drill). Write to the task record:

- `status` — the merged outcome: `done` when `result.json.status == "done"` and no failing test in `tests.summary`; `deferred` when the record is already deferred (S4 wrote it); `failed` only for a degraded P0/P1 failure record (`failure-and-gate.md` Section 3 row 3). Only the five status values of `failure-and-gate.md` Section 5 are ever written.
- `attempts` — `result.json.attempts`.
- `result` — the result.json object, extended with `validation` (the Section 2.1 evidence).
- `notes` — the finalized notes (flaky verdicts, layer gaps, deferral reasons, remaining work).

The task record in state.json is the source of the BLOCKED marker: `report_gen.py` decides it from the TASK RECORD (`status == "deferred"`, or `attempts >= max_attempts` with `status != "done"`), NOT from the workdir result file. Keep the record and the result.json consistent — a deferred record with a stale result.json status is a rendering error, not a tool bug.

Never modify the plan file; never push.

## 3. S6 — Merged Report Generation

Run the generator (from the pta-adapt-agent repo root; create the reports directory first — `report_gen.py` writes `--out` directly and does not create parents):

```bash
cd "<pta-adapt-agent>"
mkdir -p "$PTA_AGENT_ROOT/reports"
python tools/report_gen.py \
  --state "$PTA_AGENT_ROOT/state.json" \
  --workdir "$PTA_AGENT_ROOT/workdirs" \
  --out "$PTA_AGENT_ROOT/reports/report_<date>.md"
```

- `<date>` — the week key in state.json (the same stamp as the plan file, e.g. `2026-08-16`); the tool renders the max week key.
- `--state` and `--out` are required; `--workdir` defaults to `.pta_adapt_agent/workdirs` (tool fallback; S6 always passes the absolute `$PTA_AGENT_ROOT/workdirs`).
- The tool renders the four required sections — the task overview table (columns: task / PR / priority / type / status / attempts), the per-task detailed results, the observe/do-not-sync list (rows with task_type ∈ {OBSERVE, DEFER, FOLLOW} — the non-execution rows of `../reference/action-task-mapping.md`), and the branch list — plus the closing safety note (the agent does not push; a human pushes after review). The report is rendered in Chinese; this skill file is English.

Then append, in this order:

### 3.1 BLOCKED recommendations

For every BLOCKED line the tool rendered (task record `deferred`, or `attempts >= max_attempts` with `status != "done"`): append below that task's rendered entry the human intervention point, as a line in the same style as the tool's rendered BLOCKED line (bold marker + content, in the report language):

```text
<human-intervention marker>: <remaining work from the task's notes, per-pr-iteration.md Section 5>
```

- The recommendation comes from the records only: the remaining-work text S4 wrote into the task's `notes`; when the notes carry only a deferral reason, use it; extend it by a matching `failure_memory` solution when one exists (`failure-and-gate.md` Section 6 — memory entries are visible to S5-S6 for the BLOCKED/human-attention markers).
- The marker text is the report-language phrase for "human intervention" (the tool already renders the report in that language); when the notes are empty and no memory entry matches, append the generic report-language marker stating that manual confirmation is required — never invent technical content beyond the records.

### 3.2 RESOURCE_BLOCKED marker

For a task whose result.json carries `tests.resource_blocked == true` (`failure-and-gate.md` Section 3 row 5): append below that task's rendered entry the marker with the resource reason S4 recorded (`per-pr-iteration.md` Sections 3.2/3.3).

### 3.3 Layer evidence blocks

For every task whose record carries `result.validation` (Section 2.1): insert the layer evidence block below that task's rendered entry — between the task's rendered lines and the next task heading, or the observe/do-not-sync heading. Anchor by the task id heading the tool rendered.

### 3.4 Baseline-failure and safety-boundary branches

- `baseline.status == "BASELINE_FAILED"` (never recovered in S3): no S5 merge happened. Generate the report (all tasks render as not executed) and append a baseline-failure section with the ROOT_CAUSE from the `failure_memory` baseline entry (`root_cause` + `log` path) and the human-intervention note (`baseline-and-build.md` Section 6). No automatic retry.
- A safety-boundary violation was flagged during the run: append a safety-boundary section recording the violation (`failure-and-gate.md` Sections 3 row 7 / 7.2). No further work until a human resolves it.

### 3.5 Held-row marker (PTA master test gap)

For every task whose plan row stayed in the "Held for human review" section for the whole run (never released at the plan review), append below its rendered entry the held marker: the missing-file list and the report-language phrase stating that human confirmation is still required before the task can execute. The content comes from the task record's `notes` only — never invent gap paths that S1-S2 did not record. Released rows render normally (their notes carry the release record).

## 4. Branch Cleanup

Lists everything, deletes NOTHING. S5-S6 performs no branch deletion, no checkout, no reset — only read-only git queries. The ONLY branch deletion anywhere in the run is S4's leftover-branch cleanup of the SAME task before re-running that task's work unit (`failure-and-gate.md` Section 6 rule 2); it never happens in S5-S6.

1. **List**: `git -C "$PTA_TORCH_FORK_DIR" branch --list 'adapt/*'` — every local adapt branch.
2. **Diff stat**: for each branch, record the summary against the baseline — `git -C "$PTA_TORCH_FORK_DIR" diff --stat <baseline.commit>..<branch>` — the summary line (files changed / insertions / deletions).
3. **Cross-check**: every `adapt/*` branch from step 1 appears in the report's branch list (append a row for any missing — e.g. `adapt/<week>/baseline_upgrade`, which has no task record); every branch the report lists exists locally. A listed branch missing locally, or a local branch missing from the report, is an inconsistency — stop and ask the orchestrator.
4. **Delete nothing. Push nothing.**

## 5. Human Review Handoff

The ONLY human approval point of the whole weekly run is the final report + the branch diff (`failure-and-gate.md` Section 6 rule 6). The agent never pushes, never merges, never creates a PR (rule 1). S5-S6 ends by presenting to the human:

1. The merged report: `$PTA_AGENT_ROOT/reports/report_<date>.md`.
2. The branch list with diff stats (Section 4).
3. The per-branch diff for review: `git -C "$PTA_TORCH_FORK_DIR" diff <baseline.commit>..adapt/<week>/<pr>_<priority>`.

After approval, the HUMAN executes the pushes. Reference commands — one per branch in the branch list, `<remote>` being the fork's remote the human configured:

```bash
# HUMAN-EXECUTED — review the report and the branch diffs first; the agent never runs these.
git -C "$PTA_TORCH_FORK_DIR" push <remote> adapt/<week>/<pr>_<priority>
```

Merging and PR creation are human steps as well. The agent's deliverable for the week is the local branches plus the verification report — nothing more.

## 6. Dry-run / Self-check

The dry-run of this stage IS the report drill: run the generator against the fixture state with an absent workdir — the tool must render every row from the task records and exit 0:

```bash
cd "<pta-adapt-agent>"
python tools/report_gen.py --state tools/tests/fixtures/state_sample.json --workdir tools/tests/fixtures/workdirs_sample --out <any path>
```

Verify the rendered output: all four sections present; the deferred task (record `deferred`, attempts 3/3, notes "hccl init failed 3x") renders the BLOCKED line with the notes carried; the OBSERVE row renders under the observe/do-not-sync section; the closing safety note (the agent does not push; a human pushes after review) is present. The fixture state contains in_progress / OBSERVE / deferred rows and NO `done` task — the drill validates the rendering contract for every row type, not a complete week.

Self-check checklist — every item must hold before the weekly run hands the week to a human:

1. S5 ran only after the entry gate passed (baseline READY, no in_progress execution row); on BASELINE_FAILED the Section 3.4 failure branch was used instead (Section 1).
2. Every execution task's result.json was merged into its task record — status / attempts / result / notes; validation evidence recorded per §12 Layer 1-4 with results and classifications (Section 2).
3. Layer ordering held: no Layer 4 evidence after a Layer 1 verdict; no HCCL result passed as an NCCL reference; skips recorded as gaps (Section 2.1).
4. The report was generated by the exact invocation with `--out "$PTA_AGENT_ROOT/reports/report_<date>.md"`; all four sections and the closing safety note are present (Section 3).
5. Every BLOCKED row carries a recommendation from the records (notes / failure_memory); every resource-blocked result carries the RESOURCE_BLOCKED marker (Sections 3.1/3.2).
6. Branch cleanup listed every `adapt/*` branch with its diff stat and deleted NOTHING; no push was executed; the report and the local branches are consistent (Section 4).
7. The human handoff names the report path, the branch list, and the reference push commands labeled HUMAN-EXECUTED; the only approval point is the report + branch diff (Section 5).
8. This file contains no CJK characters (English-only skill text).
9. Every never-released held row carries the held marker with the recorded gap list; no invented gap content (Section 3.5).

If any check fails, fix the state (or escalate per the referenced section). Only a passing S5-S6 closes the week.
