---
name: output-and-report
description: PTA adapt agent stages S5-S6 — per-task wrap-up validation aligned with the weekly report's Layer 1-4 (what ran per layer, result, classification), merging workdir results back into state.json, generating the week's report folder with report_gen.py — the weekly summary report plus one test-handover document per execution task (S6-FILL slots filled by the agent; BLOCKED / RESOURCE_BLOCKED / held markers and human recommendations inserted into the document's transfer-notes section), branch cleanup that lists adapt branches and diff stats but deletes nothing, and the human review handoff with reference push commands that only a human executes
---

# Output and Report (S5-S6)

S5-S6 close the weekly run. S5 wraps up every task: per-task validation evidence aligned with the weekly report's module Output validation plans (Layer 1-4), then the workdir results are merged back into `state.json`. S6 generates the week's report folder — the weekly summary report plus one test-handover document per execution task — fills the agent slots in the documents, inserts the BLOCKED recommendations and any RESOURCE_BLOCKED markers into the documents' transfer-notes sections, lists the local branches with their diff stats (deleting nothing), and hands the week to a human at the single approval point: the report folder + the branch diff. If any rule below is ambiguous, stop and ask the orchestrator — never invent a result, a recommendation, or a git action.

## 1. Input

Resolve all inputs before acting. Missing input = stop, do not close the week.

1. **Adapt-agent state**: `$PTA_AGENT_ROOT/state.json` — the task records of the week (`weeks[<week>].tasks`; schema sample: `tools/tests/fixtures/state_sample.json`), the `baseline` object, `known_issues`, and `failure_memory`.
2. **Workdir results**: `$PTA_AGENT_ROOT/workdirs/<pr>/result.json` per task — written by S4 (`per-pr-iteration.md` Section 2 step 8). All runtime paths use the absolute `$PTA_AGENT_ROOT` (SKILL.md §1) — S4 wrote these files with the same root while running inside the fork clone, so S5-S6 must read them with the same absolute root, never a relative `.pta_adapt_agent`.
3. **Weekly report**: `.pta_upstream_watch/report_<date>.md` — module Output validation plans (Layer 1-4 test lists), the Baseline Status table (tag + commit; the commit is the `<baseline.commit>` diff base), and the per-PR module Input/Output rows that the Section 3.1 slot filling reads.
4. **Task plan**: `$PTA_AGENT_ROOT/plan_<week>.md` — the branch names per row (verify-handling rows carry `—`; S5-S6 never modify the plan; it is consumed read-only).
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
- `notes` — the finalized notes (flaky verdicts, layer gaps, deferral reasons, remaining work), authored in the canonical format below.

**Notes format — 《PR 测试移植与验证小结》 (execution tasks only).** The task `notes` is the single source of the rendered summary block: for every execution task (ADAPT / TEST_ENABLE / BACKPORT — including a gated row that never executed) the tool renders the heading `**PR 测试移植与验证小结**` followed by the notes verbatim. Author the notes as exactly these four sections, in this order, each introduced by its literal label on its own line, blank lines between sections, `- ` bullets inside; start the body directly with the first label (never repeat the heading):

```text
【处理结论】
- 上游更新：<what the PR adds/changes; landed commit + date; in-baseline or not>
- 处理方式：<verify / adapt / TEST_ENABLE / BACKPORT, and why that handling>
- 结论：<verdict — 自验通过 / 自验未通过 / 未执行(门控原因) / 自验未完成(已阻塞,原因); pass counts when run>

【用例移植与结果】
- <per layer (Layer 1-4 order): test path, ported verbatim vs adapted, what it asserts>
- 结果：pass=<n> fail=<n> skip=<n> error=<n>，crash=...，pytest_rc=...；junit: workdirs/<pr>/junit/junit_results.xml
- skip 说明：<per skip: the upstream gate / missing dependency — a skip is a layer gap, never a failure>

【关键适配与踩坑排查】
- <symptom> → 根因：<root cause> → 处理：<fix>   (one bullet per issue; "无（...）" when none)

【产物路径与补充说明】
- patch / 分支（commit @ ref, base, 本地未推送 — or 无 for verify）/ 结果 workdirs/<pr>/result.json / remaining gaps
```

Rules:

- Preserve every key fact: test names, counts, error codes, commit hashes, patch line counts, paths — restructure, never drop.
- A gated execution row keeps all four sections: gating reason in 【处理结论】, planned use cases in 【用例移植与结果】, "无" in 【关键适配与踩坑排查】, planned branch + 尚未创建 in 【产物路径与补充说明】.
- Non-execution tasks (OBSERVE / DEFER / FOLLOW) do NOT get the block: their `notes` is a single Chinese line — `<source category>: <what the PR changes>; <impact verdict>; 不进入 S4。`

The task record in state.json is the source of the BLOCKED marker: S6 decides it from the TASK RECORD (`status == "deferred"`, or `attempts >= max_attempts` with `status != "done"`), NOT from the workdir result file. Keep the record and the result.json consistent — a deferred record with a stale result.json status is a rendering error, not a tool bug.

Never modify the plan file; never push.

## 3. S6 — Week-Folder Generation

Run the generator (from the pta-adapt-agent repo root; the tool creates the week subdirectory under `--out-dir` itself, with parents):

```bash
cd "<pta-adapt-agent>"
python tools/report_gen.py \
  --state "$PTA_AGENT_ROOT/state.json" \
  --workdir "$PTA_AGENT_ROOT/workdirs" \
  --out-dir "$PTA_AGENT_ROOT/reports"
```

- The tool writes the week folder `--out-dir/<date>/` (created if absent, including parents). `<date>` is the week key in state.json (the same stamp as the plan file, e.g. `2026-08-16`; the tool renders the max week key).
- One test-handover document per execution task (`task_type` in {ADAPT, TEST_ENABLE, BACKPORT}), named `report_<date>_<pr>.md`. Non-execution tasks (OBSERVE / DEFER / FOLLOW / DEP_CHECK) get no document.
- The weekly summary report `report_<date>.md` — the task overview table for ALL tasks of the week (status / attempts), the per-task details (result status, branch, test counts, the BLOCKED line for blocked records, the task notes), the observe / do-not-sync list, the branch list, and the closing safety note. It is fully machine-rendered: S6 never edits it — the `S6-FILL` slots, the human-attention markers, and the layer evidence live in the per-task documents (Sections 3.1-3.3).
- `--state` and `--out-dir` are required; `--workdir` defaults to `.pta_adapt_agent/workdirs` (tool fallback; S6 always passes the absolute `$PTA_AGENT_ROOT/workdirs`).
- The tool fills every machine field: the PR link, the baseline environment line, the generation date, the self-verification conclusion from the task-record `status` (done → passed; failed → not passed; deferred → not completed / blocked; pending → not executed this round; in_progress → in progress), the three not-involved comparison rows, the functional-verification table from `result.json` (build status, pass/fail/skip/error counts, failing-test rows), the task notes as their own rendered block — the `**PR 测试移植与验证小结**` heading followed by the task notes for execution tasks, a one-line `备注:` for non-execution tasks — and the attachment line (branch, build log, result path). A verify-handling task (`branch` empty — single test run, no code committed, `build: "n/a"`) renders the no-code-change attachment and the no-code-change file-list slot instead of the branch diff.
- The tool leaves two kinds of explicit gaps in each per-task document, both visible in the rendered text:
  - **`S6-FILL` slots** — bracketed markers carrying the ASCII token `S6-FILL`; S6 fills every one (Section 3.1) before the handoff. The Section 6 self-check greps for the token — it must be gone from every document.
  - **human placeholders** — the requirement link, the requirement owner, the transfer person / verifier, and the upstream-PR link. These are for the human reviewer; the agent NEVER fills them.
- The rendered reports are in Chinese; this skill file is English.

### 3.1 Slot filling (S6)

Fill every `S6-FILL` slot in the per-task documents from the records only — never invent content. (The weekly summary report carries no slots and is never edited.) In this table, `Section N` refers to a section of the generated document. Slot → source:

| Slot (document location) | Source |
|---|---|
| Header background line; Section 1.1 background; Section 1.2 functional goal; Section 1.3 acceptance | the PR's module Input/Output rows of the weekly report, plus the watch-side per-PR note `.pta_upstream_watch/pr_notes/<pr>.md` when present; the acceptance standard is the upstream test suite passing on NPU, pointing at the Section 3 use cases |
| Section 2.1 file list | `git -C "$PTA_TORCH_FORK_DIR" diff --stat <baseline.commit>..<branch>` — one row per changed file (adapt-handling documents; a verify-handling document renders the no-code-change slot instead) |
| Section 2.2 implementation principle | the weekly report's analysis of the PR + the task record's notes / the failure_memory fix record |
| Header self-verification-environment slot; Section 3.1 env rows (torch_npu / CANN / device) | the `env_check.py` output of this week's run; when a value is unavailable, replace the slot with a human-visible placeholder instead of guessing |
| Section 3.2 prerequisites; Sections 3.3/3.4 use cases | the commands actually executed this week (the `adapt_pr.sh` invocation with its `--tests` path; the `run_tests.py` rerun command); delete the 3.4 section when only one use case ran |
| Section 4.4 layer evidence block | this file's Section 2.1 evidence, inserted below the rendered functional-verification table, before the 4.5 heading |
| Section 4.5 supplementary note | the outcome summary for non-passed conclusions (deferral reason / remaining work from the notes); for a verify-handling task, the statement that no NPU adaptation was needed and no code is submitted (from the task notes / the handling triage) |
| Header test-scope slot; Section 5 test scope | the layer test paths actually run this week |
| Section 5 attachment diff stat | the branch diff stat from this file's Section 4 step 2 (adapt-handling documents only; verify-handling documents render the no-code-change attachment with no diff-stat slot) |

### 3.2 Marker insertion

For every task, insert the following into its document at the stated anchor — content from the records only. `Section N` here refers to the generated document unless a stage file is named.

- **BLOCKED recommendation** (task record `status == "deferred"`, or `attempts >= max_attempts` with `status != "done"`): below the notes block of Section 5 (the rendered `**PR 测试移植与验证小结**` block / `备注:` line), append the human-intervention point — the remaining-work text from the task's `notes`, extended by a matching `failure_memory` solution when one exists (`failure-and-gate.md` Section 6). When the notes are empty and no memory entry matches, append the generic report-language marker stating that manual confirmation is required — never invent technical content beyond the records.
- **RESOURCE_BLOCKED marker** (`result.json` `tests.resource_blocked == true`, `failure-and-gate.md` Section 3 row 5): append the marker with the resource reason S4 recorded (`per-pr-iteration.md` Sections 3.2/3.3) below the notes block.
- **Layer evidence** (this file's Section 2.1): insert the evidence block below the Section 4.4 table, before the Section 4.5 heading — anchor by the headings the tool rendered.
- **Held-row marker** (never released at the plan review): append the held marker below the notes block — the missing-file list and the report-language phrase stating that human confirmation is still required before the task can execute; content from the task record's `notes` only. Released rows render normally.
- **Baseline failure** (`baseline.status == "BASELINE_FAILED"`, never recovered in S3 — no S5 merge happened): append the baseline-failure paragraph to Section 5 of EVERY document generated this week — the ROOT_CAUSE from the `failure_memory` baseline entry (`root_cause` + `log` path) and the human-intervention note (`baseline-and-build.md` Section 6). No automatic retry.
- **Safety-boundary violation** (flagged during the run): append the safety-boundary paragraph (`failure-and-gate.md` Sections 3 row 7 / 7.2) to Section 5 of every document generated this week AND to the handoff message. No further work until a human resolves it.

### 3.3 Edit boundary

Only slot filling and marker insertion are allowed on the generated per-task documents. The weekly summary report is machine-rendered only — never edit it. Never edit a tool-rendered machine field, a human placeholder, or another task's document; never add a document for a non-execution task; never invent a test path, a count, or a recommendation.

## 4. Branch Cleanup

Lists everything, deletes NOTHING. S5-S6 performs no branch deletion, no checkout, no reset — only read-only git queries. The ONLY branch deletion anywhere in the run is S4's leftover-branch cleanup of the SAME task before re-running that task's work unit (`failure-and-gate.md` Section 6 rule 2); it never happens in S5-S6.

1. **List**: `git -C "$PTA_TORCH_FORK_DIR" branch --list 'adapt/*'` — every local adapt branch.
2. **Diff stat**: for each branch, record the summary against the baseline — `git -C "$PTA_TORCH_FORK_DIR" diff --stat <baseline.commit>..<branch>` — the summary line (files changed / insertions / deletions).
3. **Cross-check**: every `adapt/*` task branch appears in its task's document attachment line; every branch listed in a document exists locally; non-task branches (e.g. `adapt/<week>/baseline_upgrade`, which has no task record) appear only in the handoff branch list. A verify-handling task has no branch: its document renders the no-code-change attachment and it appears in no branch list. A task branch missing from its document, a document missing its branch, or a local task branch without a document is an inconsistency — stop and ask the orchestrator.
4. **Delete nothing. Push nothing.**

## 5. Human Review Handoff

The ONLY human approval point of the whole weekly run is the week's report folder + the branch diff (`failure-and-gate.md` Section 6 rule 6). The agent never pushes, never merges, never creates a PR (rule 1). S5-S6 ends by presenting to the human:

1. The week's report folder: `$PTA_AGENT_ROOT/reports/<date>/` — the weekly summary report `report_<date>.md` plus one handover document per execution task (`report_<date>_<pr>.md`), every `S6-FILL` slot filled, the human placeholders left intact.
2. The branch list with diff stats (Section 4).
3. The per-branch diff for review: `git -C "$PTA_TORCH_FORK_DIR" diff <baseline.commit>..adapt/<week>/<pr>_<priority>`.

After approval, the HUMAN executes the pushes. Reference commands — one per branch in the branch list, `<remote>` being the fork's remote the human configured:

```bash
# HUMAN-EXECUTED — review the document set and the branch diffs first; the agent never runs these.
git -C "$PTA_TORCH_FORK_DIR" push <remote> adapt/<week>/<pr>_<priority>
```

Merging and PR creation are human steps as well. The agent's deliverable for the week is the local adapt branches (verify-handling tasks produce none — their result is the test-run conclusion in the report folder) plus the handover-doc set — nothing more.

## 6. Dry-run / Self-check

The dry-run of this stage IS the doc drill: run the generator against the fixture state and fixture workdir — the tool must render the week folder (weekly summary report + one document per execution task) and exit 0:

```bash
cd "<pta-adapt-agent>"
python tools/report_gen.py --state tools/tests/fixtures/state_sample.json --workdir tools/tests/fixtures/workdirs_sample --out-dir <any dir>
```

Verify the rendered output: exactly one week folder (`2026-08-16`) holding the weekly summary report `report_2026-08-16.md` plus exactly three documents (`189863`, `190672`, `191111`) and NO document for the OBSERVE task (`193115`); every template section present; the weekly report carries the overview table with all four tasks, the observe row in the do-not-sync list, the deferred task's BLOCKED line with its notes, and the branch list (the two branch-carrying tasks only); the deferred task renders the blocked conclusion with its notes carried; the in-progress task renders its conclusion; the execution tasks render their notes as the `**PR 测试移植与验证小结**` block (four sections) and the OBSERVE task as a one-line `备注:`; the fixture result (189863) renders the build status and the test counts with the failing-test row; the task without a workdir (190672) renders the not-executed functional-verification row; the verify-handling task (191111, `branch` empty) renders the no-code-change attachment and file-list slot, its weekly detail line carries the tool's no-branch verify marker (no `adapt/...` branch shown), and it appears in no branch list; the human placeholders and the `S6-FILL` slots are present (the drill runs the tool only — the slots stay unfilled by design); the baseline tag renders in both environment tables.

Self-check checklist — every item must hold before the weekly run hands the week to a human:

1. S5 ran only after the entry gate passed (baseline READY, no in_progress execution row); on BASELINE_FAILED the Section 3.2 failure branch was used instead (Section 1).
2. Every execution task's result.json was merged into its task record — status / attempts / result / notes; validation evidence recorded per the module Output validation plan Layer 1-4 with results and classifications (Section 2).
3. Layer ordering held: no Layer 4 evidence after a Layer 1 verdict; no HCCL result passed as an NCCL reference; skips recorded as gaps (Section 2.1).
4. The week folder was generated by the exact invocation with `--out-dir "$PTA_AGENT_ROOT/reports"`; it holds the weekly summary report plus exactly one document per execution task; every `S6-FILL` slot filled and no `S6-FILL` token left in any document; the human placeholders left intact; no document for non-execution tasks (Section 3).
5. Every BLOCKED row carries a recommendation from the records (notes / failure_memory); every resource-blocked result carries the RESOURCE_BLOCKED marker; every never-released held row carries the held marker (Section 3.2).
6. Branch cleanup listed every `adapt/*` branch with its diff stat and deleted NOTHING; every task branch appears in its task document; verify-handling tasks have no branch and no branch-list entry; the doc set and the local branches are consistent (Section 4).
7. The human handoff names the week's report folder, the branch list, and the reference push commands labeled HUMAN-EXECUTED; the only approval point is the week's report folder + branch diff (Section 5).
8. This file contains no CJK characters except the quoted notes-template literals of Section 2.2 (English-only skill text otherwise).
9. No machine field, human placeholder, or other task's document was edited; every slot filled from the records only (Section 3.3).

If any check fails, fix the state (or escalate per the referenced section). Only a passing S5-S6 closes the week.
