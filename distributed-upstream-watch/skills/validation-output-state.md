---
name: validation-output-state
description: Weekly scan stage 7 — validation layers, output, persistent state, dedup, weekly report format (incl. PR change classification), reasoning example, deployment contract, local invocation, GitHub collection, state update, failure handling, quality bar
---

# Validation, Output, and State

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §23 Validation Strategy (Layer 1-4)
- §24 Recommended PTA Validation Output
- §25 Persistent State
- §26 Deduplication
- §27 Weekly Report Format (three-part hierarchy; contains the PR Change Classification section)
- §28 Example Reasoning Pattern
- §29 Local Deployment Contract
- §30 Recommended Local Invocation
- §31 Recommended GitHub Collection Procedure
- §32 Local State Update Rules
- §33 Failure Handling
- §34 Quality Bar

## Cross-reference

The PR Change Classification section of the §27 weekly report format uses the path-to-module table in `reference/path-to-module.md`.

---

# 23. Validation Strategy

For selected PTA follow-up work, validate in layers.

## Layer 1 — Python / Mock

Use for:

```text
schedule branching
P2P grouping
API signatures
test decorators
control flow
```

## Layer 2 — CPU / Gloo

Use for backend-independent semantics.

## Layer 3 — CUDA / NCCL

Use as upstream reference when behavior depends on:

```text
GPU stream
ProcessGroupNCCL
NCCL
CUDA event
```

## Layer 4 — NPU / HCCL

Validate:

```text
2-rank minimum
4/8-rank when topology matters
sync path
async path
group lifecycle
timeout/error path
correctness
memory
stream ordering
```

Never jump directly to Layer 4 if Layer 1 already proves testcase/baseline mismatch.

---

# 24. Recommended PTA Validation Output

For each P0/P1 item, produce:

```text
Reference environment:
PyTorch version:
CUDA/NCCL result:

PTA environment:
torch version:
torch_npu version:
CANN version:
HCCL version:
device:

Tests:
1.
2.
3.

Expected:
Actual:
Classification:
```

---

# 25. Persistent State

For local deployment, maintain:

```text
.pta_upstream_watch/
├── state.json
├── capability_matrix.yaml
├── pr_notes/
│   ├── 123456.md
│   └── 123457.md
├── deep_analysis/
│   ├── 123456.md
│   └── 123457.md
├── checkouts/
│   └── torch_npu/
└── reports/
    └── YYYY-MM-DD.md
```

Example `state.json`:

```json
{
  "last_scan_end": "",
  "pta_branch": "",
  "torch_baseline_tag": "",
  "torch_baseline_commit": "",
  "torch_npu_checkout": "",
  "seen_prs": {},
  "watchlist": []
}
```

For every tracked PR retain:

```text
last_seen_state
last_seen_commit
priority
pta_action
pta_owner
target_pta_release
dependency_prs
introduced_version
last_reported_at
test_file_gap          (list of test-scope files missing from PTA master; Stage 2.5)
test_file_gap_unknown  (true when an existence check failed - fail-safe: treated as a gap)
deep_analysis          (object: status / analyzed_at / depth; Stage 6.5 — present once analyzed)
```

`seen_prs`, `watchlist`, and `pr_notes` contain merged PRs only; open PRs are never persisted.

Re-report an old PR only if:

```text
its code changed materially
its tests changed materially
its priority changed
a dependency merged
release target changed
PTA action changed
main semantic evolved
```

---

# 26. Deduplication

Deduplicate by:

```text
PR number
merge commit
feature semantic
```

Do not repeatedly list the same PR every week without explaining what changed since the previous report.

For unchanged watchlist items, use:

```text
NO_MATERIAL_CHANGE
```

and keep them concise.

---

# 27. Weekly Report Format

Every run must output this structure. The report body is Chinese. Structural headings are bilingual: `<Chinese title> (<English anchor>)` — the parenthesized English token is the parsing anchor for downstream skills (pta-adapt-agent keys on it) and MUST be exact and unchanged week over week; the Chinese title mirrors the previous report's rendering (any natural concise Chinese when none exists). Never renumber, rename, or drop an anchor. Three H2 parts, in this order: Overview, Module Analysis, Cross-module Conclusions.

Canonical worked example: the repo's `.pta_upstream_watch/report_2026-08-16.md` realizes this format end to end and is the reference instance of the rules below (2026-09-05 full-window edition, 48 merged PRs). When the report evolves first, align this section in the same change — the contract and the canonical report stay in sync.

Skeleton (Chinese titles shown as placeholders; anchors are literal):

```markdown
# <Chinese report title> (<scan window>)

> REPORT_STATUS: SUCCESS(<production summary>)

## <Chinese> (Overview)

### <Chinese> (Executive Summary)
### <Chinese> (Baseline Status)
### <Chinese> (Scan Statistics)

## <Chinese> (Module Analysis)

### <Module heading>                          (one H3 per module with changes this week)
#### <Chinese> (Input)
#### <Chinese> (Output)

## <Chinese> (Cross-module Conclusions)

### <Chinese> (Test File Gaps)
### <Chinese> (Final Weekly Actions)
### <Chinese> (PR Change Classification)
```

Every report carries the `REPORT_STATUS` meta line directly under the H1 title. On a successful run it reads `REPORT_STATUS: SUCCESS(...)`; the parenthetical is a compact production summary restating: the enumeration source and funnel counts (window closed base:main → membership pass → scope-excluded (test N / backend N / docs N) → merged / unmerged excluded), the merge-verification rule actually applied (merge_commit_sha non-null + commit exists on pytorch main) whenever it is non-obvious, the open / closed-without-merge non-persistence statement, and any corrections to earlier reports or drafts. Failure tokens are §33's (`REPORT_STATUS=PARTIAL`, `VERSION_STATE=UNKNOWN`). The funnel counts and correction bullets recur, summarized, in Scan Statistics and the Executive Summary.

Module H3 headings carry no anchor parens: jargon modules keep their technical names verbatim (c10d / ProcessGroup, DCP / Checkpoint, DTensor / DeviceMesh, FSDP / FSDP2, Pipeline Parallel, symm_mem, Elastic / Rendezvous, RPC); common-noun modules render in Chinese (Test Infrastructure, Misc).

Canonical module set and order (list ONLY modules with changes this week; a module with no change gets no section):

```text
c10d / ProcessGroup
Test Infrastructure
DCP / Checkpoint
DTensor / DeviceMesh
FSDP / FSDP2
Pipeline Parallel
symm_mem
Elastic / Rendezvous
RPC
Misc: Mechanical Refactors and Scan Exclusions
```

Adjacent modules with only a few changes in a light week may share one H3 section, headed by the involved module names joined with " / " and placed at the position of the first named module — the canonical report merged its Elastic, Rendezvous, RPC and small distributed-tools changes (memory tracker, flight recorder, profiler adaptation) into one `Elastic / RPC / Distributed Tools` section. A jargon pair may shorten to its active half: a DTensor-only week renders the section as `DTensor` alone. A module with no change gets no section at all.

Assignment rule: by the path-to-module table ([reference/path-to-module.md](../reference/path-to-module.md)). A test-infrastructure PR whose subject under test is a single module may be filed under that module when the deep dive concerns the module itself; otherwise it goes to Test Infrastructure. Mechanical refactors and scan-excluded items go to Misc (Chinese rendering: the mechanical-refactors-and-scan-exclusions module). The Misc section also carries the noise-filtered exclusions as context lists: path-gate failures (non-members), §3.0.1 scope exclusions (test-only / non-CUDA-backend-only / docs-only names), and unmerged removals.

## Overview subsections

- **Executive Summary** — up to 9 bullets, in this order: (1) window-coverage statement — total merged distributed PRs in the window, the count of scope-excluded PRs (§3.0.1), plus the count of unmerged in-scope members excluded from the report; (2)-(5) one bullet per priority P0/P1/P2/P3, each breaking down into per-category groups with concrete PR lists (the P1/P2/P3 bullets state category counts and reasons; the P3 bullet closes with the NO_ACTION verdict); (6) highest-impact semantic change with its torch_npu/HCCL consequence in one line; (7) report-scope or method correction note — only when a previous report/draft is corrected or out-of-window tracked PRs are deferred to future reports; (8) baseline warning — PTA baseline tag/date, lead of upstream main, and the statement that no window PR may be synchronized standalone; (9) PTA master missing-test-file count (PR count and level split, cross-ref Test File Gaps).
- **Baseline Status** — the table exactly as before (PTA branch / torch baseline tag / torch baseline commit / upstream target / current upstream release / upstream-community main-branch latest commit / scan window / scan method — the row states Stage C as path gate ∧ scope exclusion (§3.0.1) / baseline lag and alignment). Row labels render in the report language, mirroring the previous report's rendering — except `torch baseline tag`, which stays in English verbatim: its row format is machine-parsed by pta-adapt-agent `tools/env_check.py` and MUST NOT change.
- **Scan Statistics** — first a single funnel table: window closed base:main enumeration (Stage A source named) → membership pass (§3.0) → scope-excluded (§3.0.1, sub-counted test / non-CUDA backend / docs) → merged (merge_commit_sha non-null + commit exists; row bolded) → unmerged in-scope members excluded, listed in the row → P0/P1/P2/P3 counts → bold total row equal to the merged count. No separate per-stage A/B/C/D count rows and no previous-week-dedup / new-analysis rows: scope accounting is window-only (a PR closed inside the window counts once; earlier-merged PRs still tracked are deferred to future reports through the Watch next block, never subtracted here). Then a by-area breakdown table keyed on the module set used in Module Analysis (each row: area name, count, and its PR list — test-metadata maintenance may show as its own area), then a closing counting-conventions note restating the definitions (window = closed date in window, base:main, §3.0 hard gate incl. §3.0.1 scope exclusions, merge rule, unmerged excluded from totals).

## Module Analysis subsections

Each module H3 contains exactly two H4 subsections — the per-module cause-effect pair:

### The Input H4 (`<Chinese> (Input)`) — upstream changes this week

- One PR table (old Important-PR-Lifecycle columns minus the Area column — the module heading carries it):

```markdown
| Priority | PR | State | Introduced | Implementation files | Test files |
|---|---|---|---|---|---|
```

Rows are sorted P0 → P3 and the table carries the module's whole week, P3 metadata/maintenance and mechanical rows included as ordinary rows — they are never silently dropped. State always shows the merge date: `merged MM-DD` (the canonical report renders the date only, e.g. `merged 08-11`); a legacy PR re-commanded by Final Weekly Actions reads `merged <date> (legacy carry)`.

- Below the table, one bullet per PR or per family: `- #PR / #PR...: <what changed in one line>` — same-family PRs group under one bullet (a three-PR fd-leak fix series is one line; the P3 hw_classification batch is one family bullet). Full stories get the old Feature-Evolution field lines: origin PR / introduced in / baseline behavior / new upstream behavior / exists in PTA baseline (YES / NO / PARTIAL) / PTA gap.

### The Output H4 (`<Chinese> (Output)`) — PTA conclusions

Each conclusion opens with a `- #PR(...):` line naming the PR — a parenthetical qualifier when the context differs from the module heading (e.g. the canonical report's `#193023` marked as the week's only P0); a conclusion that spans PRs names every PR (`#192619/#192292/#191464`). P0/P1 conclusions then expand into the label lines below; P2/P3 conclusions compress to a single line (`- #PR: ACTION——<why it suffices>;#PR Marker: ...`) when nothing needs expansion. Include ONLY the lines that apply — never write an empty filler block:

```text
PTA impact:                    (incl. PU1/backend impact and ProcessGroupHCCL contract impact,
                                 backend registration prerequisites)
Deep dive:                     (P0/P1 PRs — compact summary: motivation, old/new behavior, the change,
                                 exists-in-baseline, affected-module and pre-check lines, rendered as
                                 nested lines, each with its own label; the full deep-dive
                                 argumentation lives in the stage 6.5 deep-analysis file and is never
                                 duplicated here)
Deep analysis:                 (P0/P1 PRs — link `deep_analysis/<PR>.md` (path relative to
                                 `.pta_upstream_watch/`) to the stage 6.5 deep-analysis file
                                 ([skills/deep-analysis.md](deep-analysis.md)); required
                                 whenever the file exists; append the non-SUCCESS status token,
                                 e.g. `deep_analysis/<PR>.md (SOURCE_ACCESS_BLOCKED)`)
Impl↔test dependency:          (test file ↔ required semantic PR row)
Backport decision:             (decision + minimal coherent backport set)
Validation:                    (Layer 1-4 lists — pta-adapt-agent's --tests source; the realized label
                                 is `Validation:`, one word)
Marker:                        (`PTA_MASTER_TEST_GAP` when the PR appears in Test File Gaps)
Trigger note:                  (only for trigger-gated conclusions — the event that upgrades the action,
                                 e.g. a backend-registration decision or a baseline upgrade)
```

Baseline-drift verdicts surface inside `PTA impact:` / `Backport decision:` text when they apply; there is no standalone drift label line.

## Cross-module Conclusions subsections

- **Test File Gaps** — the missing-test-file section rules (unchanged from the pre-restructure §7.5): the dual-reference Stage 2.5 source note, the missing-test-file table (`| PR | Missing test files | In Final Weekly Actions | Check unknown |`), the files-complete note, the closing statement (report language) that missing-file PRs need developer manual review and a second human review before the report is imported into pta-adapt-agent, and the all-files-complete fallback line for weeks with nothing missing. Missing-file rows may group PRs (`#192619 / #192292`) or an entire P3 batch under one summary row that names every PR. The `In Final Weekly Actions` cell mirrors the previous report's rendering: the yes token + `(item N)` when the row's PR is a numbered Final Weekly Actions item, otherwise the no token + a parenthetical ruling level (monitor / DO_NOT_SYNC / NO_ACTION); `Check unknown` marks rows whose existence check failed (fail-safe: treated as missing). The files-complete note names every PR explicitly confirmed present, grouped by rationale — module Output rows carry the same files-complete verdict as a short suffix naming the present file(s). Row marker scope: every affected row elsewhere in the report (module Input/Output entries, Do-not-sync List, Final Weekly Actions items, PR Change Classification) carries the token `PTA_MASTER_TEST_GAP`; a Final Weekly Actions item for a missing-file PR MUST contain the token in its item text.
- **Final Weekly Actions** — ends the report's analysis with exactly the three blocks, content contract unchanged:

```text
PTA actions this week:

1. ...

Do-not-sync list:

1. ...

Watch next:

1. ...
```

The action section must contain concrete engineering work. Every numbered item in all three blocks opens with a bold category tag naming the work type. An action item states the engineering work, names its PR(s), gives the action verdict, and carries inline `PTA_MASTER_TEST_GAP` marker text with the missing-file parenthetical when the PR is a gap. The `Do-not-sync list:` block lists: testcases too new for the current baseline, middle PRs of incomplete stacks, NCCL-only features with no generic contract impact, tests whose semantic dependency is unknown, closed/unmerged experimental PRs — each entry closes with its ruling reason. The `Watch next:` block carries the trigger-gated tracking (a PR whose action waits on a trigger — baseline upgrade, dependency merged, release branch cut (planning signal only), test enabled for PrivateUse1, API stabilized, torch_npu checkout available (re-run stage 6.5 deep analysis for a blocked P0/P1)); each entry states the trigger event and the actions it fires; it is NOT a task assignment and never contains open PRs, but it does carry deferred out-of-window tracked PRs and the unmerged in-scope members that a later scan picks up once merged. There are NO standalone do-not-sync or watchlist sections in the report — these blocks inside Final Weekly Actions are their only carrier.
- **PR Change Classification** — the old classification rules verbatim: covers every in-scope PR named anywhere in the report (scope-excluded PRs never reach this table — they appear only in the funnel and the Misc context list); classification must come from the GitHub API files payload via the path-to-module table, never guessed from the title. The section opens with a scope sentence — what the table covers, this week's in-scope PR count, and the rules: non-testing `torch/` files = native code, `test/` and `torch/testing/_internal/` files = test cases, both present = both — closed by a bold inline counts sentence in the report-language categories (native-only / both; the interface-declaration-only category — `.pyi` / build-only — appears only when present), mirroring the previous report's wording. Table `| PR | Priority | Module | classification |`, where the last column holds that verdict (header and cells in the report language, mirroring the previous report) and the Module column shows the module from the path-to-module table with a parenthetical qualifier when useful (`c10d (functional)`, `test_infra (hw_classification)`, `DCP (test)`). Closes with a PTA-observation paragraph in the native-only / both reading order, with the four-question check cross-ref.

The pre-restructure section numbers (§1-§17) map to the new locations per `docs/superpowers/specs/2026-08-26-weekly-report-restructure-design.md` §4.

---

# 28. Example Reasoning Pattern

Suppose a test contains:

```text
test_all_irecv_dispatched_individually
```

with assertions:

```text
mock_batch.assert_not_called()
mock_irecv.call_count == 3
```

PTA environment:

```text
torch == <torch_baseline_tag>
```

PTA loaded implementation:

```text
_batch_p2p(...) -> dist.batch_isend_irecv(p2p_ops)
```

Required analysis:

```text
Assertion semantic:
all irecv -> individual dispatch

Baseline behavior:
all irecv -> batch_isend_irecv

New upstream behavior:
all irecv -> individual dispatch

Introduced:
PR #<id>, upstream version <version>

Real HCCL executed:
NO, communication is mocked

Classification:
FEATURE_TEST
TESTCASE_TOO_NEW_FOR_BASELINE

PTA action:
Do not debug ProcessGroupHCCL.
Locate the upstream PR introducing the new _batch_p2p behavior.
Either restore the baseline testcase,
or backport implementation + testcase together.
```

This pattern must be reused whenever testcase and implementation versions drift.

---

# 29. Local Deployment Contract

This skill is intended to be callable from a local agent, CLI wrapper, cron job, or scheduled workflow.

The runner should provide or make available:

```text
GitHub API or gh CLI
network access
git
optional local pytorch checkout
optional local PTA/torch_npu checkout
persistent working directory
```

Recommended environment variables:

```text
PTA_BRANCH
PTA_TORCH_BASELINE_TAG
PTA_TORCH_BASELINE_COMMIT
PTA_TORCH_NPU_DIR
PYTORCH_REPO
PTA_REPO
REPORT_DIR
STATE_DIR
```

Recommended defaults:

```text
PYTORCH_REPO=pytorch/pytorch
REPORT_DIR=.pta_upstream_watch/reports
STATE_DIR=.pta_upstream_watch
```

---

# 30. Recommended Local Invocation

Manual run:

```bash
agent run pta-pytorch-distributed-upstream-watch
```

or adapt to the local agent framework.

Weekly cron example:

```cron
30 14 * * 5 cd /path/to/workspace && agent run pta-pytorch-distributed-upstream-watch
```

Timezone must be configured by the host or scheduler.

Recommended timezone:

```text
Asia/Shanghai
```

---

# 31. Recommended GitHub Collection Procedure

If using `gh`, collect candidate PRs first.

Use merged queries only — never query open or recently-updated PR sets.

Example:

```bash
gh search prs --repo pytorch/pytorch --merged ">=$(date -d '8 days ago' +%Y-%m-%d)" --base main --json number,title,mergedAt,url
```

All merged queries must target base main; for every hit, re-check the merged date and base branch. Then refine using distributed keywords/labels.

For every selected PR:

```bash
gh pr view <PR> --repo pytorch/pytorch --json number,title,body,labels,files,commits,mergeCommit,mergedAt,url
```

For diff:

```bash
gh pr diff <PR> --repo pytorch/pytorch
```

For semantic confirmation, use local git tags/branches whenever possible.

Examples:

```bash
git show <torch_baseline_tag>:torch/distributed/pipelining/schedules.py
git show <upstream_target_tag>:torch/distributed/pipelining/schedules.py
git show origin/main:torch/distributed/pipelining/schedules.py
```

Do not rely only on PR descriptions when semantic confirmation can be obtained from source.

---

# 32. Local State Update Rules

At the end of a successful run:

1. save the report to:

```text
.pta_upstream_watch/reports/YYYY-MM-DD.md
```

2. update:

```text
last_scan_end
seen_prs
watchlist
baseline
```

3. retain P0/P1 PR notes under:

```text
.pta_upstream_watch/pr_notes/<PR>.md
```

and P0/P1 deep-analysis files (stage 6.5) under:

```text
.pta_upstream_watch/deep_analysis/<PR>.md
```

4. do not advance `last_scan_end` if the scan failed before candidate collection completed.

---

# 33. Failure Handling

If GitHub access fails:

```text
REPORT_STATUS=PARTIAL
```

and state exactly which searches were not completed.

If a version tag/branch is missing:

```text
VERSION_STATE=UNKNOWN
```

Do not invent the version behavior.

If a PR dependency cannot be reconstructed:

```text
UNKNOWN_DEPENDENCY
DO_NOT_SYNC
```

If a testcase semantic cannot be tied to an implementation change:

```text
UNKNOWN_SEMANTIC_ORIGIN
```

and escalate for manual review.

---

# 34. Quality Bar

A successful weekly run must let a PTA maintainer answer without reopening every upstream PR:

```text
What changed upstream?
Why does it matter?
Which PR introduced the implementation?
Which PR introduced the testcase?
Does our baseline contain the expected behavior?
What must PTA implement?
What testcase will newly run on NPU?
What should be backported?
What should not be synchronized?
What must be validated on HCCL this week?
Can a PTA developer start adaptation from the deep-analysis file alone?
Is every torch_npu claim in a deep-analysis file backed by source actually read?
Does every proposed test function state what it validates and why existing tests do not cover it?
```

A report that only summarizes PR bodies is incomplete.

A report that does not inspect changed tests is incomplete.

A report that does not compare the PTA baseline against the upstream target version is incomplete.

A report that does not identify implementation ↔ testcase dependency is incomplete.

A report that does not end with concrete PTA actions is incomplete.
