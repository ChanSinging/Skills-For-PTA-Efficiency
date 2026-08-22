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
- §27 Weekly Report Format (contains §17 PR Change Classification subsection)
- §28 Example Reasoning Pattern
- §29 Local Deployment Contract
- §30 Recommended Local Invocation
- §31 Recommended GitHub Collection Procedure
- §32 Local State Update Rules
- §33 Failure Handling
- §34 Quality Bar

## Cross-reference

The PR change classification (§17 subsection inside §27 weekly report format) uses the path-to-module table in `reference/path-to-module.md`.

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

Every run must output this structure.

# PTA Distributed Upstream Weekly

## 1. Executive Summary

Maximum 8 bullets.

Include:

```text
P0 count
P1 count
highest-risk semantic change
largest testcase exposure
most important PrivateUse1 change
largest baseline-drift risk
most important backport candidate
top engineering action
PTA master test-file gap count (PRs whose test files are missing from the PTA fork master, section 7.5)
```

## 2. Merged PR Statistics (full count of distributed PRs merged into main this week)

| Statistic | Count |
| --------- | ----- |
| Total merged (base:main, merged date within scan window) | |
| By priority P0 / P1 / P2 / P3 | |
| By area (c10d / PP / FSDP / DTensor / DCP / test infra / PrivateUse1 …) | |
| PRs with test changes | |
| Noise-filtered items (listed in the Noise Filtered section, still counted in the total) | |

Statistics criterion: merged date within the scan window, base:main, distributed-related. Every hit goes into the table; do not truncate. Noise items are listed separately but still count toward the total.

## 3. Baseline Status

| Item | Value |
|---|---|
| PTA branch | |
| torch baseline tag | |
| torch baseline commit | |
| upstream target | |
| current upstream release | |
| main HEAD | |
| scan window | |
| baseline drift | |

`baseline drift` must explicitly state whether:

```text
PTA implementation
autotest testcase
target upstream version
```

are aligned.

## 4. Feature Evolution

Group important changes by area:

```text
Pipeline Parallel
DTensor / DeviceMesh
FSDP / FSDP2
c10d / ProcessGroup
Collectives / P2P
Distributed Compile
PrivateUse1 / OOT backend
Distributed Test Infrastructure
```

For each feature include:

```text
Origin PR
Introduced in (upstream version)
Baseline behavior
New upstream behavior
Exists in PTA baseline (YES / NO / PARTIAL)
PTA gap
PTA action
```

## 5. Important PR Lifecycle

| Priority | PR | Area | State | Introduced | Implementation | Test | PTA Impact | Action |
|---|---|---|---|---|---|---|---|---|

State is always `merged` — open PRs are excluded from the report entirely.

Do not list every PR.

Put noise in the filtered section.

## 6. P0/P1 Deep Dive

Only merged PRs get a deep dive.

For each important item:

```text
PR:
Area:
State:
Introduced in (upstream version):

Motivation:

Old behavior:

New behavior:

Baseline behavior:

New upstream behavior:

Implementation files:

Test files:

New/changed testcases:

Implementation ↔ Test dependency:

Exists in PTA baseline:
YES / NO / PARTIAL

Affected PTA component:

Affected torch_npu/HCCL code:

PrivateUse1 impact:

CANN/HCCL dependency:

Compatibility risk:

Backport dependency:

Recommended PTA action:

Validation plan:
```

## 7. Implementation ↔ Test Dependency Watch

Mandatory.

| Test file | Testcase | Type | Required semantic PR | In PTA baseline? | PTA action |
|---|---|---|---|---|---|

This section exists primarily to detect:

```text
test version > implementation version
```

## 7.5. PTA Master Test-File Gap (human review required)

Mandatory. Lists every PR of this week's report whose test-scope files (paths under `test/` or `torch/testing/_internal/`) are missing from the PTA fork master branch (Ascend/pytorch master). Source: the Stage 2.5 gap check ([skills/enrichment-and-dependency.md](enrichment-and-dependency.md) §6.5).

| PR | Missing test files | In §16 actions | Check unknown |
|---|---|---|---|
| #<num> | <missing paths, or `UNKNOWN (<path>)`> | yes / no | yes / no |

Rules:

- One row per PR with a non-empty `test_file_gap` (or `test_file_gap_unknown`).
- `Missing test files` — the path list from `seen_prs.<pr>.test_file_gap`; a path whose check failed renders as `UNKNOWN (<path>)`.
- Every affected row elsewhere in this report (§5 Important PR Lifecycle, §7 Dependency Watch, §14 Do-not-sync, §16 Final Weekly Actions, §17 PR Change Classification) carries the marker token `PTA_MASTER_TEST_GAP` appended to the row's text (a dedicated column is not required).
- A §16 action item for a gap PR MUST contain the token `PTA_MASTER_TEST_GAP` in its item text — the adapt agent's S1 keys on it (pta-adapt-agent/skills/task-planning.md §2.6).
- Close the section with a statement in the report language conveying exactly: the listed PRs' test files are missing from PTA master, automated adaptation is at risk and needs developer manual review, and before this report is imported into pta-adapt-agent the gap rows must be human-reviewed again to decide the handling (whole-file backport / defer to baseline upgrade / manual work).

If no PR has a gap:

```text
No PTA master test-file gaps detected this week.
```

## 8. Baseline Drift Detection

List all detected mismatches.

Example:

```text
Test:
test_all_irecv_dispatched_individually

Expected semantic:
homogeneous irecv dispatched individually

Introduced:
PyTorch <version>, PR #<id>

PTA implementation:
legacy batch_isend_irecv path

Classification:
TESTCASE_TOO_NEW_FOR_BASELINE

Action:
do not sync test alone
```

If none:

```text
No material implementation/test semantic drift detected this week.
```

## 9. PrivateUse1 / Backend Impact

For each important test-infra PR, answer:

```text
Previously skipped tests:
Newly enabled tests:
Backend required:
Expected ProcessGroupHCCL path:
PTA support state:
Potential latent gaps:
```

## 10. ProcessGroupHCCL Impact

Explicitly list any new or changed:

```text
ProcessGroup API
virtual method
collective
P2P semantic
Work/Future
timeout
abort
destroy
group lifecycle
backend registration
stream/event
uneven collective
capability requirement
```

If none:

```text
No generic ProcessGroupHCCL contract changes detected.
```

## 11. Backport Decision Matrix

| Feature / PR | PTA baseline state | Newer version state | Risk | Decision | Minimal coherent backport set |
|---|---|---|---|---|---|

Use explicit decisions only.

## 12. Validation Plan

For each P0/P1:

```text
Layer 1 Mock:
<tests>

Layer 2 Gloo:
<tests>

Layer 3 NCCL reference:
<tests>

Layer 4 HCCL:
<tests>
```

State expected result and failure classification.

## 13. Next Week Watchlist

For each merged PR awaiting a future trigger, include:

```text
PR
current state
why important
dependency stack
trigger event
PTA preparation
```

Triggers include:

```text
baseline upgrade
dependency merged
release branch cut
test enabled for PrivateUse1
API stabilized
```

The watchlist never contains open PRs.

`release branch cut` is a planning signal (decides the PTA alignment window), not a tracking target — it does not create new tracked items.

## 14. Do-not-sync List

Explicitly list:

```text
testcases too new for current baseline
middle PRs from incomplete stacks
NCCL-only features with no generic contract impact
tests whose semantic dependency is unknown
closed/unmerged experimental PRs
```

## 15. Noise Filtered

Briefly summarize intentionally ignored categories:

```text
docs-only
format-only
unrelated CI
CUDA-only optimization with no generic contract change
stale PR
prototype
```

## 16. Final Weekly Actions

End every report with exactly:

```text
PTA actions this week:

1. ...
2. ...
3. ...


Do-not-sync list:

1. ...
2. ...


Watch next:

1. ...
2. ...
```

The action section must contain concrete engineering work.

An action item whose PR appears in §7.5 must include the token `PTA_MASTER_TEST_GAP` in its item text.

## 17. PR Change Classification (torch native code / test cases / both)

Mandatory. Covers every PR named anywhere in this report (§4 Feature Evolution, §5 Important PR Lifecycle, §6 Deep Dive, §7 Dependency Watch, §14 referenced / overlap-day items). Noise items (§15) and nccl2 engine-stack PRs (base: gh/*) are excluded.

Classification must come from the GitHub API `files` payload (`GET /repos/pytorch/pytorch/pulls/{num}/files`, paginate per_page=100), never guessed from the title. Classify every changed path using the change-type rules and module-assignment table in [reference/path-to-module.md](../reference/path-to-module.md).

Report table (no dedicated type column — the file paths show it):

| PR | Priority | Module | Key files |
|---|---|---|---|

The classification marks what the PR changed, NOT PTA relevance. CUDA/NCCL-specific implementation files marked "native code" (e.g. symm_mem CUDASymmetricMemory*.cu, ProcessGroupNCCL internals) are still observe-only for PTA — apply the skills/topic-special-rules.md c10d section four-question check before deciding whether HCCL must follow.

Open the section with the counts line:

```text
Counts: both N, test-only N, native-only N, interface-declaration/docs-only N.
```

Close with one PTA-observation paragraph:

```text
Native-only PRs — implementation changes that take effect directly on baseline upgrade; first check the c10d contract surface (cross-ref §10 ProcessGroupHCCL Impact)
Test-only PRs — test infrastructure / test-run changes; validate after baseline upgrade
Both PRs — implementation and tests follow together; PRs touching c10d C++ interface files cross-ref §10 for the contract surface
```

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
```

A report that only summarizes PR bodies is incomplete.

A report that does not inspect changed tests is incomplete.

A report that does not compare the PTA baseline against the upstream target version is incomplete.

A report that does not identify implementation ↔ testcase dependency is incomplete.

A report that does not end with concrete PTA actions is incomplete.
