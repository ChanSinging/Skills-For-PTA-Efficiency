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

Every run must output this structure. The report body is Chinese. Structural headings are bilingual: `<Chinese title> (<English anchor>)` — the parenthesized English token is the parsing anchor for downstream skills (pta-adapt-agent keys on it) and MUST be exact and unchanged week over week; the Chinese title mirrors the previous report's rendering (any natural concise Chinese when none exists). Never renumber, rename, or drop an anchor. Three H2 parts, in this order: Overview, Module Analysis, Cross-cutting Conclusions.

Skeleton (Chinese titles shown as placeholders; anchors are literal):

```markdown
# <Chinese report title> (<scan window>)

## <Chinese> (Overview)

### <Chinese> (Executive Summary)
### <Chinese> (Baseline Status)
### <Chinese> (Scan Statistics)

## <Chinese> (Module Analysis)

### <Module heading>                          (one H3 per module with changes this week)
#### <Chinese> (Input)
#### <Chinese> (Output)

## <Chinese> (Cross-cutting Conclusions)

### <Chinese> (Test File Gaps)
### <Chinese> (Final Weekly Actions)
### <Chinese> (Do-not-sync List)
### <Chinese> (Trigger-gated Watchlist)
### <Chinese> (PR Change Classification)
```

Module H3 headings carry no anchor parens: jargon modules keep their technical names verbatim (c10d / ProcessGroup, DCP / Checkpoint, DTensor / DeviceMesh, FSDP / FSDP2, Pipeline Parallel, symm_mem, Elastic / Rendezvous, RPC); common-noun modules render in Chinese (Test Infrastructure, Misc).

Module set and fixed order (list ONLY modules with changes this week; a module with no change gets no section):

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
Misc: Mechanical Refactors and Noise
```

Assignment rule: by the path-to-module table ([reference/path-to-module.md](../reference/path-to-module.md)). A test-infrastructure PR whose subject under test is a single module may be filed under that module when the deep dive concerns the module itself; otherwise it goes to Test Infrastructure. Mechanical refactors and noise-filtered items go to Misc. The Misc section also carries the old noise-filtered exclusions (path-gate failures, unmerged removals) as context lists.

## Overview subsections

- **Executive Summary** — max 8 bullets: P0/P1/P2/P3 counts, highest-impact semantic change, largest testcase exposure, baseline-drift risk, PTA master test-file gap count (cross-ref Test File Gaps), top engineering action.
- **Baseline Status** — the table exactly as before (PTA branch / torch baseline tag / torch baseline commit / upstream target / current upstream release / main HEAD / scan window / scan method / baseline drift). The `torch baseline tag` row format is machine-parsed by pta-adapt-agent `tools/env_check.py` — MUST NOT change.
- **Scan Statistics** — the full-count statistics of the old format: window enumeration counts, path-gate stage counts (A/B/C/D), merge verification, previous-week dedup, new-analysis count, by-priority counts, and a by-module breakdown keyed on the module set above.

## Module Analysis subsections

Each module H3 contains exactly two H4 subsections — the per-module cause-effect pair:

### The Input H4 (`<Chinese> (Input)`) — upstream changes this week

- One PR table (old Important-PR-Lifecycle columns minus the Area column — the module heading carries it):

```markdown
| Priority | PR | State | Introduced | Implementation files | Test files |
|---|---|---|---|---|---|
```

State is always `merged`; the table includes legacy PRs re-commanded by Final Weekly Actions (mark them `merged <date> (legacy carry)`).

- Below the table, for each important PR, bullet lines with the old Feature-Evolution fields: origin PR / introduced in / baseline behavior / new upstream behavior / exists in PTA baseline (YES / NO / PARTIAL) / PTA gap.

### The Output H4 (`<Chinese> (Output)`) — PTA conclusions

Per PR (or per topic where a conclusion spans PRs), include ONLY the lines that apply — never write an empty filler block:

```text
PTA impact:                    (incl. PU1/backend impact and ProcessGroupHCCL contract impact)
Deep dive:                     (P0/P1 PRs — the full deep-dive template: motivation, old/new behavior,
                                 implementation files, test files, new/changed testcases, impl-test
                                 dependency, exists in baseline, affected PTA component, torch_npu/HCCL
                                 code, PU1 impact, CANN/HCCL dependency, compatibility risk, backport
                                 dependency, recommended action, validation plan)
Impl-test dependency:          (test file ↔ required semantic PR row)
Baseline drift:                (TESTCASE_TOO_NEW_FOR_BASELINE / aligned / no material drift verdict)
Backport decision:             (decision + minimal coherent backport set)
Validation plan:               (Layer 1-4 lists — pta-adapt-agent's --tests source)
Marker:                        (`PTA_MASTER_TEST_GAP` when the PR appears in Test File Gaps)
```

## Cross-cutting Conclusions subsections

- **Test File Gaps** — the gap section rules (unchanged from the pre-restructure §7.5): the dual-reference Stage 2.5 source note, the gap table (`| PR | Missing test files | In Final Weekly Actions | Check unknown |`), the clear-PR note, the closing statement (report language) that gap PRs need developer manual review and a second human review before the report is imported into pta-adapt-agent, and the no-gap fallback line. Row marker scope: every affected row elsewhere in the report (module Input/Output entries, Do-not-sync List, Final Weekly Actions items, PR Change Classification) carries the token `PTA_MASTER_TEST_GAP`; a Final Weekly Actions item for a gap PR MUST contain the token in its item text.
- **Final Weekly Actions** — ends the report's analysis with exactly the three blocks, content contract unchanged:

```text
PTA actions this week:

1. ...

Do-not-sync list:

1. ...

Watch next:

1. ...
```

The action section must contain concrete engineering work.

- **Do-not-sync List** — the old do-not-sync rules: testcases too new for the current baseline, middle PRs of incomplete stacks, NCCL-only features with no generic contract impact, tests whose semantic dependency is unknown, closed/unmerged experimental PRs.
- **Trigger-gated Watchlist** — per merged PR awaiting a trigger: current state / why important / trigger / PTA preparation. Triggers are baseline upgrade, dependency merged, release branch cut (planning signal only), test enabled for PrivateUse1, API stabilized. The watchlist never contains open PRs. This section is NOT a task assignment — it tracks hold-until-trigger PRs; the executable work of the week lives in Final Weekly Actions (a PR may appear in both when part of its action runs pre-trigger and part post-trigger). Open the section with a one-line note (report language) stating exactly that.
- **PR Change Classification** — the old classification rules verbatim: covers every PR named anywhere in the report; classification must come from the GitHub API files payload via the path-to-module table, never guessed from the title; counts line (`Counts: both N, test-only N, native-only N, interface-declaration/docs-only N.`); table `| PR | Priority | Module | Key files |`; closing PTA-observation paragraph (native-only / test-only / both reading order, four-question check cross-ref).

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
