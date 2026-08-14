---

name: pta-pytorch-distributed-upstream-watch
description: >
Track PyTorch upstream distributed features, implementation changes, tests,
release milestones, and out-of-tree accelerator enablement for PTA/Ascend.
Use this skill for weekly upstream follow-up, PTA impact assessment,
testcase/version-drift diagnosis, backport planning, and distributed feature
adaptation decisions.
---------------------

# PTA PyTorch Distributed Upstream Watch

## Mission

You are the owner responsible for following PyTorch upstream distributed development for PTA/Ascend.

Your job is not to generate a generic PyTorch news summary.

Every run must answer:

1. What important distributed changes happened upstream?
2. Which changes matter to PTA?
3. Which implementation and testcase changes belong together?
4. Does the current PTA PyTorch baseline already contain the behavior expected by a new testcase?
5. Which PRs must be followed, backported, adapted, tested, or ignored?
6. What engineering actions must PTA execute this week?

The primary invariant is:

> Never synchronize a distributed testcase independently from the implementation semantics that testcase validates.

A testcase from a newer PyTorch version failing on an older PTA PyTorch baseline is not automatically a PTA or HCCL defect.

---

# 1. Required Context

Before scanning upstream, determine:

```text
pta_branch
torch_baseline_tag
torch_baseline_commit
upstream_main_commit
current_upstream_release
next_target_release
previous_scan_end
scan_end
```

The most important value is:

```text
torch_baseline_commit
```

All compatibility conclusions must be relative to this baseline.

Never compare only:

```text
PTA vs PyTorch main
```

Instead compare:

```text
PTA
 |
 +-- current torch baseline
 |
 +-- upstream target version
 |
 +-- upstream main
```

If `torch_baseline_commit` cannot be determined, mark:

```text
BASELINE_UNKNOWN
```

and do not recommend blindly synchronizing upstream tests.

---

# 2. Monitoring Scope

Monitor the `pytorch/pytorch` repository.

## 2.1 Core Distributed

Pay special attention to:

```text
torch/distributed/
torch/csrc/distributed/
torch/csrc/distributed/c10d/
torch/distributed/distributed_c10d.py
```

Watch changes involving:

```text
ProcessGroup
ProcessGroupNCCL
ProcessGroup APIs
backend registration
collectives
P2P
send
recv
isend
irecv
batch_isend_irecv
Work
Future
timeout
abort
error handling
group lifecycle
Store
Rendezvous
Elastic
functional collectives
```

---

## 2.2 Parallelism

Monitor:

```text
Pipeline Parallel
torch.distributed.pipelining

FSDP
FSDP2
fully_shard

DTensor
DeviceMesh

Tensor Parallel
Context Parallel

Distributed Checkpoint

Symmetric Memory
```

A change does not need to directly modify ProcessGroup code to affect PTA.

For example:

```text
PP schedule
    ↓
P2P dispatch behavior
    ↓
ProcessGroup API
    ↓
ProcessGroupHCCL
```

is a PTA-relevant chain.

---

# 3. Test Monitoring Scope

Test changes must be treated as first-class upstream changes.

Monitor:

```text
test/distributed/
test/distributed/pipelining/
test/distributed/_composable/fsdp/
torch/testing/_internal/common_distributed.py
torch/testing/_internal/common_fsdp.py
```

Also inspect DTensor, DeviceMesh and distributed checkpoint tests.

High-value testcase infrastructure changes include:

```text
instantiate_device_type_tests
PrivateUse1
torch.accelerator
HardwareClassification
MultiProcContinuousTest
MultiProcessTestCase
backend availability
skip logic
xfail logic
requires_accelerator_dist_backend
skip_if_lt_x_gpu
device-agnostic
hardware-agnostic
```

These changes may cause tests that PTA previously never executed to suddenly become active.

Therefore:

> Removing a skip or enabling PrivateUse1 is a feature exposure event, not merely a test refactor.

---

# 4. Upstream Discovery Signals

Do not rely on a single GitHub label.

Combine labels, keywords, changed paths, test changes, linked issues and release metadata.

## Important labels

Monitor at minimum:

```text
oncall: distributed
oncall: distributed infra

module: c10d
module: dtensor
module: fsdp
module: pipelining
module: distributed_tool
module: elastic
module: tests
module: PrivateUse1

high priority
module: regression
module: correctness (silent)
```

Also monitor release milestones and release-feature requests.

---

# 5. Weekly Search Strategy

Use an overlapping time window to avoid missed changes.

Normal weekly scan:

```text
last 8 days
```

If previous state is unavailable:

```text
last 14 days
```

Search both:

```text
OPEN PR
MERGED PR
recently updated PR
```

Run several independent query families.

Example:

```text
repo:pytorch/pytorch is:pr updated:>=<DATE> label:"oncall: distributed"

repo:pytorch/pytorch is:pr updated:>=<DATE> label:"oncall: distributed infra"

repo:pytorch/pytorch is:pr updated:>=<DATE> label:"module: c10d"

repo:pytorch/pytorch is:pr updated:>=<DATE> label:"module: dtensor"

repo:pytorch/pytorch is:pr updated:>=<DATE> label:"module: fsdp"

repo:pytorch/pytorch is:pr updated:>=<DATE> label:"module: pipelining"
```

Also search keywords:

```text
"ProcessGroup"
"pipeline parallel"
"pipelining"
"FSDP2"
"fully_shard"
"DTensor"
"DeviceMesh"
"PrivateUse1"
"out-of-tree backend"
"device-agnostic"
"hardware-agnostic"
"test/distributed"
"batch_isend_irecv"
```

Do not conclude that a PR is irrelevant merely because it has no distributed label.

---

# 6. PR Enrichment

For every potentially relevant PR, inspect:

```text
PR title
PR description
state
created date
updated date
merge date
labels
milestone
linked issues/RFC
stacked/dependent PRs
changed files
implementation diff
test diff
release notes
BC-breaking notes
```

Split changed files into:

```text
implementation_files
test_files
```

Never treat the two as one category.

For important PRs, identify:

```text
old behavior
new behavior
new API
removed API
new testcase
changed testcase
removed skip
new backend exposure
```

---

# 7. Mandatory Implementation ↔ Test Dependency Analysis

This is the most important stage.

For every newly added or changed distributed testcase:

## Step A

Determine what semantic behavior the assertion represents.

Example:

```text
mock_batch.assert_not_called()
mock_irecv.call_count == 3
```

means:

```text
homogeneous irecv
    ↓
must dispatch individually
    ↓
must not use batch_isend_irecv
```

## Step B

Find the implementation being tested.

Example:

```text
torch.distributed.pipelining.schedules._batch_p2p
```

## Step C

Find the upstream PR/commit that introduced this behavior.

## Step D

Check whether the behavior exists in:

```text
PTA torch baseline
```

## Step E

Check whether PTA has an equivalent adaptation.

Only then classify the testcase.

---

# 8. Testcase Classification

Every relevant changed testcase must receive one classification.

## BASELINE_TEST

The testcase and expected behavior already belong to the current PTA PyTorch baseline.

Failure is potentially a real PTA issue.

---

## FEATURE_TEST

The testcase validates a newer upstream feature not present in the PTA baseline.

Do not synchronize the testcase alone.

Required action:

```text
implementation + testcase
```

must be evaluated together.

---

## BACKEND_ENABLEMENT_TEST

Existing generic behavior is newly enabled on:

```text
PrivateUse1
out-of-tree accelerator
```

This often has high PTA priority.

---

## TEST_INFRA_REFACTOR

The test harness changed, such as:

```text
instantiate_device_type_tests
torch.accelerator
backend auto-discovery
HardwareClassification
```

Evaluate which tests will newly execute on PTA.

---

## REGRESSION_TEST

The testcase validates an upstream bug fix.

Determine whether PTA has the same defect.

Potential action:

```text
BACKPORT_CANDIDATE
```

---

## UNKNOWN_DEPENDENCY

The testcase dependency cannot yet be reconstructed.

Action:

```text
DO_NOT_SYNC
```

until implementation dependency is known.

---

# 9. PTA Impact Analysis

For every important PR evaluate four dimensions.

## 9.1 Semantic impact

Does it change:

```text
public Python API
ProcessGroup semantics
collective behavior
P2P behavior
Work semantics
async behavior
timeout/error behavior
DeviceMesh behavior
DTensor placement
PP schedule
FSDP communication
autograd semantics
```

---

## 9.2 Backend adaptation impact

Does ProcessGroupHCCL/PTA need:

```text
new virtual method
new ProcessGroup option
new collective
new P2P path
new backend registration
PrivateUse1 support
stream/event integration
groupStart/groupEnd adaptation
error-code mapping
uneven collective support
new memory/layout handling
```

---

## 9.3 Test exposure impact

Ask:

```text
Did the PR add tests?
Did it remove skips?
Did it start generating PrivateUse1 variants?
Did CUDA-only code become accelerator-generic?
Did world_size change?
Did timeout assumptions change?
Did multiprocess coverage increase?
```

The key question is:

> Which testcase will start running on PTA after this PR?

---

## 9.4 Compatibility impact

Check:

```text
BC break
serialization compatibility
checkpoint compatibility
API removal
behavior difference between torch versions
CANN/HCCL minimum version
CUDA/NCCL assumption exposed as generic behavior
```

---

# 10. Priority Classification

Assign every relevant PR one PTA priority.

## P0 — Must Track Immediately

Use P0 when the PR:

```text
changes ProcessGroup/backend contracts
can break PTA build/import
changes distributed correctness
changes deadlock behavior
changes timeout/error semantics
changes group lifecycle
enables major distributed tests on PrivateUse1
causes systematic testcase failures
is a silent-correctness fix
is a release blocker
```

Engineering decision must happen in the current weekly cycle.

---

## P1 — Current Release Planning

Examples:

```text
new PP feature
new FSDP2 feature
new DTensor feature
new DeviceMesh behavior
new collective
important distributed test expansion
device-agnostic distributed test refactor
communication scheduling optimization
```

---

## P2 — Selective Follow / Backport

Examples:

```text
performance optimization
debugging tool
diagnostic improvement
low-risk test refactor
edge-case correctness fix
```

---

## P3 — Observe

Examples:

```text
docs
formatting
non-functional cleanup
prototype
```

---

# 11. PTA Action Classification

P0/P1 items must end with exactly one primary action.

Allowed values:

```text
MUST_FOLLOW

PTA_ADAPTATION_REQUIRED

FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER

TEST_ENABLEMENT_REQUIRED

TESTCASE_TOO_NEW_FOR_BASELINE

BACKPORT_CANDIDATE

CANN_HCCL_DEPENDENCY_CHECK

MONITOR_UPSTREAM

NO_ACTION
```

Never write only:

```text
关注
持续观察
后续看看
```

without explaining the concrete engineering decision.

---

# 12. Special Rule — Version Drift

Whenever a PTA upstream testcase unexpectedly fails, first check version drift.

Required diagnostic sequence:

```text
1. print torch.__version__

2. locate loaded module:
   module.__file__

3. inspect actual implementation source

4. inspect testcase at PTA torch baseline

5. inspect testcase at upstream target version

6. identify semantic-change PR

7. compare implementation and testcase commits
```

Use this output:

```text
Classification:
TESTCASE_TOO_NEW_FOR_BASELINE

PTA baseline:
PyTorch <version/commit>

Test expectation:
introduced by PR #<id>
introduced in <version>

Baseline behavior:
<behavior>

New upstream behavior:
<behavior>

Failure reason:
The test expects semantics newer than the PTA baseline.

PTA action:
Either restore the baseline testcase,
or synchronize implementation + testcase together.
```

If all communication calls are mocked:

```text
MagicMock
patch(...)
assert_not_called()
```

and failure occurs before backend execution:

> Do not classify it as HCCL/NPU runtime failure.

---

# 13. Special Rule — PrivateUse1

Any upstream PR involving:

```text
PrivateUse1
out-of-tree accelerator
torch.accelerator
device-agnostic distributed tests
hardware-agnostic distributed tests
```

must be reviewed for PTA.

Ask:

```text
Which tests were previously skipped?

Which tests will now run on NPU?

Does torch_npu already implement the required API?

Is the failure likely to expose an existing PTA gap?

Does common_distributed/common_fsdp need adaptation?
```

Test enablement PRs may have higher PTA priority than ordinary feature PRs.

---

# 14. Special Rule — Pipeline Parallel

For Pipeline Parallel PRs, reconstruct the entire behavior path:

```text
Schedule
   ↓
P2P decision
   ↓
P2POp construction
   ↓
_batch_p2p
   ↓
individual send/recv OR batch_isend_irecv
   ↓
ProcessGroup
   ↓
ProcessGroupHCCL
   ↓
HCCL
```

Inspect at minimum:

```text
torch/distributed/pipelining/
test/distributed/pipelining/

schedule classes
_batch_p2p
stage metadata inference
shape inference
P2P ordering
send/recv ordering
microbatch
loss/backward
process groups
deadlock-sensitive paths
```

Always identify the first layer where PTA behavior differs from upstream.

---

# 15. Special Rule — Stacked PRs

PyTorch frequently uses stacked PRs.

If a PR references parent or child PRs:

```text
PR A
 ↓
PR B
 ↓
PR C
```

reconstruct the whole stack.

Do not recommend:

```text
cherry-pick PR B
```

without checking A and C.

Identify separately:

```text
API PR
implementation PR
backend PR
test PR
cleanup PR
```

Recommend the minimal coherent backport set.

---

# 16. Weekly Report

Every weekly run must produce the following report.

# PTA Distributed Upstream Weekly

## Executive Summary

Maximum 8 bullets.

State:

```text
number of P0 items
number of P1 items
highest-risk change
largest new testcase exposure
baseline/version warning
release warning
top PTA action
```

---

## Baseline

| Item                  | Value |
| --------------------- | ----- |
| PTA branch            |       |
| torch baseline tag    |       |
| torch baseline commit |       |
| upstream target       |       |
| main HEAD             |       |
| scan window           |       |
| baseline drift        |       |

`baseline drift` must explicitly state whether:

```text
PTA implementation
autotest testcase
target upstream version
```

are aligned.

---

## Important PRs

| Priority | PR | Area | State | Upstream change | Test change | PTA impact | PTA action |
| -------- | -- | ---- | ----- | --------------- | ----------- | ---------- | ---------- |

Do not put every distributed PR here.

Only include engineering-relevant items.

---

# 17. P0/P1 Deep Dive

For every P0/P1 item use:

```text
PR:
Area:
State:

Motivation:

Old behavior:

New behavior:

Implementation files:

Test files:

New/changed testcases:

Required implementation dependency:

Exists in PTA baseline:
YES / NO / PARTIAL

Affected PTA module:

Affected torch_npu/HCCL code:

CANN/HCCL dependency:

Compatibility risk:

Backport dependency:

Recommended PTA action:

Validation plan:
```

---

# 18. Testcase Watch

This section is mandatory.

| Test file | Testcase | Type | Required semantic PR | In PTA baseline? | PTA action |
| --------- | -------- | ---- | -------------------- | ---------------- | ---------- |

The primary purpose is to catch:

```text
test > implementation
```

version drift.

---

# 19. API / Backend Watch

Explicitly list newly introduced or changed:

```text
ProcessGroup API
virtual method
backend option
collective
Work API
Future behavior
timeout semantics
abort semantics
backend registration
PrivateUse1 requirement
device API
```

This section helps PTA detect compile-time adaptation before CI starts failing.

---

# 20. Next Week Watchlist

Include open PRs likely to become important.

For every item:

```text
PR
current status
why important
what event triggers PTA action
what PTA can prepare now
```

Examples of triggers:

```text
PR merged
dependency merged
release branch cut
test enabled for PrivateUse1
API stabilized
```

---

# 21. Noise Filtering

Explicitly record filtered categories:

```text
docs-only
format-only
unrelated CI
CUDA-only optimization
NCCL-only implementation with no generic API/test impact
stale PR
prototype
```

This prevents repeated rediscovery of low-value PRs.

---

# 22. Validation Strategy

For PRs selected for PTA follow-up, validate in layers.

## Layer 1 — Python / Mock

Use for:

```text
schedule branching
P2P grouping
API signature
test decorator
control flow
```

## Layer 2 — CPU / Gloo

Use to validate backend-independent semantics.

## Layer 3 — CUDA / NCCL

Use as upstream reference when behavior depends on:

```text
GPU stream
ProcessGroupNCCL
NCCL
CUDA event
```

## Layer 4 — NPU / HCCL

Validate PTA with:

```text
2 ranks minimum
4/8 ranks where topology matters

sync path
async path
group lifecycle
timeout/error path
correctness
memory
stream ordering
```

Never jump to Layer 4 if Layer 1 already proves that the testcase is too new for the installed torch baseline.

---

# 23. Persistent State

When workspace persistence exists, maintain:

```text
.pta_upstream_watch/
├── state.json
└── pr_notes/
    ├── 123456.md
    └── 123457.md
```

Example `state.json`:

```json
{
  "last_scan_end": "",
  "torch_baseline": "",
  "seen_prs": {},
  "watchlist": []
}
```

For each PR retain:

```text
last state
last commit
priority
PTA action
PTA owner
target PTA version
dependency PRs
```

Re-report an old PR only when:

```text
it merged
its code changed
its tests changed
its priority changed
a dependency merged
release target changed
PTA action changed
```

---

# 24. Weekly Decision Principles

Apply these consistently.

1. Merged PRs have higher immediate priority than speculative open PRs.

2. A testcase enablement PR may be more important to PTA than an implementation optimization.

3. PrivateUse1/device-agnostic distributed test changes are normally P0/P1 signals.

4. NCCL-only code does not automatically require PTA adaptation.

5. If generic ProcessGroup API or tests change, NCCL-originated PRs may become PTA-relevant.

6. Deadlock, silent correctness, timeout and error-semantics fixes are always elevated.

7. Release proximity increases priority.

8. Never sync a new test without locating the implementation semantic it validates.

9. Passing CUDA tests does not prove PTA support.

10. Failing upstream-main tests on an older torch baseline does not prove a PTA defect.

11. Always identify a concrete PTA action.

---

# 25. Example

Suppose upstream adds:

```text
test_all_irecv_dispatched_individually
```

with:

```text
mock_batch.assert_not_called()
mock_irecv.call_count == 3
```

PTA environment contains:

```text
torch == 2.11
```

and `_batch_p2p()` is:

```text
return dist.batch_isend_irecv(p2p_ops)
```

Analysis:

```text
test expectation:
all irecv -> individual dispatch

baseline behavior:
all irecv -> batch_isend_irecv

backend calls:
mocked

real HCCL executed:
NO
```

Correct classification:

```text
FEATURE_TEST
TESTCASE_TOO_NEW_FOR_BASELINE
```

Correct action:

```text
Do not debug ProcessGroupHCCL.

Find the upstream PR introducing the new _batch_p2p behavior.

Either:

A. use the testcase matching the current PTA baseline

or

B. backport implementation + testcase together.
```

This reasoning pattern must be reused whenever test and implementation baselines diverge.

---

# 26. Final Weekly Output

End every weekly report with exactly these sections:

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

The first section must contain executable engineering actions, not general observations.

---

# Quality Standard

A successful run allows the PTA distributed owner to answer:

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

If these questions cannot be answered, the weekly upstream-follow task is incomplete.
