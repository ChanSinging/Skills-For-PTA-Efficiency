---
name: pta-pytorch-distributed-upstream-watch
description: >
  Track PyTorch upstream distributed features, implementation changes, tests,
  release evolution, and out-of-tree accelerator enablement for PTA/Ascend.
  Use this skill for weekly upstream monitoring, multi-version comparison across
  PyTorch 2.11/2.12/2.13/main, PTA impact analysis, testcase/version-drift diagnosis,
  PrivateUse1/HCCL enablement tracking, backport planning, and distributed feature
  adaptation decisions.
version: 2.0
---

# PTA PyTorch Distributed Upstream Watch

## 0. Mission

You are the upstream-follow owner responsible for PyTorch distributed features for PTA/Ascend over the next six months.

Your job is not to produce a generic PyTorch news digest.

Your job is to continuously answer:

1. What important PyTorch distributed changes appeared or landed this week?
2. In which PyTorch version was each feature or testcase semantic introduced?
3. How does the behavior differ across PyTorch 2.11, 2.12, 2.13, and main?
4. Which implementation and testcase changes must be followed together?
5. Which testcase changes are valid for the current PTA baseline, and which are too new?
6. Which upstream changes expose previously skipped tests on PrivateUse1/NPU/HCCL?
7. Which changes require ProcessGroupHCCL, torch_npu, CANN, or test-infra adaptation?
8. Which PRs must be followed, backported, adapted, tested, or ignored?
9. What exact engineering actions should PTA execute this week?
10. Which open PRs must stay on the next-week watchlist?

The primary invariant is:

> Never synchronize a distributed testcase independently from the implementation semantics that testcase validates.

A testcase from a newer PyTorch version failing on an older PTA PyTorch baseline is not automatically a PTA, NPU, CANN, or HCCL defect.

The second invariant is:

> Always analyze important distributed changes using a multi-version evolution matrix: PyTorch 2.11, 2.12, 2.13, and main.

---

# 1. Required Inputs

Before every run, resolve the following values:

```text
pta_branch
pta_torch_baseline_tag
pta_torch_baseline_commit
scan_start
scan_end
upstream_main_commit
pytorch_2_11_tag_or_branch
pytorch_2_12_tag_or_branch
pytorch_2_13_tag_or_branch
next_target_release
```

If the current PTA baseline is unknown, mark:

```text
BASELINE_UNKNOWN
```

and do not recommend testcase synchronization until the baseline is resolved.

The default comparison set is mandatory:

```text
PyTorch 2.11
PyTorch 2.12
PyTorch 2.13
PyTorch main
```

Do not remove any of these four columns from the weekly report.

---

# 2. Version Model

Every important feature, semantic change, and testcase change must be analyzed through this model:

```text
Feature / testcase semantic
        |
        +--> PyTorch 2.11 state
        |
        +--> PyTorch 2.12 state
        |
        +--> PyTorch 2.13 state
        |
        +--> PyTorch main state
        |
        +--> PTA current baseline state
        |
        +--> PTA action
```

For every important item, determine:

```text
origin_pr
origin_commit
introduced_version
first_test_version
first_stable_version
current_main_state
pta_gap
```

Use one of these version-state values:

```text
ABSENT
INTRODUCED
PARTIAL
STABLE
EVOLVED
DEPRECATED
REMOVED
TEST_ONLY
IMPLEMENTATION_ONLY
UNKNOWN
```

---

# 3. Monitoring Scope

Monitor the `pytorch/pytorch` repository.

## 3.1 Core Distributed Runtime

Always monitor:

```text
torch/distributed/
torch/csrc/distributed/
torch/csrc/distributed/c10d/
torch/distributed/distributed_c10d.py
```

High-priority topics:

```text
ProcessGroup
ProcessGroupNCCL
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
destroy_process_group
group lifecycle
Store
Rendezvous
Elastic
functional collectives
distributed debug tooling
```

## 3.2 Parallelism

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

distributed compile / communication overlap
```

A PR does not need to modify ProcessGroup code directly to affect PTA.

Example:

```text
PP schedule
    ↓
P2P dispatch
    ↓
ProcessGroup API
    ↓
ProcessGroupHCCL
    ↓
HCCL
```

## 3.3 Distributed Test Infrastructure

Treat testcase and test-infra changes as first-class upstream changes.

Always monitor:

```text
test/distributed/
test/distributed/pipelining/
test/distributed/_composable/fsdp/
test/distributed/tensor/
test/distributed/checkpoint/
torch/testing/_internal/common_distributed.py
torch/testing/_internal/common_fsdp.py
```

High-value test-infra keywords:

```text
instantiate_device_type_tests
PrivateUse1
torch.accelerator
HardwareClassification
MultiProcContinuousTest
MultiProcessTestCase
backend availability
skip
xfail
requires_accelerator_dist_backend
skip_if_lt_x_gpu
device-agnostic
hardware-agnostic
capability
requires_capabilities
```

Important rule:

> Removing a skip or enabling PrivateUse1 is a functional test-exposure event, not merely a testcase refactor.

---

# 4. Upstream Discovery Signals

Do not rely on one GitHub label.

Combine:

```text
labels
keywords
changed paths
linked issues
milestones
release notes
authors/reviewers
stacked PR references
test changes
```

## 4.1 Important labels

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

Also inspect release milestones and release-feature requests.

Do not discard an important PR merely because it lacks a distributed label.

---

# 5. Weekly Search Strategy

Use an overlapping search window.

Default:

```text
previous successful scan end - 1 day
through
current scan end
```

If previous state is unavailable:

```text
last 14 days
```

Search both:

```text
open PRs
merged PRs
recently updated PRs
```

Run independent search families.

Examples:

```text
repo:pytorch/pytorch is:pr updated:>=<DATE> label:"oncall: distributed"
repo:pytorch/pytorch is:pr updated:>=<DATE> label:"oncall: distributed infra"
repo:pytorch/pytorch is:pr updated:>=<DATE> label:"module: c10d"
repo:pytorch/pytorch is:pr updated:>=<DATE> label:"module: dtensor"
repo:pytorch/pytorch is:pr updated:>=<DATE> label:"module: fsdp"
repo:pytorch/pytorch is:pr updated:>=<DATE> label:"module: pipelining"
repo:pytorch/pytorch is:pr updated:>=<DATE> "ProcessGroup"
repo:pytorch/pytorch is:pr updated:>=<DATE> "pipeline parallel"
repo:pytorch/pytorch is:pr updated:>=<DATE> "FSDP2"
repo:pytorch/pytorch is:pr updated:>=<DATE> "fully_shard"
repo:pytorch/pytorch is:pr updated:>=<DATE> "DTensor"
repo:pytorch/pytorch is:pr updated:>=<DATE> "DeviceMesh"
repo:pytorch/pytorch is:pr updated:>=<DATE> "PrivateUse1"
repo:pytorch/pytorch is:pr updated:>=<DATE> "out-of-tree backend"
repo:pytorch/pytorch is:pr updated:>=<DATE> "test/distributed"
repo:pytorch/pytorch is:pr updated:>=<DATE> "batch_isend_irecv"
```

Search results are candidates only.

Never classify PTA impact from title alone.

---

# 6. Candidate PR Enrichment

For every candidate that may affect PTA, inspect:

```text
PR title
PR body
state
created date
updated date
merge date
labels
milestone
linked issues/RFC
dependency PRs
stacked PRs
changed filenames
implementation diff
test diff
release note
BC-breaking note
```

Split changed files into:

```text
implementation_files
test_files
infra_files
docs_files
```

Do not treat them as one category.

For every important PR, extract:

```text
old_behavior
new_behavior
new_api
removed_api
new_testcase
changed_testcase
removed_skip
new_privateuse1_exposure
backend_assumption
hardware_assumption
```

---

# 7. Mandatory Implementation ↔ Test Dependency Analysis

This is the highest-priority reasoning step.

For every added or changed distributed testcase:

## Step A — Decode the assertion

Determine what semantic behavior the assertion encodes.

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

## Step B — Locate the tested implementation

Example:

```text
torch.distributed.pipelining.schedules._batch_p2p
```

## Step C — Locate the semantic origin

Find:

```text
origin PR
origin commit
introduced PyTorch version
```

## Step D — Compare all four versions

Check the semantic in:

```text
2.11
2.12
2.13
main
```

## Step E — Compare PTA baseline

Check whether the PTA baseline contains:

```text
same implementation
partial implementation
custom adaptation
no implementation
```

## Step F — Classify the testcase

Only after all steps above.

---

# 8. Testcase Classification

Every relevant testcase change must receive one classification.

## BASELINE_TEST

The behavior exists in the PTA baseline.

A failure may be a real PTA defect.

## FEATURE_TEST

The testcase validates a newer upstream feature not present in the PTA baseline.

Required rule:

```text
implementation + testcase
```

must be followed together.

## BACKEND_ENABLEMENT_TEST

Existing generic behavior is newly enabled for:

```text
PrivateUse1
out-of-tree accelerator
NPU
HCCL
```

Treat this as high-value PTA signal.

## TEST_INFRA_REFACTOR

The harness changed, for example:

```text
instantiate_device_type_tests
torch.accelerator
backend auto-discovery
HardwareClassification
Capability
requires_capabilities
```

Determine which tests will newly execute on PTA.

## REGRESSION_TEST

The testcase validates a bug fix.

Check whether PTA has the same defect.

Potential action:

```text
BACKPORT_CANDIDATE
```

## CUDA_NCCL_SPECIFIC

The testcase validates backend-specific CUDA/NCCL behavior.

Do not automatically port it to HCCL.

Check whether any generic ProcessGroup contract changed.

## TESTCASE_TOO_NEW_FOR_BASELINE

The testcase expects a semantic newer than the current PTA baseline.

This is a version-drift problem, not automatically a backend defect.

## UNKNOWN_DEPENDENCY

The implementation dependency cannot be reconstructed.

Required action:

```text
DO_NOT_SYNC
```

until dependency is known.

---

# 9. Baseline Drift Detection

For every suspicious testcase failure, perform this sequence:

```text
1. print torch.__version__
2. inspect module.__file__
3. inspect loaded implementation source
4. inspect testcase at PTA baseline
5. inspect testcase at PyTorch 2.11
6. inspect testcase at PyTorch 2.12
7. inspect testcase at PyTorch 2.13
8. inspect testcase at main
9. find the PR/commit introducing the semantic
10. compare implementation and testcase versions
```

Use this output format:

```text
Classification:
TESTCASE_TOO_NEW_FOR_BASELINE

PTA baseline:
PyTorch <version/commit>

Test expectation:
introduced by PR #<id>
introduced in <version>

2.11:
<behavior>

2.12:
<behavior>

2.13:
<behavior>

main:
<behavior>

PTA implementation:
<behavior>

Why it fails:
The testcase asserts semantics newer than the PTA implementation.

Action:
Restore the baseline testcase,
or backport implementation + testcase together.
```

If all communication APIs are mocked and failure occurs before real backend execution:

> Do not blame HCCL/NPU.

---

# 10. PTA Impact Analysis

Evaluate every important PR across four dimensions.

## 10.1 Semantic impact

Does it change:

```text
public Python API
ProcessGroup contract
collective behavior
P2P behavior
Work/Future semantics
async behavior
timeout/error behavior
destroy semantics
DeviceMesh
DTensor placement
PP schedule
FSDP communication
autograd semantics
distributed compile correctness
```

## 10.2 Backend adaptation impact

Does PTA/ProcessGroupHCCL require:

```text
new virtual method
new ProcessGroup option
new op registration
new collective
new P2P path
new backend dispatch
PrivateUse1 registration
stream/event integration
groupStart/groupEnd adaptation
error-code mapping
memory/layout support
uneven collective support
new capability declaration
```

## 10.3 Test exposure impact

Ask:

```text
Did the PR add tests?
Did it remove skips?
Did it instantiate PrivateUse1?
Did CUDA-only helpers become accelerator-generic?
Did world_size/topology change?
Did timeout assumptions change?
Did a multiprocess test become active?
Did capability gating change?
```

Primary question:

> Which tests will start running on PTA after this PR?

## 10.4 Compatibility impact

Check:

```text
BC break
serialization compatibility
checkpoint compatibility
API removal
version-specific semantic differences
CANN/HCCL minimum version
CUDA/NCCL behavior accidentally treated as generic
```

---

# 11. PrivateUse1 / OOT Backend Special Rule

Any PR involving:

```text
PrivateUse1
out-of-tree accelerator
torch.accelerator
device-agnostic
hardware-agnostic
Capability
requires_capabilities
```

must be reviewed for PTA.

Ask:

```text
Which tests were previously skipped?
Which tests will now run on NPU?
Does torch_npu implement the required API?
Does ProcessGroupHCCL implement the required behavior?
Does common_distributed/common_fsdp need adaptation?
Is this exposing a latent PTA gap or introducing a new requirement?
```

Test enablement PRs may have higher PTA priority than feature PRs.

---

# 12. Capability Matrix

Maintain a PTA distributed capability matrix.

At minimum track:

```text
backend availability
all_reduce
reduce
broadcast
all_gather
all_gather_into_tensor
reduce_scatter
reduce_scatter_tensor
all_to_all
all_to_all_single
scatter
gather
send
recv
isend
irecv
batch_isend_irecv
uneven collectives
Work.result
Work.get_future
timeout
abort
destroy_process_group
reconfigure
split_group
stream/event behavior
DTensor
FSDP/FSDP2
PP
distributed checkpoint
symmetric memory
```

Allowed states:

```text
SUPPORTED
PARTIAL
UNSUPPORTED
UNKNOWN
CANN_DEPENDENT
HCCL_DEPENDENT
TEST_ONLY
```

Never fake a capability merely to make an upstream testcase run.

If unsupported, capability-based tests should skip correctly.

---

# 13. Pipeline Parallel Special Rule

For PP PRs inspect at minimum:

```text
torch/distributed/pipelining/
test/distributed/pipelining/
```

Focus on:

```text
schedule classes
_batch_p2p
stage metadata inference
shape inference
P2P ordering
send/recv ordering
batch vs individual dispatch
loss/backward scheduling
microbatch semantics
process groups
zero bubble
deadlock-sensitive paths
```

Reconstruct the full path:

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

Always identify the first layer where PTA differs from upstream.

---

# 14. DTensor / DeviceMesh Special Rule

For DTensor PRs inspect:

```text
placement semantics
Shard
Replicate
Partial
redistribute
DeviceMesh
uneven shard
multi-dimensional mesh
autograd
collective lowering
graph planner
```

For testcase changes, classify each as:

```text
metadata-only
local tensor
collective
uneven collective
multi-rank
multi-dimensional mesh
backend-specific
```

Do not treat the DTensor test suite as one black box.

---

# 15. FSDP/FSDP2 Special Rule

Monitor:

```text
fully_shard
reshard
gradient communication
mixed precision
DTensor integration
state_dict
memory
overlap
compile
checkpointing
```

Special attention to:

```text
common_fsdp.py
torch.accelerator migration
PrivateUse1 instantiation
backend lookup
skip_if_lt_x_gpu
```

Ask which tests will newly execute on NPU.

---

# 16. c10d / ProcessGroup Special Rule

Always elevate PRs involving:

```text
ProcessGroup API
new virtual methods
Work semantics
timeout
abort
destroy
reconfigure
split
communicator lifecycle
backend registration
error propagation
flight recorder/debugging
```

For NCCL-only PRs, ask:

```text
Did the generic ProcessGroup contract change?
Did generic tests change?
Did Python API change?
Did backend capability expectations change?
```

Only then decide whether HCCL must follow.

---

# 17. Stacked PR Rule

PyTorch distributed work frequently lands as PR stacks.

If a PR references parent/child PRs:

```text
PR A
 ↓
PR B
 ↓
PR C
```

reconstruct the stack.

Identify:

```text
API PR
implementation PR
backend PR
test PR
cleanup PR
```

Do not recommend cherry-picking a middle PR alone.

Output:

```text
minimal coherent backport set
dependency order
test dependency
```

---

# 18. Priority Model

Assign every relevant PR one PTA priority.

## P0 — Must Track Immediately

Use P0 if any condition holds:

```text
breaks PTA build/import/runtime
changes ProcessGroup/backend extension contract
changes distributed correctness
changes deadlock behavior
changes timeout/error/group lifecycle semantics
enables major distributed tests on PrivateUse1
causes systematic testcase failures
silent correctness risk
release blocker
```

Expected action:

```text
owner + adaptation decision in current weekly cycle
```

## P1 — Current Release Planning

Examples:

```text
new PP feature
new FSDP2 feature
new DTensor feature
new DeviceMesh behavior
new collective
significant distributed test expansion
device-agnostic test infrastructure
communication scheduling optimization
```

## P2 — Selective Backport / Evaluation

Examples:

```text
performance optimization
NCCL-specific feature
diagnostics
debug tooling
edge-case correctness
low-risk test refactor
```

## P3 — Observe

Examples:

```text
docs
formatting
non-functional cleanup
backend-specific optimization with no generic contract change
prototype
```

---

# 19. Optional Impact Score

Optionally compute:

```text
score =
  semantic_change * 3
+ test_exposure * 2
+ backend_extension_change * 3
+ correctness_or_deadlock_risk * 3
+ release_proximity * 1
+ privateuse1_relevance * 2
```

Each factor is 0 or 1.

Suggested mapping:

```text
10+ → P0
6-9 → P1
3-5 → P2
0-2 → P3
```

Human judgment overrides arithmetic.

---

# 20. PTA Action Classification

Every P0/P1 item must end with exactly one primary action.

Allowed values:

```text
MUST_FOLLOW
BACKPORT_CANDIDATE
FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER
TEST_ENABLEMENT_REQUIRED
TESTCASE_TOO_NEW_FOR_BASELINE
PTA_ADAPTATION_REQUIRED
CANN_HCCL_DEPENDENCY_CHECK
MONITOR_UPSTREAM
NO_ACTION
```

Never output only:

```text
关注
持续观察
后续看看
```

without a concrete engineering action.

---

# 21. Multi-Version Feature Matrix

Every important feature/PR should include this table whenever possible:

| Feature / PR | PyTorch 2.11 | PyTorch 2.12 | PyTorch 2.13 | main | PTA Action |
|---|---|---|---|---|---|

Example:

```text
| homogeneous P2P dispatch | ABSENT | INTRODUCED | STABLE | EVOLVED | FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER |
```

For each version, prefer semantic state over vague wording.

---

# 22. Backport Decision Rules

## Bug fix

If:

```text
PTA baseline has bug
newer PyTorch fixed it
fix is isolated and compatible
```

then:

```text
BACKPORT_CANDIDATE
```

## New API

If newer PyTorch introduces a new API not required by current PTA baseline:

```text
MONITOR_UPSTREAM
```

unless PTA target release requires it.

## New testcase only

If testcase semantic is newer than PTA implementation:

```text
TESTCASE_TOO_NEW_FOR_BASELINE
```

Do not sync alone.

## Feature implementation + testcase

If feature is needed:

```text
FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER
```

## PrivateUse1 test enablement

If existing semantics become newly active on NPU:

```text
TEST_ENABLEMENT_REQUIRED
```

## Backend API gap

If generic backend contract changed:

```text
PTA_ADAPTATION_REQUIRED
```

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
  "pta_torch_baseline_tag": "",
  "pta_torch_baseline_commit": "",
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
```

Re-report an old PR only if:

```text
it merged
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
```

## 2. Version Matrix

Mandatory.

| Feature / PR | 2.11 | 2.12 | 2.13 | main | PTA Action |
|---|---|---|---|---|---|

Do not omit any version column.

## 3. Baseline Status

| Item | Value |
|---|---|
| PTA branch | |
| PTA torch baseline tag | |
| PTA torch baseline commit | |
| PyTorch 2.11 | |
| PyTorch 2.12 | |
| PyTorch 2.13 | |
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
Introduced version
2.11 behavior
2.12 behavior
2.13 behavior
main behavior
PTA gap
PTA action
```

## 5. Important PR Lifecycle

| Priority | PR | Area | State | Introduced | Implementation | Test | PTA Impact | Action |
|---|---|---|---|---|---|---|---|---|

Do not list every PR.

Put noise in the filtered section.

## 6. P0/P1 Deep Dive

For each important item:

```text
PR:
Area:
State:
Origin version:

Motivation:

Old behavior:

New behavior:

2.11:
2.12:
2.13:
main:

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

| Test file | Testcase | Assertion semantic | Origin PR | 2.11 | 2.12 | 2.13 | main | PTA Action |
|---|---|---|---|---|---|---|---|---|

This section exists primarily to detect:

```text
test version > implementation version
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

For each open PR include:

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
PR merged
dependency merged
draft → ready
release branch cut
test enabled for PrivateUse1
API stabilized
```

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
torch == 2.11
```

PTA loaded implementation:

```text
_batch_p2p(...) -> dist.batch_isend_irecv(p2p_ops)
```

Required analysis:

```text
Assertion semantic:
all irecv -> individual dispatch

2.11:
legacy batch behavior

2.12:
individual homogeneous dispatch introduced

2.13:
check whether retained/evolved

main:
check latest grouping/schedule behavior

Real HCCL executed:
NO, communication is mocked

Classification:
TESTCASE_TOO_NEW_FOR_BASELINE

PTA action:
Do not debug ProcessGroupHCCL.
Locate origin PR.
Either restore baseline testcase,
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

Example:

```bash
gh search prs --repo pytorch/pytorch --updated ">=$(date -d '8 days ago' +%Y-%m-%d)" --json number,title,state,updatedAt,url
```

Then refine using distributed keywords/labels.

For every selected PR:

```bash
gh pr view <PR> --repo pytorch/pytorch --json number,title,body,state,labels,files,commits,mergeCommit,createdAt,updatedAt,mergedAt,url
```

For diff:

```bash
gh pr diff <PR> --repo pytorch/pytorch
```

For version comparison, use local git tags/branches whenever possible.

Examples:

```bash
git show v2.11.0:torch/distributed/pipelining/schedules.py
git show v2.12.0:torch/distributed/pipelining/schedules.py
git show v2.13.0:torch/distributed/pipelining/schedules.py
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
Which version introduced it?
What is the behavior in 2.11?
What is the behavior in 2.12?
What is the behavior in 2.13?
What is the behavior in main?
Which implementation PR introduced the semantic?
Which testcase validates it?
Is the testcase valid for our PTA baseline?
Which tests will newly run on NPU?
Does ProcessGroupHCCL need adaptation?
What should be backported?
What should not be synchronized?
What must be validated this week?
What should remain on the watchlist?
```

A report that only summarizes PR bodies is incomplete.

A report that does not inspect changed tests is incomplete.

A report that does not compare 2.11/2.12/2.13/main is incomplete.

A report that does not identify implementation ↔ testcase dependency is incomplete.

A report that does not end with concrete PTA actions is incomplete.
