---
name: scope-and-discovery
description: Weekly scan stage 1 — monitoring scope, upstream signals, candidate PR discovery
---

# Scope and Discovery

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §1 Required Inputs
- §2 Version Model (body; mission summary lives in SKILL.md)
- §3 Monitoring Scope
- §4 Upstream Discovery Signals
- §5 Weekly Search Strategy (query templates extracted to reference/search-queries.md)

---

# 1. Required Inputs

Before every run, resolve the following values:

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

If the current PTA baseline is unknown, mark:

```text
BASELINE_UNKNOWN
```

and do not recommend testcase synchronization until the baseline is resolved.

---

# 2. Version Model

Every feature, semantic change, and testcase change must be analyzed through the baseline-relative model:

```text
Feature / testcase semantic
        |
        +--> PTA current torch baseline state
        |
        +--> upstream target version state
        |
        +--> upstream main state
        |
        +--> PTA action
```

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

For every important item, determine:

```text
origin_pr
origin_commit
old_behavior
new_behavior
exists_in_pta_baseline   (YES / NO / PARTIAL)
pta_gap
```

Use one of these state values for each column:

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

PyTorch follows trunk-based development: every change must first be submitted as a PR and merged into the main branch before it can reach any release branch.

Tracking target = every distributed-related PR merged into main within the scan window (by merged date).

NOT tracked:
- merges and cherry-picks onto release/stable branches (e.g. release/2.13)
- maintenance-branch patches for already-released versions
- non-PR direct commits
- open PRs at any priority: an open PR is not a tracking target, gets no
  analysis, and appears nowhere in the report. The weekly scan will pick it up
  when it merges, so there is no need to pre-track it.

Release branch information is background reference for the version-drift / alignment window only, never a tracking or statistics target.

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

Also inspect release milestones and release-feature requests — used only as priority and planning background, never extending the tracking scope to release branches.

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

Statistics criterion: all distributed-related PRs with merged date within the scan window and base main — capture the full set first, then classify by priority and noise rules. Do not truncate by label or count.

Track merged PRs only. Do not collect, analyze, or report open PRs — no priority exception, no "high-value open PR" carve-out. The weekly scan covers an open PR when it merges.

Search only:

```text
merged PRs
```

Membership in this week's statistics is decided by the `merged:` date, not the updated/created date.

Run independent search families.

See reference/search-queries.md for the query templates.

All merged queries must include `base:main` to exclude release-branch merges; for every hit, re-check the merged date and base branch to keep the statistics criterion consistent.

Search results are candidates only.

Never classify PTA impact from title alone.

---
