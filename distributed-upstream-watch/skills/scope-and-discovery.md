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

## 3.0 Hard membership gate (path-based, not label-based)

A PR is a distributed tracking target **only if** BOTH clauses hold:

**Clause 1 — membership**: at least one changed file lives under one of these path prefixes (the §3.1–3.3 lists):

```text
torch/distributed/
torch/csrc/distributed/
torch/testing/_internal/common_distributed.py
torch/testing/_internal/common_fsdp.py
torch/testing/_internal/distributed/
test/distributed/
```

Plus the symm_mem and elastic paths under `torch/csrc/distributed/c10d/symm_mem/` and `torch/distributed/elastic/` (already covered by the prefixes above).

**Clause 2 — scope**: the PR is not scope-excluded (§3.0.1) — not every changed file falls into an excluded class (test-only / non-CUDA backend / docs-only).

GitHub labels like `module: tests/distributed`, `oncall: distributed`, or keyword hits in the title/body are **hints for discovery, not membership criteria**. A PR whose changed files all live outside the prefixes above is **not a distributed PR** for this skill's purposes, even if labeled `module: tests/distributed` — it belongs to its primary module (dynamo, inductor, autograd, profiler, etc.) and must be excluded from the report and from `state.json`.

Rationale: the department's `pytorch-pr-analysis` skill uses label-based membership because it scans all PyTorch PRs. This skill is distributed-only; label leakage across module boundaries (e.g. a dynamo PR that affects distributed tests) would pollute the distributed report. Path-based membership is the hard gate.

If a PR touches both distributed paths and non-distributed paths, it is a distributed PR (the distributed portion is analyzed; the rest is noted as context) — unless every changed file is scope-excluded (§3.0.1).

## 3.0.1 Scope exclusions (test-only / non-CUDA backend / docs-only)

A PR is **scope-excluded** when EVERY changed file falls into at least one of the three classes below. Any single file outside E1∪E2∪E3 (a generic-path file, a CUDA/NCCL path file, etc.) keeps the PR in scope; mixed PRs (implementation + tests, generic code + docs) are always kept.

- **E1 test**: path starts with `test/` or `torch/testing/_internal/`.
- **E2 non-CUDA backend**: the file is a non-CUDA backend implementation path (patterns below), or the whole PR's changes are confirmed non-CUDA-backend-only by label + content judgment (for files on generic paths whose changes take effect only on that backend — ROCm-only branches, hipification, backend wiring).
- **E3 docs**: path starts with `docs/`, or ends with `.md` / `.rst`.

Judgment mode: E1/E3 are pure path checks, no content inspection (a `.py` docstring-only change is NOT E3). E2 combines path patterns + labels + content judgment — path patterns and labels mark candidates; the content judgment (whether every change takes effect only on that non-CUDA backend) is made by the scanning AI, not the script.

E2 path patterns (directory segments / suffixes / filename tokens):

```text
aten/src/ATen/hip/          aten/src/ATen/native/hip/       *.hip
aten/src/ATen/xpu/          aten/src/ATen/native/xpu/
aten/src/ATen/mps/          aten/src/ATen/native/mps/
aten/src/ATen/native/mtia/  torch/csrc/{xpu,mps,mtia}/
c10/{hip,xpu}/              torch/utils/hipify/
torch/csrc/distributed/c10d/ProcessGroupXCCL*
filename tokens: _xpu / _mps / _mtia / _rocm / _hip (match exact path segments or name tokens; hipify-like near-misses must not match)
```

E2 label hints (case-insensitive substring match; evidence for the AI judgment, never the sole basis):

```text
rocm / module: rocm / ciflow/rocm* / module: xpu / ciflow/xpu /
module: mps / ciflow/mps / module: mtia / module: hpu
```

E2 content principle (AI): exclude only when every change in the PR takes effect solely on that non-CUDA backend. If any change touches a generic contract or generic-path semantics — whatever the motivation — keep the PR. HPU is largely out-of-tree; rely on labels + content judgment.

Explicitly kept (never E2):

- CUDA / NCCL / NVSHMEM (NVIDIA stack) — NCCL-only PRs are the main source of the c10d four-question check;
- openreg / out-of-tree registration machinery (generic, directly relevant to PrivateUse1/NPU);
- Gloo / MPI / UCC (generic / cross-backend);
- `.pyi` / build-file-only PRs (not docs by path — they may declare interface changes).

Consequence: a scope-excluded PR is not tracked, not analyzed, and never enters `state.json` / `pr_notes` / the report body; it appears only in the report's funnel counts and the Misc context list. Exclusion runs at Stage C (§5.1), before Stage D merge verification — excluded PRs are not merge-verified and their merge state stays unknown to the report.

## 3.1 NOT tracked (additional exclusions)

- merges and cherry-picks onto release/stable branches (e.g. release/2.13)
- maintenance-branch patches for already-released versions
- non-PR direct commits
- open PRs at any priority: an open PR is not a tracking target, gets no
  analysis, and appears nowhere in the report. The weekly scan will pick it up
  when it merges, so there is no need to pre-track it.
- closed-without-merge PRs (`merge_commit_sha` is null on GitHub API, or the merge commit does not exist in pytorch main) — excluded from report, state.json, and pr_notes
- non-distributed PRs that merely mention distributed keywords in title/body/labels (e.g. a dynamo PR labeled `module: tests/distributed` because it affects distributed test tracing) — excluded per §3.0 hard gate
- test-only PRs — every changed file under `test/` or `torch/testing/_internal/` (§3.0.1 E1)
- non-CUDA-backend-only PRs — every changed file is backend-exclusive (ROCm/HIP, XPU, MPS, MTIA, or HPU) (§3.0.1 E2)
- docs-only PRs — every changed file under `docs/` or ending in `.md` / `.rst` (§3.0.1 E3)

Release branch information is background reference for the version-drift / alignment window only, never a tracking or statistics target.

## 3.2 Core Distributed Runtime (paths enumerated for the §3.0 gate)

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

## 3.3 Parallelism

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

## 3.4 Distributed Test Infrastructure

Testcase and test-infra changes shipped inside an in-scope PR are first-class upstream changes — the implementation + tests paired shape is the normal high-value carrier (they still enter Stage 2.5 gap checks, testcase classification, and validation plans). A **test-only** PR (every changed file under `test/` or `torch/testing/_internal/`) is scope-excluded (§3.0.1 E1) and gets no analysis.

Always monitor (within in-scope PRs):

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

Important rule (applies within in-scope PRs only):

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

## 5.1 Search procedure (hard gate, mandatory)

GitHub's issues/PRs search API does **not** support the `path:` qualifier (it only works on the code-search endpoint). Therefore the scan MUST proceed in three stages — keyword/label search is a discovery hint only, never a membership criterion:

```text
Stage A — Enumerate
  Query: repo:pytorch/pytorch is:pr closed:<window> base:main
  (use closed: not merged: — the merged_at field is unreliable in some API environments;
   merge status is verified in Stage C)
  Collect ALL hits (typically 50-200 per week). Do NOT keyword-filter at this stage.

Stage B — Fetch files
  For every PR from Stage A, GET /repos/pytorch/pytorch/pulls/{num}/files (paginated).
  This is the expensive step (~N API calls) but the only way to apply the §3.0 hard gate.

Stage C — Apply hard gate (§3.0: membership ∧ scope)
  Keep a PR iff BOTH hold:
    (a) membership — at least one changed file starts with one of the §3.0 prefixes:
          torch/distributed/
          torch/csrc/distributed/
          test/distributed/
          torch/testing/_internal/common_distributed.py
          torch/testing/_internal/common_fsdp.py
          torch/testing/_internal/distributed/
    (b) scope — the PR is not scope-excluded (§3.0.1): NOT every changed file is
        E1 test / E2 non-CUDA backend / E3 docs.
  Discard non-members (not distributed PRs, regardless of labels or title keywords);
  record scope-excluded members in the report funnel + Misc context list, then discard them.

Stage D — Verify merge
  For each hard-gate-passed PR, verify merge_commit_sha is non-null AND the commit
  exists in pytorch main (GET /repos/pytorch/pytorch/commits/{sha}).
  Exclude closed-without-merge PRs from the report and state.json.
```

Labels (`module: tests/distributed`, `oncall: distributed`) and title/body keywords are **discovery hints only** — they may justify a closer look at a PR that passed Stage A, but they NEVER override the Stage C hard gate (membership ∧ scope). A PR whose files all live outside the §3.0 prefixes is not a distributed PR, even if labeled `module: tests/distributed`.

Membership in this week's statistics is decided by the `closed:` date (Stage A) plus the Stage C hard gate (membership ∧ scope exclusion) plus merge verification (Stage D).

See reference/search-queries.md for the Stage A query templates.

All queries must include `base:main` to exclude release-branch merges.

Search results are candidates only.

Never classify PTA impact from title alone.

---
