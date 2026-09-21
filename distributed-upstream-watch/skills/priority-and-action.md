---
name: priority-and-action
description: Weekly scan stage 6 — priority model (P0-P3), Impact Score, PTA action enum, feature matrix, backport decisions
---

# Priority and Action

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §18 Priority Model (P0 / P1 / P2 / P3 condition lists)
- §19 Optional Impact Score (formula and mapping)
- §20 PTA Action Classification (enum extracted to reference/pta-action-enum.md)
- §21 Baseline-relative Feature Matrix
- §22 Backport Decision Rules

## Cross-reference

The NCCL-only four-question check that gates P2 "observe-only" classification lives in `skills/topic-special-rules.md` c10d section. Apply it before promoting an NCCL-touched PR above P2.

---

# 18. Priority Model

Assign every relevant PR one PTA priority.

Priorities apply only to PRs merged into main within the scan window. Open PRs receive no priority and no report entry — the weekly scan covers them when they merge.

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

P0 and P1 PRs flow into stage 6.5 deep analysis ([skills/deep-analysis.md](deep-analysis.md)) immediately after this stage; P2/P3 PRs never do.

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

See reference/pta-action-enum.md for the allowed values.

Never output only:

```text
watch
keep observing
check later
```

without a concrete engineering action.

---

# 21. Baseline-relative Feature Matrix

Every important feature/PR should include this table whenever possible:

| Feature / PR | PTA torch baseline | Upstream target | main | PTA Action |
|---|---|---|---|---|

Example:

```text
| homogeneous P2P dispatch | legacy batch_isend_irecv | individual dispatch (PR #<id>) | EVOLVED | FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER |
```

For each column, prefer semantic state over vague wording.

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
