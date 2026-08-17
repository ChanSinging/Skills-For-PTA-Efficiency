---
name: enrichment-and-dependency
description: Weekly scan stage 2 — PR enrichment and mandatory implementation↔test dependency analysis (Steps A-F)
---

# Enrichment and Dependency

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §6 Candidate PR Enrichment
- §7 Mandatory Implementation ↔ Test Dependency Analysis (Steps A-F)

---

# 6. Candidate PR Enrichment

For every candidate that may affect PTA, inspect:

```text
PR title
PR body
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
introduced upstream version
```

## Step D — Check the PTA torch baseline

Check whether the behavior exists in:

```text
PTA torch baseline
```

## Step E — Check for an equivalent PTA adaptation

Check whether PTA has an equivalent adaptation:

```text
same implementation
partial implementation
custom adaptation
no implementation
```

## Step F — Classify the testcase

Only after all steps above.

---
