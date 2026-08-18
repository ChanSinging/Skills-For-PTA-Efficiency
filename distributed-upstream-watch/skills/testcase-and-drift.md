---
name: testcase-and-drift
description: Weekly scan stage 3 — testcase classification (8 classes) and baseline drift detection
---

# Testcase and Drift

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §8 Testcase Classification (BASELINE / FEATURE / BACKEND_ENABLEMENT / TEST_INFRA_REFACTOR / REGRESSION / CUDA_NCCL_SPECIFIC / TESTCASE_TOO_NEW_FOR_BASELINE / UNKNOWN_DEPENDENCY)
- §9 Baseline Drift Detection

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
2. locate loaded module:
   module.__file__
3. inspect actual implementation source
4. inspect testcase at PTA torch baseline
5. inspect testcase at upstream target version
6. identify semantic-change PR
7. compare implementation and testcase commits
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

If all communication APIs are mocked and failure occurs before real backend execution:

> Do not blame HCCL/NPU.

---
