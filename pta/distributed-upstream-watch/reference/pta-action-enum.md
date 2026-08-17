---
name: pta-action-enum
description: Allowed values for the PTA action field, with one-line meaning
---

# PTA Action Enum

Used by `skills/priority-and-action.md`. Every P0/P1 item must end with exactly one primary action from this list.

## Allowed values

| Value | Meaning |
|-------|---------|
| `MUST_FOLLOW` | Must track and follow upstream changes without delay |
| `BACKPORT_CANDIDATE` | Candidate for backporting to the current PTA baseline branch |
| `FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER` | Follow both the upstream implementation and its tests as a single unit |
| `TEST_ENABLEMENT_REQUIRED` | Upstream change requires enabling or wiring up a test on the PTA side |
| `TESTCASE_TOO_NEW_FOR_BASELINE` | Test case depends on capabilities newer than the current PTA baseline |
| `PTA_ADAPTATION_REQUIRED` | Upstream change requires an adaptation in the PTA adapter layer |
| `CANN_HCCL_DEPENDENCY_CHECK` | Action depends on a CANN or HCCL version dependency check |
| `MONITOR_UPSTREAM` | Track upstream evolution; no immediate engineering action yet |
| `NO_ACTION` | No action needed for the current PTA baseline |

## Forbidden outputs

Never output only `watch`, `keep observing`, or `check later` without a concrete engineering action from the table above.
