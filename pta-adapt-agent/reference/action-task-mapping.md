# PTA Action → Task Type Mapping

Authority for S1 task planning. Forward table (action → task) and reverse table (task → actions). English only.

## Forward: action → task type

| PTA action (from distributed-upstream-watch reference/pta-action-enum.md) | Task type | Executed in |
|-----------|-----------|-------------|
| `PTA_ADAPTATION_REQUIRED` | ADAPT | S4 loop |
| `TEST_ENABLEMENT_REQUIRED` | TEST_ENABLE | S4 loop |
| `BACKPORT_CANDIDATE` | BACKPORT | S4 loop |
| `FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER` | BACKPORT | S4 loop |
| `CANN_HCCL_DEPENDENCY_CHECK` | DEP_CHECK | S3 + report |
| `MUST_FOLLOW` | FOLLOW | watchlist, not executed |
| `TESTCASE_TOO_NEW_FOR_BASELINE` | DEFER | do-not-sync list |
| `MONITOR_UPSTREAM` | OBSERVE | observe list, not executed |
| `NO_ACTION` | OBSERVE | observe list, not executed |

## Reverse: task type → actions

| Task type | Source actions | Executed in |
|-----------|----------------|-------------|
| ADAPT | `PTA_ADAPTATION_REQUIRED` | S4 loop |
| TEST_ENABLE | `TEST_ENABLEMENT_REQUIRED` | S4 loop |
| BACKPORT | `BACKPORT_CANDIDATE`, `FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER` | S4 loop |
| DEP_CHECK | `CANN_HCCL_DEPENDENCY_CHECK` | S3 + report |
| FOLLOW | `MUST_FOLLOW` | watchlist |
| DEFER | `TESTCASE_TOO_NEW_FOR_BASELINE` | do-not-sync list |
| OBSERVE | `MONITOR_UPSTREAM`, `NO_ACTION` | observe list |

## Non-goals for the agent

Tasks with task_type FOLLOW / DEFER / OBSERVE never enter the S4 execution loop and never get a branch.
