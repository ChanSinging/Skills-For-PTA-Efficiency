---
name: enrichment-and-dependency
description: Weekly scan stage 2 — PR enrichment and mandatory implementation↔test dependency analysis (Steps A-F)
---

# Enrichment and Dependency

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §6 Candidate PR Enrichment
- §6.5 PTA Master Test-File Gap Check (Stage 2.5)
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

# 6.5. PTA Master Test-File Gap Check (Stage 2.5)

Runs at the end of stage 2 for every PR that will appear in this week's report: newly analyzed PRs, legacy PRs re-commanded by the report's Final Weekly Actions, and gap-filled PRs (module Output deep dives / the Final Weekly Actions do-not-sync block / PR Change Classification of the report). PRs not listed in the report are not checked.

Scope: every changed file of the PR whose path starts with `test/` or `torch/testing/_internal/` — all change types (added / modified / removed: a removed file missing from PTA master breaks the delete patch just the same). Files outside these prefixes are not checked.

Each in-scope path is checked against the reference tree where that path class lives. The PTA fork (Ascend/pytorch) carries torch as a pip dependency (`requirements.txt`) — the `torch/` source tree is NOT in that repo — so the two path classes have different references:

- `test/` paths → the PTA fork's own test tree: Ascend/pytorch `master` (whether the file exists where the agent could act on it in the PTA repo).
- `torch/testing/_internal/` paths → the torch source at the baseline commit in upstream pytorch (`torch_baseline_commit`, report §3) — whether the file the PR modifies exists in the baseline source the patch applies to.

```bash
# test/ paths
curl -s -o /dev/null -w "%{http_code}" \
  -H "Authorization: Bearer $GITHUB_TOKEN" \
  "https://api.github.com/repos/Ascend/pytorch/contents/<path>?ref=master"
# torch/testing/_internal/ paths
curl -s -o /dev/null -w "%{http_code}" \
  -H "Authorization: Bearer $GITHUB_TOKEN" \
  "https://api.github.com/repos/pytorch/pytorch/contents/<path>?ref=<baseline_commit>"
```

- `200` → present; no gap.
- `404` → missing: append the path to the PR's `test_file_gap` list.
- any other status (403 rate limit, 5xx, network error) → append the path to `test_file_gap` AND set `test_file_gap_unknown: true` — fail-safe: an unverifiable file is treated as a gap; never silently pass.

Deduplicate: one API check per distinct path per scan (cache the result; several PRs touching the same test file check it once).

PRs with no in-scope files get no check and no fields. Observe/NO_ACTION PRs are checked too (they appear in PR Change Classification); the marker is informational for them because they never enter the adapt agent's execution queue.

Outputs:

- `state.json` `seen_prs.<pr>.test_file_gap` (array of missing paths) and `seen_prs.<pr>.test_file_gap_unknown` (true when any check failed); omit both when there is no gap. Re-check and overwrite both fields every week the PR is listed again in the report (PTA master advances; a gap can close or open).
- The report's Test File Gaps section and the `PTA_MASTER_TEST_GAP` row markers (rendering rules in [skills/validation-output-state.md](validation-output-state.md) §27).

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
