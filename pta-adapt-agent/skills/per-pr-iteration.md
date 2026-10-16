---
name: per-pr-iteration
description: PTA adapt agent stage S4 — the per-PR handling loop: triage each task (verify = single test run, no branch/commit; adapt = branch + code + patch + tests), dispatch one work unit per task through adapt_pr.sh, classify failures (apply / compile / test semantic drift / NPU-specific / flaky), fix and retry, account attempts, write failure_memory, and validate in the report's Layer 1-4 order
---

# Per-PR Iteration (S4)

S4 executes the plan's execution queue one task at a time. Each task is one work unit run through `adapt_pr.sh` in one of two handling modes — **verify** (a single test run + conclusion, no branch, no code commit) or **adapt** (branch + code + patch + test cases) — followed by failure analysis, fix, and retry until the task is done or the attempt cap is reached. S4 runs only after S3 returned `BASELINE_READY`. If any rule below is ambiguous, stop and ask the orchestrator — never invent an action, a fix, or a test.

## 1. Input

Resolve all inputs before starting. Missing input = stop, do not iterate.

1. **Task plan**: `$PTA_AGENT_ROOT/plan_<week>.md` — S4 consumes ONLY the execution rows: `task_type` ∈ {ADAPT, TEST_ENABLE, BACKPORT}. Rows with `task_type` ∈ {DEP_CHECK, OBSERVE, DEFER, FOLLOW} are not S4 work: DEP_CHECK executed in S3, OBSERVE/DEFER/FOLLOW never enter the loop (mapping authority: `../reference/action-task-mapping.md`). Every execution row has `status` `pending`/`in_progress` and a planned handling: the adapt branch `adapt/<week>/<pr>_<priority>` (adapt handling) or `—` (verify handling — single test run, no branch; Section 2 step 2).
2. **Adapt-agent state**: `$PTA_AGENT_ROOT/state.json` — the task records (same `id`s as the plan; fields per `tools/tests/fixtures/state_sample.json`: `id`/`pr`/`action`/`task_type`/`priority`/`branch`/`status`/`attempts`/`max_attempts`/`result`/`notes`), the `failure_memory` list, and `baseline.status` (must be `BASELINE_READY`). All runtime paths use the absolute `$PTA_AGENT_ROOT` (SKILL.md §1) — S4 invokes the tools with it even though the loop runs inside the fork clone (`cd "$PTA_TORCH_FORK_DIR"`), where a relative `.pta_adapt_agent` would resolve inside the clone.
3. **Weekly report**: `.pta_upstream_watch/report_<date>.md` — the module Output validation plans (Layer 1-4 test lists, Section 7), module Output drift rows (drift evidence, Section 3.4), module Output dependency rows.
4. **Tools**: `tools/adapt_pr.sh`, `tools/run_tests.py`, `tools/env_check.py` in the pta-adapt-agent repo (build.sh runs inside adapt_pr.sh).
5. **Recipe file**: `$PTA_AGENT_ROOT/build_cmd.sh` (persisted by S3) — `PTA_TORCH_FORK_DIR` is the pytorch fork clone that work units run in (Section 2).

Rows carrying the note "await baseline upgrade" run only when `baseline.status == "BASELINE_READY"` AND `baseline.tag` equals the report's Baseline Status tag (S3 guarantees this before handing control); otherwise leave them untouched and continue — they are gated, not broken.

## 2. Loop per Task (run the work unit)

Process the execution rows in plan order (Section 4 of `skills/task-planning.md`). One row = one task = one loop. S4 is sequential — never parallelize rows. A failed or deferred task NEVER blocks the next row (Section 5).

Each task is one work unit run through `adapt_pr.sh` in one of two handling modes:

- **verify** — a single test run + conclusion; NO branch, NO code commit.
- **adapt** — branch + code + patch + test cases.

For each row, in this exact order:

1. **Consult failure_memory first** (Section 6): if a stored `pattern` matches this task's expected failure — same PR class, or the task's carried deferral note — apply the recorded `solution` directly instead of re-deriving it.

2. **Triage the handling (verify vs adapt)** — the plan row carries the provisional handling (branch `—` = verify, branch name = adapt; `skills/task-planning.md` Section 2.5). Confirm it against the current evidence BEFORE running anything. The three cases:

   | # | Evidence | Handling |
   |---|----------|----------|
   | 1 | The PR updates only test material (its PTA-relevant diff is test files) | **verify** |
   | 2 | The PR adds non-test code, and the NPU-side check finds nothing to add or change: no functionality to add in `torch_npu/csrc/distributed`, no test cases to add or modify in `torch_npu/distributed` (the upstream semantics reach NPU unchanged through the existing adapter) | **verify** |
   | 3 | The PR genuinely needs NPU adaptation — new functionality in `torch_npu/csrc/distributed` (op bindings, symmetric memory, ...), an adapter source fix, and/or new or modified test cases in `torch_npu/distributed` | **adapt** |

   - The NPU-side check reads the torch_npu source in the fork clone (paths `torch_npu/csrc/distributed` and `torch_npu/distributed`, relative to `$PTA_TORCH_FORK_DIR`), together with the report's per-PR deep-dive verdict fields (adaptation-needed / verification-needed), the module Output analysis, `.pta_upstream_watch/pr_notes/<pr>.md`, and the explain-code skill when the mapping is unclear.
   - The execution-time triage decides; the plan's assignment is provisional in both directions. Record every deviation from the plan in the task's `notes` (e.g. `plan: verify; escalated to adapt: <class>`). Defaults when the evidence is inconclusive: TEST_ENABLE → verify; ADAPT / BACKPORT → adapt.
   - **verify** → the task record's `branch` is `""`: clear a planned branch carried in the record (the record feeds the report's branch list; the plan file itself is never modified).
   - **adapt** → the task record's `branch` is `adapt/<week>/<pr>_<priority>` (compute it when the plan cell is `—`).

3. **Set the task in_progress**: write `status: "in_progress"` to the task record in `state.json`.

4. **Enter the fork clone — MANDATORY**: `cd "$PTA_TORCH_FORK_DIR"`. `adapt_pr.sh` operates on the git repository of the CALLER's current working directory; invoked from anywhere else, it creates the branch and applies the change in the wrong repository. The fork clone is the repository of record for the work unit. Both handling modes require a clean tracked tree (no staged/unstaged tracked changes): task work lives as commits on its branch, and build by-products are not task work — restore tracked leftovers (`git checkout -- .`) before running.

5. **Verify path (verify handling)** — one test run, no branch, no commit:

   ```bash
   cd "$PTA_TORCH_FORK_DIR"
   export ATTEMPTS=<this run's attempt count>     # recorded into result.json
   "<pta-adapt-agent>/tools/adapt_pr.sh" \
     --week <week-label from plan> --pr <N> --priority <P> --action <A> \
     --baseline-ref <baseline commit from plan header> \
     --verify [--patch <test-only patch file>] \
     --tests <the PR's test path or the corresponding layer test path (Section 7)> \
     --root "$PTA_AGENT_ROOT"
   ```

   The tool checks out the baseline ref, applies `--patch` uncommitted when passed, runs the test cases ONCE, reverts the patch, and writes `result.json` with `branch: ""` and `build: "n/a"`. `--commits` / `--skip-build` / `--skip-test` are invalid with `--verify`. Pass `--patch` when the PR's cases are not already in the fork's test tree (the PR's test diff, regenerated against the baseline); omit it when the cases already exist there and only need a run. There is no branch to verify (step 6.4 does not apply) — continue with step 7.

   **Verify → adapt escalation**: a verify run whose tests fail is classified per Section 3 like any test-phase failure (environment class → Section 3.3 no-burn path; flaky candidate → Section 4's single rerun). A genuine test failure (semantic drift / code-API / healthy-env NPU) means the PR does NOT adapt natively: record `escalated to adapt: <class>` in `notes`, set the record's `branch` to `adapt/<week>/<pr>_<priority>`, and continue on the adapt path (step 6) — the failed verify run consumed its attempt (Section 5).

6. **Adapt path (adapt handling)** — branch + code + patch + tests:

   1. **Resolve the change source by task_type**:
      - `BACKPORT` → `--commits <sha1,sha2,...>` — cherry-pick the upstream merge commit(s) (module Output backport rows).
      - `ADAPT`, `TEST_ENABLE` → `--patch <file>` — a patch file carrying the upstream diff (plus the NPU-side changes), regenerated against the baseline.
      `--patch` and `--commits` are mutually exclusive; exactly one is passed.
   2. **Ensure a clean branch**: `adapt_pr.sh` exits 1 with "branch/baseline failed" when the branch `adapt/<week>/<pr>_<priority>` already exists (`git checkout -b` is not idempotent). Before EVERY invocation, delete a leftover branch: `git branch -D adapt/<week>/<pr>_<priority>` (local only; agents never push). The week label, pr and priority come from the plan row's branch (e.g. `adapt/2026-W34/189863_P1` → `--week 2026-W34 --pr 189863 --priority P1`).
   3. **Invoke the work unit**:

      ```bash
      cd "$PTA_TORCH_FORK_DIR"
      export ATTEMPTS=<this run's attempt count>     # recorded into result.json
      "<pta-adapt-agent>/tools/adapt_pr.sh" \
        --week <week-label from plan branch> --pr <N> --priority <P> --action <A> \
        --baseline-ref <baseline commit from plan header> \
        --patch <file> | --commits <sha1,sha2,...> \
        --tests <layer test path from the module Output validation-plan layer lists (Section 7)> \
        [--skip-build] --root "$PTA_AGENT_ROOT"
      ```

      `--action` is the plan row's `action` value; `--baseline-ref` is the commit from the plan header's baseline line (the `baseline.commit` in `state.json`). The applied change is committed on the branch — the branch diff is the deliverable (`git diff <baseline.commit>..<branch>`). `--skip-test` is NEVER passed by S4 — a row whose validation cannot run is deferred (Section 5), not skipped. `--skip-build` is used only for test-only `TEST_ENABLE` rows (the patch touches no torch source) whose baseline build is already verified this week; otherwise build and test both run.
   4. **Verify the branch was created in the fork clone** — after the invocation returns 0, confirm: `git -C "$PTA_TORCH_FORK_DIR" rev-parse --verify "adapt/<week>/<pr>_<priority>"`. If the branch is missing despite exit 0, stop and ask the orchestrator — the work unit ran in the wrong repository.

7. **Exit contract**: exit 0 = work unit handled — `result.json` exists at `$PTA_AGENT_ROOT/workdirs/<pr>/result.json`; its `status` is `"failed"` (handled failure) or `"done"`. Exit 1/2 = script error (no `result.json`): fix the invocation (usage) or the git state (leftover branch, missing baseline ref, dirty tree, missing commit identity), do NOT treat it as a PR failure, do NOT consume an attempt (Section 5), re-run the unit.

8. **Read the result**: load `$PTA_AGENT_ROOT/workdirs/<pr>/result.json` — keys `task`/`pr`/`branch`/`action`/`priority`/`status`/`build`/`tests`/`attempts`/`notes`. Then classify per Section 3.

## 3. Failure Analysis Procedure

Classify the outcome, then decide fix or finish. The EVIDENCE SOURCE decides the class first (build phase vs test stderr); the keyword table applies to test stderr only.

### 3.1 Build-phase failures (result.json `status == "failed"`)

- `build == "apply"` → the upstream change did not apply on the baseline (git apply --check / cherry-pick conflict; in verify handling, the test-only patch did not apply). Class: **apply mismatch / baseline drift** — the patch context no longer matches, the cherry-picked commit is not in the baseline's history, or the change is too new for the baseline. Investigation: regenerate the patch against `--baseline-ref`; consult the module Output drift rows and failure_memory patterns. Fix or defer per Sections 3.5/5.
- `build == "failed"` → the compile step failed. Class: **compile error**. Evidence: the build log `$PTA_AGENT_ROOT/logs/build_<branch>.log` (build.sh appends the full output and prints the first ~50 error lines on failure). Diagnostics look like `foo.cpp:123:10: error: no member named 'is_hccl_available'`, `error: use of undeclared identifier`, `fatal error: ... No such file or directory`. A compile diagnostic may contain ecosystem words (e.g. `hccl`) — it is STILL a compile error because it arrived from the build log, never from test stderr; the class follows the evidence source, not the keywords.

### 3.2 Test-phase failures (result.json `status == "done"`)

The unit built and tests ran; failures live in `tests`. `tests.summary` counts `pass`/`fail`/`skip`/`error`; each `tests.tests[]` entry carries `name`, `class`, `status`, `duration`, `stderr_tail` (truncated to 2000 chars). Top-level flags: `timeout`, `resource_blocked`, `junit`.

- `tests.resource_blocked == true` → no NPU card became available in the wait window. Rerun the tests once per Section 4; still blocked → environment path (Section 3.3).
- `tests.timeout == true` → the suite exceeded the timeout. Treat as flaky first (Section 4); a repeat timeout is a real failure — classify it from the hung test's stderr.
- Otherwise, every `fail`/`error` test is classified from its `stderr_tail` with the keyword table, applied IN THIS ORDER:

| # | Keyword evidence in `stderr_tail` | Class | Investigation path |
|---|-----------------------------------|-------|--------------------|
| 1 | `HCCL` / `hccl` / `HCCL init` / `NPU` / `npu` / `CANN` / `HCCN` / `Ascend` / `acl` / `device` / `No such device` | **NPU-specific failure** (e.g. HCCL init) | environment/dependency check (DEP_CHECK-class), NOT upstream semantics — Section 3.3 |
| 2 | `ImportError` / `AttributeError` / `No module named` / `undefined symbol` / `undefined name` | **code/API-level** (compile-adjacent) | source fix via the explain-code skill on fork/torch_npu code |
| 3 | `AssertionError` / `assert` / `expected` / `got` | **test semantic drift** | upstream testcase analysis — Section 3.4 |
| 4 | anything else | **flaky candidate** | Section 4 |

A `skip` is never a failure; record the skip reason in notes (it is often a layer-gating signal, Section 7).

### 3.3 NPU-specific failure — environment vs PR discriminator

An NPU-class message does NOT automatically mean the environment is broken. Discriminate with `env_check.py` (real run; `--dry-run` is tool self-testing only and never used in production):

```bash
python "<pta-adapt-agent>/tools/env_check.py" --report <weekly report path>
```

1. Output confirms an environment problem — `npu_cards == 0`, or `baseline_matches == false`, or non-empty `errors`, or `hccl_version`/`cann_version` `UNKNOWN` → **environment issue confirmed**. Environment problems are not PR adaptation work (spec §7): write the failure_memory entry (Section 6), mark the task `deferred` with notes `"environment issue, escalated to a human (spec §7)"` — attempts are NOT burned on it — and escalate. Do not classify the PR as failing.
2. Output shows a healthy environment (`npu_cards > 0`, `baseline_matches == true`, versions present) → the failure is NOT environmental: it is PR-caused — the adapted code path reaches an API the baseline/HCCL stack does not provide. Reclassify by the row's keywords (table rows 2/3) and fix the source with the explain-code skill, then rerun.

Example: `RuntimeError: HCCL init failed` with `npu_cards == 0` → environment issue, failure_memory + escalate. The same message with a healthy `env_check` → the PR's changed init path fails on the NPU stack → code-level fix via explain-code.

### 3.4 Test semantic drift — upstream testcase analysis

Drift means the test encodes a semantic the baseline does not have (module Output drift verdict `TESTCASE_TOO_NEW_FOR_BASELINE`, implementation/test version mismatch). Procedure: read the upstream PR and compare the test at upstream main vs. the baseline tag (`git show <baseline_tag>:<test file>` vs `git show origin/main:<test file>`); consult the module Output dependency/drift/validation rows; then decide one of: (a) fix the test to the baseline semantic, (b) backport implementation+test together (module Output backport rows), or (c) defer with the classification recorded in notes (Section 5). Never "fix" a test by deleting its assertions without recording the classification.

### 3.5 Locate source, fix, rerun

For code-level classes (compile, code/API, drift-fixable, healthy-env NPU), use the explain-code skill to analyze the fork/torch_npu source, make the fix ON the task branch in the fork clone, then rerun. A verify-handling task escalates to adapt first (Section 2 step 5) — these fixes land on a branch, never on the bare baseline:

- `--patch` tasks: regenerate the patch from `git diff <baseline-ref>..<branch>` (fix included); the new patch is the input of the next work unit.
- `--commits` tasks: commit the fix on the branch locally and append the fix commit sha to the `--commits` list (upstream merge commit(s) first).
- Re-enter Section 2 steps 6.2-6.3 — delete the branch first; a fresh work unit always starts from baseline-ref.

## 4. Flaky Policy

Any failure landing in table row 4 — and any `timeout`/`resource_blocked` flag — gets exactly ONE rerun of the tests ONLY (no rebuild):

```bash
cd "$PTA_TORCH_FORK_DIR"   # same repository the unit ran in
python "<pta-adapt-agent>/tools/run_tests.py" --tests "<same layer test path as the unit (Section 7)>" --json "$PTA_AGENT_ROOT/workdirs/<pr>/tests_rerun.json" --wait-cards
```

- Rerun passes → the failure was flaky: record `flaky` in the task notes, keep `status: "done"` (the rerun result replaces `tests` in the task result).
- Rerun fails → real failure: re-enter Section 3 classification (it must now land in rows 1-3; if it still lands in row 4, stop and ask the orchestrator).
- Verify handling: the verify run reverted its test-only patch, so re-apply it uncommitted before the rerun (`git apply <patch>` against the baseline ref) and revert it again after — the rerun still consumes no attempt.

One rerun per failure, never more — the rerun is not a retry budget.

## 5. Attempt Accounting

- Every `adapt_pr.sh` invocation (Section 2 steps 5 / 6.3, either handling mode — a verify run is a work unit like an adapt run) consumes exactly ONE attempt: `attempts = attempts + 1`, written both to the exported `ATTEMPTS` (so `result.json.attempts` records it) and to the task record in `state.json`. Script errors (exit 1/2) and the flaky test-rerun consume nothing.
- **Exception — environment/resource class consumes ZERO attempts**: when the invocation's failure is classified as environment-confirmed (Section 3.3) or resource-blocked after its single rerun (Sections 3.2/4), the attempt increment made at Section 2 steps 5/6.3 is rolled back in the task record (`state.json.attempts` returns to its pre-invocation value) — such an invocation burns no attempt (authority: `failure-and-gate.md` Section 4.2). The classification moment is AFTER reading `result.json` (Section 2 step 8) and BEFORE the fix/defer loop (Sections 3.5/5); only that verdict decides the rollback. `result.json.attempts` keeps the exported value (it records the unit's run, not the cap accounting).
- After the run: `result.json.status == "done"` AND no failing test in `tests.summary` AND at least one test was actually executed (`tests.tests` non-empty; `tests.crash == true` — pytest non-zero exit with no parsed testcases, e.g. segfault/OOM/INTERNALERROR or "no tests collected" — or an empty `tests.tests` is NEVER a done-pass) → task `status: "done"`, `result` = the result.json object, notes finalized. Anything else → the task stays `in_progress` and the loop continues (Section 3).
- Cap: when `attempts >= max_attempts` (3) and the task is not `done` → write `status: "deferred"`, `notes` = the failure reason AND the remaining work (what the next attempt must do), then move to the NEXT plan row. A deferred task never blocks other tasks.
- Deferred rows are re-evaluated next week by S1-S2 (`skills/task-planning.md` §3: re-created with `attempts` reset to 0 when the deferral condition is resolved or the report re-commands the action).

## 6. failure_memory

`state.json.failure_memory` is a list of `{"pr": N, "pattern": "<reusable failure signature>", "solution": "<resolution path>"}`.

- **Write**: every time a root cause is located (any class — apply, compile, drift, NPU, flaky-confirmed), append one entry. `pattern` must be reusable across same-class PRs — the failure signature, not PR prose (e.g. `"RuntimeError: HCCL init failed"`, `"no member named 'is_hccl_available'"`, `"assert batch_isend_irecv not called"`). `solution` is the resolution path taken (e.g. `"environment issue — verify HCCL stack, escalate (spec §7)"`). Do not append a duplicate (same pattern + same solution).
- **Read**: BEFORE starting any task (Section 2 step 1), scan `failure_memory` for a pattern matching the task's PR class or carried deferral note; apply the recorded solution directly. This is what next week's same-class PRs consult — a well-written pattern is what makes the memory reusable.
- Entries written this week are also visible to S5-S6 (the report stage) for the BLOCKED/human-attention markers.

## 7. Validation Alignment (module Output validation plan, Layer 1-4)

For rows whose module Output validation plan prescribes layers, verify in the fixed order: **Layer 1 Python/Mock → Layer 2 CPU/Gloo → Layer 3 NCCL reference → Layer 4 NPU/HCCL**. The `--tests` path for the work unit and reruns comes from the layer lists of the row's PR (module Output validation plan) and is passed via the tools' `--tests` parameter: `adapt_pr.sh ... --tests <layer test path>` for the work unit (Section 2 steps 5/6.3, both handling modes) and `run_tests.py --tests <layer test path>` for the rerun (Section 4). The agent passes the layer-appropriate test path for the row; when the report prescribes no narrower layer list, the tool default `test/distributed/...` (the full distributed suite) applies.

- Layer 1 failure (mock-level: signature, decorator, control flow, grouping) is a testcase/baseline mismatch verdict — STOP: do not proceed to Layer 4. Classify (drift, Section 3.4) and record.
- Layer 3 is the upstream/NCCL reference: take the result from the module Output validation plan's NCCL reference row; run NCCL locally only when a CUDA machine is available. An HCCL result is never an NCCL reference.
- Layer 4 (real HCCL; 2-rank minimum, more ranks when topology matters) runs only when Layers 1-3 are consistent. Layer 4 failures classify per Section 3 (NPU keyword → env discriminator).
- A test skipped at the layer its class targets ("requires gloo backend", etc.) is a layer-gating signal, not a failure: record the gap in notes.

## 8. State Write-back

After every work unit and every classification decision, update the task record in `state.json` (same `id`): `status` (in_progress at start; done/deferred per Section 5), `attempts`, `branch` (cleared to `""` when the triage lands on verify — Section 2 step 2), `result` (the result.json object, with the rerun `tests` replacing the original when a flaky rerun passed), `notes` (including the handling and any deviation from the plan). Author `notes` in the canonical 《PR 测试移植与验证小结》 format (four sections: 【处理结论】【用例移植与结果】【关键适配与踩坑排查】【产物路径与补充说明】) for execution tasks — the full template and rules live in `output-and-report.md` Section 2.2; non-execution tasks keep the one-line Chinese 备注. Record per-issue causality in 【关键适配与踩坑排查】 as it is root-caused (symptom → 根因 → 处理), while the evidence is still fresh. Never modify the plan file; never push. The report stage (S5-S6) reads state.json plus the workdir result files.

## 9. Dry-run / Self-check

The dry-run of S4 IS the classification drill: take a sample failure message (e.g. the tool fixture `tools/tests/fixtures/junit_sample.xml`) and trace it through Section 3.2's table and Section 3.3's discriminator; the verdict must be reproducible from the rule text alone. Self-check checklist — every item must hold before S4 hands control to S5:

1. Every execution row (ADAPT/TEST_ENABLE/BACKPORT) was processed in plan order; each task record in state.json carries fresh status/attempts/branch/result/notes.
2. Every execution row's handling was triaged at execution time (Section 2 step 2): the record's `branch` matches the handling (verify → `""`, adapt → the branch name), and every deviation from the plan's provisional handling is recorded in `notes`.
3. The `cd` into `$PTA_TORCH_FORK_DIR` happened for every adapt_pr.sh run; every adapt-path invocation was followed by the branch verification in the fork clone (Section 2 steps 4/6.4); verify-path invocations created no branch and no commit (Section 2 step 5).
4. Every invocation consumed exactly one attempt; script errors and environment/resource-class failures consumed none (Section 5); `attempts >= max_attempts` without done → deferred with reason + remaining work.
5. failure_memory was consulted before each task, and every root-caused failure appended a deduped entry (Section 6).
6. No Layer 4 run followed a Layer 1 failure verdict; layer order per the module Output validation plan (Section 7).
7. `--patch`/`--commits` chosen by task_type; `--verify` used for verify handling; no task skipped via `--skip-test` (Section 2).
8. No pushes, no plan modifications, no non-execution rows touched.

If any check fails, fix the state (or escalate per the referenced section). Only a passing S4 hands control to S5.
