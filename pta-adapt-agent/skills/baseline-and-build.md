---
name: baseline-and-build
description: PTA adapt agent stage S3 — baseline upgrade decision (BASELINE_READY / BASELINE_FAILED), environment preflight (env_check.py), machine build recipes (build.sh + $PTA_AGENT_ROOT/build_cmd.sh), dependency alignment (DEP_CHECK tasks), and spec-7 failure gating; the S3 verdict gates the S4 execution queue
---

# Baseline and Build (S3)

S3 makes the week's baseline decision, aligns the machine environment, and — only when the baseline changed — rebuilds the pytorch fork and torch_npu. It is the FIRST stage that runs scripts: S1-S2 were planning only; every script in this skill runs from the `tools/` directory of the pta-adapt-agent repo on the NPU machine. S3 outputs the `BASELINE_READY` / `BASELINE_FAILED` verdict that gates the S4 execution queue, plus the `$PTA_AGENT_ROOT/build_cmd.sh` recipe file that later stages rely on. All runtime paths use the absolute `$PTA_AGENT_ROOT` (SKILL.md §1) — never a relative `.pta_adapt_agent`, because S3's build sequence runs inside the fork clone (`cd "$PTA_TORCH_FORK_DIR"`). If any rule below is ambiguous, stop and ask the orchestrator — never invent an action or a build command.

## 1. Input

Resolve all inputs before acting. Missing input = stop, do not build.

1. **Task plan**: `$PTA_AGENT_ROOT/plan_<week>.md` — produced by S1-S2 (`skills/task-planning.md`). S3 consumes exactly two things from it: the 3-line header (baseline line + baseline-upgrade task line) and the rows with `task_type == DEP_CHECK` (they execute in S3, per `../reference/action-task-mapping.md`: "S3 + report"). All other rows are S4's input, not S3's.
2. **Weekly report Baseline Status section**: `.pta_upstream_watch/report_<date>.md` — the `torch baseline tag` row is the authoritative baseline tag of the week. Extract it with the same regex `tools/env_check.py` uses (Section 3): `^\|\s*torch baseline tag\s*\|\s*([^|(]+)` — capture group 1, stripped. The capture stops at the first `|` or `(`, so parenthetical annotations appended to the tag in the real report (e.g. a requirements-file note) are ignored by construction. If the row is missing or unparseable, stop and ask the orchestrator — never guess a tag.
3. **Adapt-agent state**: `$PTA_AGENT_ROOT/state.json` — the `baseline` object (`tag`, `commit`, `last_built_at`), `known_issues`, `failure_memory`, and the `weeks[<week>].tasks` records (schema sample: `tools/tests/fixtures/state_sample.json`).
4. **Tools**: `tools/env_check.py`, `tools/build.sh`, and — after the first pilot — the committed `$PTA_AGENT_ROOT/build_cmd.sh` (Section 4.2).

## 2. Baseline Upgrade Decision

The gate for the whole week. The decision key is TAG equality, derived from the two authoritative sources only:

```text
report_tag  = extract from report section 3 row "torch baseline tag"   (Section 1 input 2)
state_tag   = state.json baseline.tag
```

- `state_tag == report_tag` → **`BASELINE_READY`**: skip the build, reuse the last build artifact (the previous week's installed fork/torch_npu remain valid). Write `state.json.baseline.status = "BASELINE_READY"`. The S4 execution queue may proceed.
- `state_tag != report_tag` → **baseline change**: run the upgrade flow of Section 4 in full, on the dedicated branch `adapt/<week>/baseline_upgrade` (branch naming convention `adapt/<week>/<pr>_<priority>`; the baseline row is `adapt/<week>/baseline_upgrade`, e.g. `adapt/2026-W34/baseline_upgrade`). Task branches are cut ONLY after the upgrade build passes (spec section 6.2) — never before.
- Cross-check the plan header line (`> baseline: <tag> @ <commit> — <CHANGED|UNCHANGED> vs previous week`): S1-S2 produced it from the same two sources, so it must agree with the tag-based verdict. If it disagrees (e.g. header says CHANGED but the tags are equal), the plan is stale — stop and ask the orchestrator.

`baseline.commit` is recorded, not compared: it is written to state when an upgrade build passes and carried forward on `BASELINE_READY` weeks. It never independently triggers the upgrade.

## 3. Environment Preflight (env_check.py)

Run before any build, every week, regardless of the verdict:

```bash
python tools/env_check.py --report .pta_upstream_watch/report_<date>.md
```

Stdout JSON keys: `torch_version`, `torch_npu_version`, `cann_version`, `hccl_version`, `npu_cards`, `report_baseline_tag`, `baseline_matches`, `errors`.

Decision rules, in order:

1. `npu_cards == 0` → no NPU visible to the machine. STOP: environment problem, not a PR-adaptation problem — escalate to a human before any build or any S4 work.
2. `baseline_matches == false` → the installed `torch` does not equal the report's baseline tag. STOP: machine environment out of sync with the report — escalate to a human; do not attempt to fix it inside this skill, do not reclassify any task.
3. `errors` non-empty (torch import failure) → same STOP-and-escalate.
4. `--dry-run` is tool self-testing only (fake provider: every field `UNKNOWN`/`0`/`false`). Its `baseline_matches=false` and `npu_cards=0` outputs never trigger the escalation rules above. Production runs never pass `--dry-run`.
5. `torch_npu_version` / `cann_version` / `hccl_version` equal to `UNKNOWN` → not a blocker here; feed to the DEP_CHECK comparison of Section 5.

Passing preflight does not make the baseline decision; it only proves the machine can host the work. The verdict comes from Section 2.

## 4. Build Recipes (build.sh)

`tools/build.sh` is the only build entry point. It takes `--branch` (required), `--incremental`, `--workdir` (tool default `.pta_adapt_agent`; S3 always passes the absolute `$PTA_AGENT_ROOT`), `--dry-run`, `--cmd`; the build command comes from the `PTA_BUILD_CMD` env var (`ERROR: PTA_BUILD_CMD not set`, exit 1 when unset; exit 1 on build failure; exit 2 on usage errors). It checks out the requested branch, runs the command, appends everything to `$PTA_AGENT_ROOT/logs/build_<branch>.log`, and on failure prints an error summary of the first ~50 error lines.

### 4.1 Command templates (per-machine reality)

Two repos are built, fork first, then torch_npu:

| Repo | Template (pick ONE per machine) |
|------|---------------------------------|
| pytorch fork | **Option A**: `python setup.py develop` — **Option B**: cmake recipe (exact flags are machine-specific; the first pilot fills them in, shape: configure + build + install, e.g. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j<cores> && python setup.py develop`) |
| torch_npu | `python setup.py develop` |

### 4.2 First pilot — persist the recipe

The FIRST time S3 runs on a machine, the per-machine reality is unknown. Only in that pilot run:

1. Probe the pytorch fork: try Option A. If it fails for a machine-toolchain reason (not a code reason — a code failure would fail both options), try Option B. Verify what actually works on THIS machine; do not guess.
2. Write the working commands to `$PTA_AGENT_ROOT/build_cmd.sh`:

```bash
#!/usr/bin/env bash
# Machine-specific baseline build recipes, written during the first S3 pilot.
export PTA_TORCH_FORK_DIR="<abs path to pytorch fork checkout>"
export PTA_TORCH_NPU_DIR="<abs path to torch_npu checkout>"
export PTA_BUILD_CMD_TORCH_FORK="python setup.py develop"   # or the working cmake recipe
export PTA_BUILD_CMD_TORCH_NPU="python setup.py develop"
```

3. Commit `$PTA_AGENT_ROOT/build_cmd.sh` (local commit; agents never push).

Routine weeks MUST NOT re-probe: `source $PTA_AGENT_ROOT/build_cmd.sh` and use the committed commands. If the file is missing on a routine week, stop and ask the orchestrator (the pilot's persistence step was skipped).

### 4.3 Upgrade build sequence (only when Section 2 says changed)

```bash
source $PTA_AGENT_ROOT/build_cmd.sh
# 1. fork (full build, no --incremental)
( cd "$PTA_TORCH_FORK_DIR" && PTA_BUILD_CMD="$PTA_BUILD_CMD_TORCH_FORK" \
    <pta-adapt-agent>/tools/build.sh --branch "adapt/<week>/baseline_upgrade" --workdir "$PTA_AGENT_ROOT" )
# 2. torch_npu (only after the fork exits 0)
( cd "$PTA_TORCH_NPU_DIR" && PTA_BUILD_CMD="$PTA_BUILD_CMD_TORCH_NPU" \
    <pta-adapt-agent>/tools/build.sh --branch "adapt/<week>/baseline_upgrade" --workdir "$PTA_AGENT_ROOT" )
```

Both must exit 0. On success, write to state.json: `baseline.status = "BASELINE_READY"`, `baseline.tag = report_tag`, `baseline.commit = <report section 3 commit>`, `baseline.last_built_at = <timestamp>`. Only now may task branches be cut (S4 uses the branch names from the plan). Any non-zero exit → Section 6.

## 5. Dependency Alignment (DEP_CHECK)

DEP_CHECK rows are the only plan rows S3 executes (mapping: `CANN_HCCL_DEPENDENCY_CHECK` → DEP_CHECK, "S3 + report", per `../reference/action-task-mapping.md`).

For each `task_type == DEP_CHECK` row in `plan_<week>.md`, in plan order:

1. Take the preflight versions (Section 3): `cann_version`, `hccl_version`, `torch_npu_version`.
2. Compare against the versions the baseline was built with: the pins in the pytorch fork's `requirements.txt` and, when available, versions recorded in the previous week's state (`known_issues`, build log). An unpinned component cannot fail this check.
3. Match → task record `result = {"status": "done", "check": "CANN_HCCL_DEPENDENCY_CHECK", "match": true}`.
4. Mismatch → write a `state.json.known_issues` entry with EXACTLY this shape:

```json
"<CANN|HCCL|torch_npu> <component> <week>": {
  "pr": "<PR or 'baseline'>",
  "component": "CANN" | "HCCL" | "torch_npu",
  "expected": "<version from requirements.txt>",
  "actual": "<version from env_check>",
  "status": "CANN_HCCL_DEPENDENCY_CHECK",
  "week": "<week>"
}
```

and the task record `result = {"status": "done", "check": "CANN_HCCL_DEPENDENCY_CHECK", "match": false, "issue_key": "<the key above>"}`.

The `status: "CANN_HCCL_DEPENDENCY_CHECK"` marker means: dependency-level issue (environment alignment), not an adaptation issue — the report stages (S5-S6) consume these entries separately from task failures.

DEP_CHECK tasks never build and never run tests; a record written is a task executed.

## 6. Failure Handling (spec section 7)

Baseline build failure (either repo's `build.sh` exits non-zero, or the upgrade flow fails before completing):

1. **Pause ALL of this week's tasks** — adaptation depends on the new baseline; nothing in the execution queue may start, no task branch may be cut.
2. Write to state.json:
   - `baseline.status = "BASELINE_FAILED"`;
   - append to `failure_memory`: `{"week": "<week>", "component": "baseline", "status": "BASELINE_FAILED", "root_cause": "<from the build.sh error summary, first ~50 error lines>", "log": "$PTA_AGENT_ROOT/logs/build_<branch>.log"}`.
3. Report to a human: the report stage marks the week `BASELINE_FAILED` with the ROOT_CAUSE analysis; S4 does not start.
4. No automatic retry — spec section 7 requires human intervention for baseline failures. After the human resolves the cause, S3 re-runs from Section 4 (no re-probe; the recipe file is reused).

Single-task failures are NOT S3's concern: they are handled in S4 and must not pause the baseline or other tasks.

## 7. Outputs

What S3 produces each week:

- **Verdict**: `state.json.baseline.status` = `BASELINE_READY` or `BASELINE_FAILED` — the S4 gate. `BASELINE_READY` → S4 proceeds with the execution queue; `BASELINE_FAILED` → S4 not started, human reported (Section 6).
- **State updates**: `baseline.tag` / `baseline.commit` / `baseline.last_built_at` (on upgrade success), `known_issues` (DEP_CHECK mismatches, Section 5), `failure_memory` (baseline failure, Section 6), DEP_CHECK task records (Section 5).
- **Recipe file**: `$PTA_AGENT_ROOT/build_cmd.sh` — committed during the first pilot, sourced every week (Section 4.2).
- The plan file is not modified by S3; S4 consumes the same plan unchanged.

## 8. Dry-run / Self-check

The dry-run of this stage IS the decision trace: use the tools' own `--dry-run` flags where provided and run the sequence without mutating state; the verdict must be reproducible from the inputs. Self-check checklist — every item must hold before S3 hands control to S4:

1. Verdict derived from the two authoritative sources only (report section 3 tag vs `state.json.baseline.tag`); the plan header agrees (Section 2).
2. Preflight ran without `--dry-run`; `npu_cards > 0` and `baseline_matches == true`, or a human escalation is in progress (Section 3).
3. Upgrade ran (tags differed) with both repos exiting 0 and `last_built_at` written; or tags matched and no build was attempted (Sections 2/4).
4. `build_cmd.sh` exists and comes from commit; only the first pilot probes (Section 4.2).
5. Every DEP_CHECK row in the plan has a task record written; every mismatch has a `known_issues` entry with `status: "CANN_HCCL_DEPENDENCY_CHECK"` (Section 5).
6. No task branch was cut before a passing baseline build; on `BASELINE_FAILED` no S4 work started and a human was notified (Section 6).

If any check fails, fix the state (or escalate per the referenced section). Only a passing S3 hands control to S4.
