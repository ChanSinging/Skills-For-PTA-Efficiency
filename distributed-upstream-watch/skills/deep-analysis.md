---
name: deep-analysis
description: Weekly scan stage 6.5 — P0/P1 deep analysis; upstream implementation reading, torch_npu adaptation plan grounded in source, PTA source-modification verdict, new test-function list
---

# Deep Analysis (P0/P1)

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §35 Deep Analysis Scope and Trigger
- §36 Required Inputs and Source Grounding
- §37 Analysis Procedure
- §38 Deep Analysis Output Template
- §39 Deep Analysis Failure Handling and Quality Bar

## Cross-reference

- Runs after [priority-and-action.md](priority-and-action.md) (stage 6) and before [validation-output-state.md](validation-output-state.md) (stage 7); consumes their P0/P1 verdicts and enrichment artifacts; never re-derives them.
- The Validation line reuses the §23 layer model; the PTA_MASTER_TEST_GAP status reuses the Stage 2.5 gap result; the re-analysis material-change list reuses §25; compatibility checks reuse §10.4.
- Reuse: analyze-distributed-api (torch.distributed API decomposition into communication primitives) when the PR touches distributed APIs.

---

# 35. Deep Analysis Scope and Trigger

Stage 6.5 applies ONLY to PRs classified P0 or P1 by stage 6. Never P2/P3, never open PRs, never unmerged PRs.

## Automatic trigger (weekly scan)

Analyze every P0/P1 PR that first enters `seen_prs` in the current scan window. Do NOT re-analyze a P0/P1 PR that already has a deep-analysis file (including a SOURCE_ACCESS_BLOCKED stub) unless a §25 material-change condition holds:

```text
its code changed materially
its tests changed materially
its priority changed
a dependency merged
release target changed
PTA action changed
main semantic evolved
```

A re-analysis overwrites the old file and records a `supersedes:` header line (§38).

## On-demand trigger

```text
/distributed-upstream-watch deep-analyze <PR-number>
```

Valid targets: a watchlist P0/P1 whose trigger event fired (baseline upgrade, dependency merged, test enabled for PrivateUse1, API stabilized, torch_npu checkout available), a PR whose previous analysis ended PARTIAL, or any historical merged P0/P1 named by a human. An on-demand run loads only this sub-skill plus the target PR's stored artifacts (`pr_notes/<PR>.md`, `state.json` entry, prior deep-analysis file); it does not re-run stages 1-6 — it reuses their stored verdicts.

---

# 36. Required Inputs and Source Grounding

Resolve ALL of the following before analyzing. A missing item is handled per §39 — never by guessing.

## torch_npu source checkout (mandatory for file-level claims)

Resolution order:

```text
1. PTA_TORCH_NPU_DIR environment variable (same variable as pta-adapt-agent)
2. state.json torch_npu_checkout (path persisted by a previous run)
3. one-time shallow clone (see below)
```

Shallow clone command:

```bash
git clone --depth 1 https://gitee.com/ascend/torch_npu.git .pta_upstream_watch/checkouts/torch_npu
# mirror alternative: https://github.com/Ascend/torch_npu.git
```

Persist the resolved path to `state.json` as `torch_npu_checkout`.

If no source is readable: `DEEP_ANALYSIS_STATUS=SOURCE_ACCESS_BLOCKED` (§39). File-level torch_npu claims are FORBIDDEN without source actually read — model memory of torch_npu internals is never evidence.

## PR diff and baseline comparison

```text
full PR diff     — GitHub patch channel (§31)
old behavior     — git show <torch_baseline_commit>:<file> on the baseline tree (§31)
new behavior     — the diff itself
torch_npu side   — grep/read the checkout (csrc/distributed, ProcessGroupHCCL, op-plugin territory)
```

Do not rely on the PR description for mechanics; use it for motivation only.

## Existing artifacts

```text
pr_notes/<PR>.md                 (stage 2 enrichment)
stage 4-6 verdicts               (PTA impact, priority, action)
Stage 2.5 test_file_gap status   (PTA_MASTER_TEST_GAP)
```

Deep analysis builds on these. If an analysis must contradict a stored verdict, state the contradiction and its reason explicitly in the file's Open questions.

---

# 37. Analysis Procedure

Three passes, in order. Every claim in the output must be traceable to one of: the PR diff, upstream/baseline source read, torch_npu source read, or an existing stage 2-6 artifact.

## Pass 1 — Implementation analysis

Answers: what does this PR do and how does it work.

```text
1. Motivation from the PR body (motivation only, never mechanics).
2. Read the FULL diff; extract every changed implementation file and key
   function/class into the key-files table.
3. Old behavior (baseline tree) -> new behavior (diff), semantic level.
4. Mechanism: dispatch path / contract change / call chain. If the PR touches
   a torch.distributed API, decompose it into communication primitives
   (analyze-distributed-api) and name the leaf HCCL-relevant operators.
5. Stack relationships and dependency PRs.
```

## Pass 2 — Adaptation analysis

Answers: how to adapt on torch_npu; does PTA source need modification.

```text
1. For each changed contract (virtual method, option, collective, dispatch,
   capability declaration), locate the torch_npu counterpart in the checkout
   (grep the base-class method, the API name, the registration table) and
   read it.
2. Verdict: PTA source modification required: YES / NO / PARTIAL
   YES     — a torch_npu file must change for the semantics to hold on NPU
   NO      — semantics reach NPU unchanged, or the PR is test-only for PTA
   PARTIAL — part arrives free, part needs torch_npu work
3. YES/PARTIAL -> modification checklist, one row per torch_npu file/function:
   change description + reason + source-evidence citation
   (path + symbol + one-line current state).
4. HCCL/CANN capability dependence (Hccl* operator, CANN version); check the
   current environment; unknown stays UNKNOWN.
5. Prerequisites (baseline upgrade, dependency PRs, backend registration) and
   the cost of NOT adapting (what breaks, what silently skips).
6. Compatibility risks (reuse §10.4).
```

## Pass 3 — Test analysis

Answers: are new test functions needed, and which.

```text
1. Read EVERY new/changed test function in the diff
   (table: test file | function | what it validates).
2. Reuse the Stage 2.5 test_file_gap result for PTA-master file presence.
3. Verdict: New test functions required: YES / NO
   YES — upstream tests cannot run on NPU as-is (device gating, missing
         files), OR the Pass-2 adaptation introduces PTA-specific behavior
         with no upstream coverage, OR an existing PTA test would silently
         pass without the adapted semantic.
   NO  — upstream tests sync and run as-is once the implementation lands.
4. YES -> test-function checklist: function name | upstream semantic it
   validates | target file | world_size | validation layer (§23).
5. Impl<->test ordering: which implementation must land before which test
   can run.
```

---

# 38. Deep Analysis Output Template

Output path:

```text
.pta_upstream_watch/deep_analysis/<PR>.md
```

Chinese body, bilingual anchored headings — the same convention as the §27 report: `<Chinese title> (<English anchor>)`; the parenthesized English token is the parsing anchor and MUST stay exact and stable file over file, week over week. Label lines are English literals (same as the report's `Deep dive:` / `Validation:` labels). The first realized file becomes the canonical instance for the Chinese renderings.

Skeleton (Chinese titles shown as placeholders; anchors and labels are literal):

```markdown
# <Chinese: Deep Analysis #<PR>: <PR title>> (Deep Analysis)

> DEEP_ANALYSIS_STATUS: SUCCESS | PARTIAL(<missing items>) | SOURCE_ACCESS_BLOCKED
> ANALYSIS_DEPTH: FULL | LIMITED
> analyzed_at: YYYY-MM-DD
> supersedes: <one-line previous verdict + what changed>    (re-analysis only)

## <Chinese> (Meta)
- priority: / pta_action: (carried from stage 6, never re-derived)
- first_seen: / torch_baseline_tag: / introduced: (upstream version)

## <Chinese> (Implementation Analysis)
- Motivation: ...
- Old -> new behavior: ...
- Mechanism: ... (communication-primitive decomposition when the PR touches torch.distributed APIs)
- Key files:
  | file | function/class | role of the change |
- Introduced & dependencies: ...

## <Chinese> (Adaptation Plan)
- PTA source modification required: YES | NO | PARTIAL
- Evidence: torch_npu current state (cite path + symbol + current state actually read)
- Modification checklist (YES/PARTIAL only):
  | torch_npu file | function/class | change | reason | source evidence |
- HCCL/CANN capability: ...
- Prerequisites: ...
- Cost of not adapting: ...
- Compatibility risk: ...

## <Chinese> (Test Analysis)
- New test functions required: YES | NO
- Upstream test changes:
  | test file | new/changed function | what it validates |
- PTA master test-file gap: (carried from Stage 2.5; PTA_MASTER_TEST_GAP status)
- New test functions (YES only):
  | test function name | validates | target file | world_size | layer |
- Impl<->test dependency: ...

## <Chinese> (Conclusion and Validation)
- recommended action: (enum value from reference/pta-action-enum.md; normally the stage-6 pta_action — a divergent recommendation must also be stated under Open questions (§36))
- Validation: Layer 1-4 list (report format; pta-adapt-agent consumes this line)
- Open questions: ...
```

## Status and depth pairing

```text
SUCCESS                <-> ANALYSIS_DEPTH: FULL
PARTIAL(<missing>)     <-> ANALYSIS_DEPTH: LIMITED
SOURCE_ACCESS_BLOCKED  ->  stub file only: Meta + block reason + Watch-next
                           deferral note. The stub omits the ANALYSIS_DEPTH
                           header line and carries NEITHER verdict line; its
                           state depth is NONE. NO Adaptation Plan section,
                           NO file-level claims anywhere in the file.
```

State field depth values: `FULL` / `LIMITED` / `NONE` (blocked).

## Machine-parseable verdict lines

The two verdict lines keep their label text exact and stable. A SOURCE_ACCESS_BLOCKED stub carries neither verdict line:

```text
PTA source modification required: YES | NO | PARTIAL
New test functions required: YES | NO
```

## Report integration (rendered by stage 7)

The module Output H4's P0/P1 conclusion keeps its compact Deep dive label lines and adds exactly one sibling line:

```text
Deep analysis: deep_analysis/<PR>.md
```

(path relative to `.pta_upstream_watch/`; required whenever the file exists; append the non-SUCCESS status token when applicable, e.g. `deep_analysis/<PR>.md (SOURCE_ACCESS_BLOCKED)`). The full argumentation lives ONLY in the deep-analysis file — the report never duplicates it.

## State update

For every analyzed PR (including stubs), write to `state.json` under the PR's `seen_prs` entry:

```json
"deep_analysis": { "status": "...", "analyzed_at": "...", "depth": "..." }
```

---

# 39. Deep Analysis Failure Handling and Quality Bar

## Failure handling — none of these blocks the weekly scan

```text
torch_npu source unavailable
  (no env var, no stored path, clone failed)
  -> DEEP_ANALYSIS_STATUS=SOURCE_ACCESS_BLOCKED; write the stub file; add
     the PR to the report's Watch next block with trigger
     "torch_npu checkout available"; file-level claims forbidden.

partial evidence
  (HCCL version unknown, part of torch_npu unreadable)
  -> DEEP_ANALYSIS_STATUS=PARTIAL(<missing item>); affected conclusions
     carry UNKNOWN; never present a partial analysis as complete.

baseline unknown
  -> reuse the BASELINE_UNKNOWN rule (§1): omit the baseline comparison,
     record the omission under Open questions.

re-analysis
  -> diff the previous verdict before overwriting; keep the previous
     conclusion in the supersedes: header line.
```

## Quality bar

A deep-analysis file is complete only when a PTA developer can answer, without reopening the upstream PR:

```text
What does the PR do and how does it work?
Which torch_npu file and function must change, and how?
Is every torch_npu claim backed by source actually read?
Which test functions must be added; what does each validate;
  why do existing tests not cover it?
What breaks if PTA does not adapt?
```

If answering any of these requires re-reading upstream or torch_npu sources, the analysis is incomplete — fix it before stage 7.
