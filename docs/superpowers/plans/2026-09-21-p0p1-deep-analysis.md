# P0/P1 Deep Analysis (Stage 6.5) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add stage 6.5 deep analysis to distributed-upstream-watch: per-P0/P1-PR files under `.pta_upstream_watch/deep_analysis/` answering four questions (PR implementation, torch_npu adaptation, PTA source-change verdict, new test-function verdict), grounded in actually-read torch_npu source.

**Architecture:** New rulebook sub-skill `skills/deep-analysis.md` (§35-§39, English, §27-style `<Chinese>` placeholder convention) runs between stage 6 (priority) and stage 7 (report). Six wiring edits: SKILL.md flow, validation-output-state.md state/report contracts (§25/§27/§32/§34), priority-and-action.md cross-ref, README.md (Chinese), SECTION_INVENTORY.md. No scripts — the skill stays a rulebook; AI is the analyst.

**Tech Stack:** Markdown rule files; verification via bash + python one-liners (CJK check, line count, grep anchors).

**Spec:** `docs/superpowers/specs/2026-09-21-p0p1-deep-analysis-design.md` (approved 2026-09-21).

**Conventions binding every task:**

- Skill rule files (`SKILL.md`, `skills/`, `reference/`) are English — ZERO CJK characters. Chinese appears only as `<Chinese>` placeholders (§27 convention: "Chinese titles shown as placeholders; anchors are literal"). `README.md` and runtime data are Chinese.
- Label lines inside Chinese output files are English literals (same as the report's `Deep dive:` / `Validation:` labels).
- `state.json` and `.pta_upstream_watch/` runtime data are NOT edited at implementation time — the new schema fields are *documented* in §25 so the first stage-6.5 runtime run writes them.
- The canonical report `.pta_upstream_watch/report_2026-08-16.md` is a historical instance and is NOT retro-edited; the `Deep analysis:` report line is required only "whenever the file exists", so old reports stay valid.

**Reusable CJK check command** (used in Tasks 1-4; run from repo root):

```bash
python - <<'EOF'
import glob
bad = []
paths = ['distributed-upstream-watch/SKILL.md'] + \
        glob.glob('distributed-upstream-watch/skills/*.md') + \
        glob.glob('distributed-upstream-watch/reference/*.md')
for p in paths:
    for i, line in enumerate(open(p, encoding='utf-8').read().splitlines(), 1):
        if any('一' <= c <= '鿿' for c in line):
            bad.append(f'{p}:{i}')
print('CJK FOUND: ' + ', '.join(bad) if bad else 'CJK: NONE in all rule files')
EOF
```

Expected output after every task: `CJK: NONE in all rule files`

---

### Task 1: Create `skills/deep-analysis.md` (§35-§39)

**Files:**
- Create: `distributed-upstream-watch/skills/deep-analysis.md`

- [ ] **Step 1: Write the complete file**

Create `distributed-upstream-watch/skills/deep-analysis.md` with EXACTLY this content:

````markdown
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

Analyze every P0/P1 PR that first enters `seen_prs` in the current scan window. Do NOT re-analyze a P0/P1 PR that already has a deep-analysis file unless a §25 material-change condition holds:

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

Valid targets: a watchlist P0/P1 whose trigger event fired (baseline upgrade, dependency merged, test enabled for PrivateUse1, API stabilized), a PR whose previous analysis ended PARTIAL, or any historical merged P0/P1 named by a human. An on-demand run loads only this sub-skill plus the target PR's stored artifacts (`pr_notes/<PR>.md`, `state.json` entry, prior deep-analysis file); it does not re-run stages 1-6 — it reuses their stored verdicts.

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
- recommended action: (enum value from reference/pta-action-enum.md)
- Validation: Layer 1-4 list (report format; pta-adapt-agent consumes this line)
- Open questions: ...
```

## Status and depth pairing

```text
SUCCESS                <-> ANALYSIS_DEPTH: FULL
PARTIAL(<missing>)     <-> ANALYSIS_DEPTH: LIMITED
SOURCE_ACCESS_BLOCKED  ->  stub file only: Meta + block reason + Watch-next
                           deferral note. NO Adaptation Plan section, NO
                           file-level claims anywhere in the file.
```

State field depth values: `FULL` / `LIMITED` / `NONE` (blocked).

## Machine-parseable verdict lines

The two verdict lines keep their label text exact and stable:

```text
PTA source modification required: YES | NO | PARTIAL
New test functions required: YES | NO
```

## Report integration (rendered by stage 7)

The module Output H4's P0/P1 conclusion keeps its compact Deep dive label lines and adds exactly one sibling line:

```text
Deep analysis: deep_analysis/<PR>.md
```

(relative path from the report file; required whenever the file exists; append the non-SUCCESS status token when applicable, e.g. `deep_analysis/<PR>.md (SOURCE_ACCESS_BLOCKED)`). The full argumentation lives ONLY in the deep-analysis file — the report never duplicates it.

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
````

- [ ] **Step 2: Verify no CJK in the new file**

Run the reusable CJK check (see header).
Expected: `CJK: NONE in all rule files`

- [ ] **Step 3: Verify anchors and structure**

```bash
grep -c '^# 3[5-9]\.' distributed-upstream-watch/skills/deep-analysis.md && grep -n '(Adaptation Plan)\|(Test Analysis)\|(Implementation Analysis)\|(Conclusion and Validation)' distributed-upstream-watch/skills/deep-analysis.md | head -8
```

Expected: `5` (sections 35-39 present) + anchor matches in the skeleton.

- [ ] **Step 4: Commit**

```bash
git add distributed-upstream-watch/skills/deep-analysis.md
git commit -m "feat(watch): add stage 6.5 deep-analysis sub-skill (§35-39)"
```

---

### Task 2: Wire stage 6.5 into `SKILL.md`

**Files:**
- Modify: `distributed-upstream-watch/SKILL.md` (frontmatter, §3 table, §4 bullet, §6 order)

- [ ] **Step 1: Update frontmatter description**

Replace:

```yaml
description: Weekly scan of PyTorch distributed PRs merged into main; classify P0-P3, decide PTA action, output weekly report
```

with:

```yaml
description: Weekly scan of PyTorch distributed PRs merged into main; classify P0-P3, decide PTA action, deep-analyze P0/P1 PRs (implementation reading, torch_npu adaptation plan, PTA source-change verdict, new test functions), output weekly report; on-demand "deep-analyze <PR>" re-analysis
```

- [ ] **Step 2: Update §3 execution flow**

Replace:

```markdown
The weekly scan runs these 7 stages in order. Each stage loads one sub-skill.
```

with:

```markdown
The weekly scan runs these 8 stages in order. Each stage loads one sub-skill.
```

And insert a row between the step-6 and step-7 rows of the table:

```markdown
| 6.5 | [skills/deep-analysis.md](skills/deep-analysis.md) | P0/P1 deep-analysis files |
```

(The table then reads: `| 6 | priority-and-action.md | P0-P3 + action + backport |` / `| 6.5 | deep-analysis.md | P0/P1 deep-analysis files |` / `| 7 | validation-output-state.md | weekly report + persistent state |`.)

- [ ] **Step 3: Update §4 Output files bullet**

Replace:

```markdown
- **Output files**: `.pta_upstream_watch/` directory holds `state.json`, `pr_notes/`, and `report_*.md`. These are runtime data, not skill content.
```

with:

```markdown
- **Output files**: `.pta_upstream_watch/` directory holds `state.json`, `pr_notes/`, `deep_analysis/`, `checkouts/`, and `report_*.md`. These are runtime data, not skill content.
```

- [ ] **Step 4: Update §6 loading order**

Replace:

```markdown
Sequential: steps 1 → 2 → 3 → 4 → 6 → 7. Step 5 (topic-special-rules) loads on demand — only when a PR touches PP / DTensor / FSDP / c10d / stacked-PR territory, and only the relevant section of that file.
```

with:

```markdown
Sequential: steps 1 → 2 → 3 → 4 → 6 → 6.5 → 7. Step 5 (topic-special-rules) loads on demand — only when a PR touches PP / DTensor / FSDP / c10d / stacked-PR territory, and only the relevant section of that file. Step 6.5 (deep-analysis) loads for the week's P0/P1 set after stage 6; a `deep-analyze <PR>` invocation loads it alone, with the target PR's stored stage 2-6 artifacts.
```

- [ ] **Step 5: Verify**

```bash
wc -l distributed-upstream-watch/SKILL.md && grep -n 'deep-analysis' distributed-upstream-watch/SKILL.md
```

Expected: line count < 200; four matches (description, table row, §6 mention; §4 mentions `deep_analysis/` not `deep-analysis` — grep it separately if needed).

Run the reusable CJK check. Expected: `CJK: NONE in all rule files`

- [ ] **Step 6: Commit**

```bash
git add distributed-upstream-watch/SKILL.md
git commit -m "feat(watch): wire deep analysis into SKILL.md execution flow"
```

---

### Task 3: Update state/report contracts in `validation-output-state.md` (§25/§27/§32/§34)

**Files:**
- Modify: `distributed-upstream-watch/skills/validation-output-state.md`

- [ ] **Step 1: §25 — extend the persistent-state tree**

Replace:

```text
.pta_upstream_watch/
├── state.json
├── capability_matrix.yaml
├── pr_notes/
│   ├── 123456.md
│   └── 123457.md
└── reports/
    └── YYYY-MM-DD.md
```

with:

```text
.pta_upstream_watch/
├── state.json
├── capability_matrix.yaml
├── pr_notes/
│   ├── 123456.md
│   └── 123457.md
├── deep_analysis/
│   ├── 123456.md
│   └── 123457.md
├── checkouts/
│   └── torch_npu/
└── reports/
    └── YYYY-MM-DD.md
```

- [ ] **Step 2: §25 — extend the example state.json**

Replace:

```json
{
  "last_scan_end": "",
  "pta_branch": "",
  "torch_baseline_tag": "",
  "torch_baseline_commit": "",
  "seen_prs": {},
  "watchlist": []
}
```

with:

```json
{
  "last_scan_end": "",
  "pta_branch": "",
  "torch_baseline_tag": "",
  "torch_baseline_commit": "",
  "torch_npu_checkout": "",
  "seen_prs": {},
  "watchlist": []
}
```

- [ ] **Step 3: §25 — extend the retained-fields list**

Replace:

```text
test_file_gap          (list of test-scope files missing from PTA master; Stage 2.5)
test_file_gap_unknown  (true when an existence check failed - fail-safe: treated as a gap)
```

with:

```text
test_file_gap          (list of test-scope files missing from PTA master; Stage 2.5)
test_file_gap_unknown  (true when an existence check failed - fail-safe: treated as a gap)
deep_analysis          (object: status / analyzed_at / depth; Stage 6.5 — present once analyzed)
```

- [ ] **Step 4: §27 — rework the Deep dive label and add the Deep analysis label**

In the Output-H4 label-lines block, replace:

```text
Deep dive:                     (P0/P1 PRs — the full deep-dive template: motivation, old/new behavior,
                                 implementation files, test files, new/changed testcases, impl↔test
                                 dependency, exists in baseline, affected PTA component, torch_npu/HCCL
                                 code, PU1 impact, CANN/HCCL dependency, compatibility risk, backport
                                 dependency, recommended action, validation plan; rendered as nested
                                 lines, each with its own label — the change, exists-in-baseline,
                                 affected-module and pre-check lines)
```

with:

```text
Deep dive:                     (P0/P1 PRs — compact summary: motivation, old/new behavior, the change,
                                 exists-in-baseline, affected-module and pre-check lines, rendered as
                                 nested lines, each with its own label; the full deep-dive
                                 argumentation lives in the stage 6.5 deep-analysis file and is never
                                 duplicated here)
Deep analysis:                 (P0/P1 PRs — relative link `deep_analysis/<PR>.md` to the stage 6.5
                                 deep-analysis file; required whenever the file exists; append the
                                 non-SUCCESS status token, e.g. `deep_analysis/<PR>.md
                                 (SOURCE_ACCESS_BLOCKED)`)
```

- [ ] **Step 5: §32 — retain deep-analysis files**

Replace:

```markdown
3. retain P0/P1 PR notes under:

```text
.pta_upstream_watch/pr_notes/<PR>.md
```
```

with:

```markdown
3. retain P0/P1 PR notes under:

```text
.pta_upstream_watch/pr_notes/<PR>.md
```

and P0/P1 deep-analysis files (stage 6.5) under:

```text
.pta_upstream_watch/deep_analysis/<PR>.md
```
```

- [ ] **Step 6: §34 — append deep-analysis questions to the quality bar**

Replace:

```text
What must be validated on HCCL this week?
```

with:

```text
What must be validated on HCCL this week?
Can a PTA developer start adaptation from the deep-analysis file alone?
Is every torch_npu claim in a deep-analysis file backed by source actually read?
Does every proposed test function state what it validates and why existing tests miss it?
```

- [ ] **Step 7: Verify**

```bash
grep -n 'deep_analysis\|Deep analysis\|deep-analysis\|torch_npu_checkout' distributed-upstream-watch/skills/validation-output-state.md
```

Expected: matches in §25 (tree + state.json + field), §27 (Deep analysis label), §32 (retention), and none contradicting.

Run the reusable CJK check. Expected: `CJK: NONE in all rule files`

- [ ] **Step 8: Commit**

```bash
git add distributed-upstream-watch/skills/validation-output-state.md
git commit -m "docs(watch): deep-analysis contract in state/report rules (§25/§27/§32/§34)"
```

---

### Task 4: Cross-ref in `priority-and-action.md` (§18)

**Files:**
- Modify: `distributed-upstream-watch/skills/priority-and-action.md` (end of §18)

- [ ] **Step 1: Add the stage 6.5 handoff note**

After the §18 P3 examples code block (the block ending ``` after `prototype`), insert before the `---` separator that precedes §19:

```markdown
P0 and P1 PRs flow into stage 6.5 deep analysis ([skills/deep-analysis.md](deep-analysis.md)) immediately after this stage; P2/P3 PRs never do.
```

- [ ] **Step 2: Verify**

```bash
grep -n 'deep-analysis' distributed-upstream-watch/skills/priority-and-action.md
```

Expected: one match in §18.

Run the reusable CJK check. Expected: `CJK: NONE in all rule files`

- [ ] **Step 3: Commit**

```bash
git add distributed-upstream-watch/skills/priority-and-action.md
git commit -m "docs(watch): stage 6.5 handoff note in priority model (§18)"
```

---

### Task 5: Update `README.md` (Chinese developer docs)

**Files:**
- Modify: `distributed-upstream-watch/README.md`

- [ ] **Step 1: Update the directory tree**

Replace:

```markdown
│   ├── priority-and-action.md          # 阶段 6:P0-P3 优先级、Impact Score、action、回植(§18-22)
│   └── validation-output-state.md      # 阶段 7:验证、输出、状态、去重、报告格式、部署、质量线(§23-34)
```

with:

```markdown
│   ├── priority-and-action.md          # 阶段 6:P0-P3 优先级、Impact Score、action、回植(§18-22)
│   ├── deep-analysis.md                # 阶段 6.5:P0/P1 深度分析——实现解读、适配方案、测试函数清单(§35-39)
│   └── validation-output-state.md      # 阶段 7:验证、输出、状态、去重、报告格式、部署、质量线(§23-34)
```

- [ ] **Step 2: Update the 执行流程 table**

Insert after the stage-6 row:

```markdown
| 6.5 | `skills/deep-analysis.md` | P0/P1 深度分析文件(`deep_analysis/<PR>.md`) |
```

And after the paragraph about step 5 on-demand loading (the paragraph beginning `步骤 5 **按需加载**`), append a new paragraph:

```markdown
步骤 6.5 仅对本周窗口内新出现(或触发重做)的 P0/P1 运行;历史 P0/P1 可用 `/distributed-upstream-watch deep-analyze <PR号>` 按需补做,重做会覆写旧文件并记 `supersedes:` 行。
```

- [ ] **Step 3: Update the 输出文件 table**

Insert after the pr_notes row:

```markdown
| `.pta_upstream_watch/deep_analysis/{pr_number}.md` | P0/P1 深度分析:实现与功能解读、torch_npu 适配方案(含"PTA 源码是否需要修改"判定行)、测试用例分析(含"是否需要新增测试函数"判定行) |
| `.pta_upstream_watch/checkouts/torch_npu/` | 深度分析用的 torch_npu 浅克隆(`PTA_TORCH_NPU_DIR` 未设置时自动创建) |
```

- [ ] **Step 4: Add the key-concept subsection**

After the `### PR 变更分类(周报 PR Change Classification 节)` section (i.e., before `## 横切约定`), insert:

```markdown
### P0/P1 深度分析(Stage 6.5)

对每周新出现的 P0/P1,在定级(stage 6)之后、周报(stage 7)之前,逐 PR 产出深度分析文件 `.pta_upstream_watch/deep_analysis/<PR>.md`,回答四个问题:

1. 该 PR 的实现与功能(语义级解读 + 关键文件/函数表,含 torch.distributed API 的通信原语拆解);
2. torch_npu 适配方案(修改清单:文件 / 函数 / 修改内容 / 源码依据);
3. **PTA 源码是否需要修改**(显式判定行 `PTA source modification required: YES / NO / PARTIAL`);
4. **是否需要新增测试用例函数**(显式判定行 `New test functions required: YES / NO`;YES 时给出函数名 / 验证语义 / 目标文件 / world_size / 验证层清单)。

硬约束:适配结论必须引用**实读**的 torch_npu 源码(`PTA_TORCH_NPU_DIR` 环境变量;未设置时自动浅克隆到 `.pta_upstream_watch/checkouts/torch_npu/`);禁止凭记忆推断 torch_npu 内部实现。源码不可得时标 `SOURCE_ACCESS_BLOCKED`,只产出存根文件,该 PR 进周报 Watch next。周报对应结论保留紧凑 Deep dive 摘要并新增 `Deep analysis:` 链接行,完整论证只在深度分析文件,不重复。规则见 `skills/deep-analysis.md`(§35-39)。
```

- [ ] **Step 5: Add the on-demand invocation to 快速开始**

In section `### 3. 运行周扫描`, after the block showing the weekly invocation and the paragraph `Claude 加载 SKILL.md,按序走完 7 个阶段。产出入在 .pta_upstream_watch/ 下。` — first fix the stale stage count by replacing `按序走完 7 个阶段` with `按序走完 8 个阶段`, then append:

```markdown
按需对历史 P0/P1 补做/重做深度分析:

```
/distributed-upstream-watch deep-analyze 196651
```
```

- [ ] **Step 6: Verify**

```bash
grep -n 'deep_analysis\|深度分析' distributed-upstream-watch/README.md
```

Expected: matches in 目录结构、执行流程、输出文件、关键概念、快速开始 — all five sections updated.

- [ ] **Step 7: Commit**

```bash
git add distributed-upstream-watch/README.md
git commit -m "docs(watch): README deep-analysis stage, outputs and key concept"
```

---

### Task 6: Update `SECTION_INVENTORY.md` + final verification pass

**Files:**
- Modify: `distributed-upstream-watch/SECTION_INVENTORY.md`

- [ ] **Step 1: Append §35-§39 rows to the table**

After the row `| 34 | Quality Bar | 1973-1998 | skills/validation-output-state.md | ☑ |`, append:

```markdown
| 35 | Deep Analysis Scope and Trigger | — | skills/deep-analysis.md | new (2026-09-21) |
| 36 | Required Inputs and Source Grounding | — | skills/deep-analysis.md | new (2026-09-21) |
| 37 | Analysis Procedure | — | skills/deep-analysis.md | new (2026-09-21) |
| 38 | Deep Analysis Output Template | — | skills/deep-analysis.md | new (2026-09-21) |
| 39 | Deep Analysis Failure Handling and Quality Bar | — | skills/deep-analysis.md | new (2026-09-21) |
```

- [ ] **Step 2: Append a dated verification block**

At the end of the file, append:

```markdown
---

## Verification (deep-analysis addition, 2026-09-21)

- §35-§39 live in skills/deep-analysis.md: YES
- 8 sub-skill files present: YES
- SKILL.md under 200 lines: YES
- No CJK characters in skill rule files (deep-analysis.md uses `<Chinese>` placeholders per the §27 convention): YES
- §25/§27/§32/§34 contracts updated in sync with §35-§39: YES
```

- [ ] **Step 3: Full verification pass**

```bash
ls distributed-upstream-watch/skills/ && wc -l distributed-upstream-watch/SKILL.md
grep -c 'new (2026-09-21)' distributed-upstream-watch/SECTION_INVENTORY.md
grep -n 'deep-analysis' distributed-upstream-watch/SKILL.md distributed-upstream-watch/skills/priority-and-action.md distributed-upstream-watch/skills/validation-output-state.md | wc -l
```

Expected: 8 files in skills/; SKILL.md < 200 lines; `5`; ≥4 cross-file matches.

Run the reusable CJK check one final time. Expected: `CJK: NONE in all rule files`

- [ ] **Step 4: Commit**

```bash
git add distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "docs(watch): section inventory §35-39 and deep-analysis verification"
```

---

## Plan Self-Review (completed)

- **Spec coverage**: §4.1 触发面→Task 1 §35;§4.2 输入/克隆→Task 1 §36;§4.3 证据规则→Task 1 §36/§37;§4.4 模板→Task 1 §38(+Task 3 §27 链接行);§4.5 七处文件改动→Tasks 1-6(state.json 为运行时写入,实现期不改,§25 schema 由 Task 3 定义);§4.6 失败处理→Task 1 §39;§4.7 质量线→Task 1 §39 + Task 3 §34;验收标准 1-5 全部有对应规则落点。无缺口。
- **Placeholder scan**: 无 TBD/TODO;所有文件内容完整内联。
- **Consistency**: 判定行标签统一为 `PTA source modification required:` / `New test functions required:`(spec §4.4 中文标签在计划中统一为英文 literal,与周报 `Deep dive:`/`Validation:` 标签惯例及 rule 文件 no-CJK 约束一致——这是对 spec 模板的一处一致性细化,语义不变);状态↔深度配对(SUCCESS↔FULL / PARTIAL↔LIMITED / blocked→stub+depth NONE)在 §38/§39 与 §25 state 字段间一致;`Deep analysis:` 链接行格式在 Task 1 §38 与 Task 3 §27 间一致。
