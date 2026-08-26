# Weekly Report Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the weekly report from 17 flat numbered sections into a three-part hierarchy (Overview / Module Analysis / Cross-cutting Conclusions) organized by distributed module with per-module Input→Output subsections; migrate report_2026-08-16.md; update every section anchor in distributed-upstream-watch and pta-adapt-agent to the new English heading anchors.

**Architecture:** Presentation-layer only. The watch skill's §27 report-format spec is rewritten (scan logic and state untouched); the current report is migrated with zero information loss; agent skill files switch `§N` references to stable English heading anchors (headings ARE the anchors — the pre-existing convention of English headings + Chinese body). `env_check.py` is untouched (it keys on the `torch baseline tag` table row, which is preserved verbatim).

**Tech Stack:** Markdown rule files (English, CJK-free for skill rules), Chinese report body, Git Bash verification greps.

**Spec:** `docs/superpowers/specs/2026-08-26-weekly-report-restructure-design.md`

**Note on TDD:** rule-book/markdown artifacts — "tests" are grep verification of anchors, information-completeness checks on the migrated report, an `env_check.py` parse run, and the agent tool regression suite.

---

### Task 1: Rewrite the report format spec (validation-output-state.md §27)

**Files:**
- Modify: `distributed-upstream-watch/skills/validation-output-state.md` (§27 body, from `# 27. Weekly Report Format` up to but excluding `# 28. Example Reasoning Pattern`)

- [ ] **Step 1: Replace the §27 body with the new format definition**

Replace everything between `# 27. Weekly Report Format` and `# 28. Example Reasoning Pattern` with:

```markdown
# 27. Weekly Report Format

Every run must output this structure. The report body is Chinese; headings are English and ARE the parsing anchors for downstream skills (pta-adapt-agent keys on them) — never renumber, rename, or translate a heading. Three H2 parts, in this order: Overview, Module Analysis, Cross-cutting Conclusions.

Skeleton:

```markdown
# PTA Distributed Upstream Weekly (<scan window>)

## Overview

### Executive Summary
### Baseline Status
### Scan Statistics

## Module Analysis

### <Module heading>                          (one H3 per module with changes this week)
#### Input: Upstream Changes This Week
#### Output: PTA Conclusions

## Cross-cutting Conclusions

### Test File Gaps
### Final Weekly Actions
### Do-not-sync List
### Next Week Watchlist
### PR Change Classification
```

Module set and fixed order (list ONLY modules with changes this week; a module with no change gets no section):

```text
c10d / ProcessGroup
Test Infrastructure
DCP / Checkpoint
DTensor / DeviceMesh
FSDP / FSDP2
Pipeline Parallel
symm_mem
Elastic / Rendezvous
RPC
Misc: Mechanical Refactors and Noise
```

Assignment rule: by the path-to-module table ([reference/path-to-module.md](../reference/path-to-module.md)). A test-infrastructure PR whose subject under test is a single module may be filed under that module when the deep dive concerns the module itself; otherwise it goes to Test Infrastructure. Mechanical refactors and noise-filtered items go to Misc. The Misc section also carries the old noise-filtered exclusions (path-gate failures, unmerged removals) as context lists.

## Overview subsections

- **Executive Summary** — max 8 bullets: P0/P1/P2/P3 counts, highest-impact semantic change, largest testcase exposure, baseline-drift risk, PTA master test-file gap count (cross-ref Test File Gaps), top engineering action.
- **Baseline Status** — the table exactly as before (PTA branch / torch baseline tag / torch baseline commit / upstream target / current upstream release / main HEAD / scan window / scan method / baseline drift). The `torch baseline tag` row format is machine-parsed by pta-adapt-agent `tools/env_check.py` — MUST NOT change.
- **Scan Statistics** — the full-count statistics of the old format: window enumeration counts, path-gate stage counts (A/B/C/D), merge verification, previous-week dedup, new-analysis count, by-priority counts, and a by-module breakdown keyed on the module set above.

## Module Analysis subsections

Each module H3 contains exactly two H4 subsections — the per-module cause→effect pair:

### Input: Upstream Changes This Week

- One PR table (old Important-PR-Lifecycle columns minus the Area column — the module heading carries it):

```markdown
| Priority | PR | State | Introduced | Implementation files | Test files |
|---|---|---|---|---|---|
```

State is always `merged`; the table includes legacy PRs re-commanded by Final Weekly Actions (mark them `merged <date> (legacy carry)`).

- Below the table, for each important PR, bullet lines with the old Feature-Evolution fields: origin PR / introduced in / baseline behavior / new upstream behavior / exists in PTA baseline (YES / NO / PARTIAL) / PTA gap.

### Output: PTA Conclusions

Per PR (or per topic where a conclusion spans PRs), include ONLY the lines that apply — never write an empty filler block:

```text
PTA impact:                    (incl. PU1/backend impact and ProcessGroupHCCL contract impact)
Deep dive:                     (P0/P1 PRs — the full deep-dive template: motivation, old/new behavior,
                                 implementation files, test files, new/changed testcases, impl↔test
                                 dependency, exists in baseline, affected PTA component, torch_npu/HCCL
                                 code, PU1 impact, CANN/HCCL dependency, compatibility risk, backport
                                 dependency, recommended action, validation plan)
Impl↔test dependency:          (test file ↔ required semantic PR row)
Baseline drift:                (TESTCASE_TOO_NEW_FOR_BASELINE / aligned / no material drift verdict)
Backport decision:             (decision + minimal coherent backport set)
Validation plan:               (Layer 1-4 lists — pta-adapt-agent's --tests source)
Marker:                        (`PTA_MASTER_TEST_GAP` when the PR appears in Test File Gaps)
```

## Cross-cutting Conclusions subsections

- **Test File Gaps** — the gap section rules (unchanged from the pre-restructure §7.5): the dual-reference Stage 2.5 source note, the gap table (`| PR | Missing test files | In Final Weekly Actions | Check unknown |`), the clear-PR note, the closing statement (report language) that gap PRs need developer manual review and a second human review before the report is imported into pta-adapt-agent, and the no-gap fallback line. Row marker scope: every affected row elsewhere in the report (module Input/Output entries, Do-not-sync List, Final Weekly Actions items, PR Change Classification) carries the token `PTA_MASTER_TEST_GAP`; a Final Weekly Actions item for a gap PR MUST contain the token in its item text.
- **Final Weekly Actions** — ends the report with exactly the three blocks, content contract unchanged:

```text
PTA actions this week:

1. ...

Do-not-sync list:

1. ...

Watch next:

1. ...
```

- **Do-not-sync List** — the old do-not-sync rules: testcases too new for the baseline, middle PRs of incomplete stacks, NCCL-only features with no generic contract impact, unknown-dependency tests, closed/unmerged experimental PRs.
- **Next Week Watchlist** — the old watchlist rules: per merged PR awaiting a trigger (current state / why important / trigger / PTA preparation); triggers are baseline upgrade, dependency merged, release branch cut (planning signal only), test enabled for PrivateUse1, API stabilized. Never open PRs.
- **PR Change Classification** — the old classification rules verbatim: covers every PR named anywhere in the report; classification from the GitHub files payload via the path-to-module table; counts line (`Counts: both N, test-only N, native-only N, interface-declaration/docs-only N.`); table `| PR | Priority | Module | Key files |`; closing PTA-observation paragraph (native-only / test-only / both reading order, four-question check cross-ref).

The pre-restructure section numbers (§1-§17) map to the new locations per `docs/superpowers/specs/2026-08-26-weekly-report-restructure-design.md` §4.
```

- [ ] **Step 2: Verify anchors and language**

```bash
cd "D:\Dataall\dev\Ascend\Skills-For-PTA-Efficiency"
grep -n "Final Weekly Actions\|Test File Gaps\|Module Analysis" distributed-upstream-watch/skills/validation-output-state.md | head
python -c "t=open('distributed-upstream-watch/skills/validation-output-state.md',encoding='utf-8').read(); print('CJK:', sum(1 for c in t if '一'<=c<='鿿'))"
```
Expected: new anchors present; `CJK: 0`.

- [ ] **Step 3: Commit**

```bash
git add distributed-upstream-watch/skills/validation-output-state.md
git commit -m "feat(watch): report format v2 - three-part hierarchy with module analysis"
```

---

### Task 2: Update watch-side section references (enrichment, SKILL.md, README)

**Files:**
- Modify: `distributed-upstream-watch/skills/enrichment-and-dependency.md`
- Modify: `distributed-upstream-watch/SKILL.md`
- Modify: `distributed-upstream-watch/README.md`

- [ ] **Step 1: enrichment-and-dependency.md §6.5 anchor updates**

Apply these replacements (old → new):

| Old string | New string |
|---|---|
| `legacy PRs re-commanded by the report's §16` | `legacy PRs re-commanded by the report's Final Weekly Actions` |
| `gap-filled PRs (§6 deep-dive / §14 / §17 of the report)` | `gap-filled PRs (module Output deep dives / Do-not-sync List / PR Change Classification of the report)` |
| `The report's §7.5 section and the `PTA_MASTER_TEST_GAP` row markers` | `The report's Test File Gaps section and the `PTA_MASTER_TEST_GAP` row markers` |
| `(they appear in §17); the marker is informational` | `(they appear in PR Change Classification); the marker is informational` |

- [ ] **Step 2: SKILL.md §4 anchor update**

Replace `**PR change classification (§17 subsection of §27)**: lives in skills/validation-output-state.md weekly report format.` with `**PR change classification**: the `PR Change Classification` section of the §27 report format in skills/validation-output-state.md.`

- [ ] **Step 3: README.md (Chinese) anchor updates**

Replace `### PTA master 测试文件缺口检测(Stage 2.5,周报 §7.5)` heading with `### PTA master 测试文件缺口检测(Stage 2.5,周报 Test File Gaps 节)`, and inside that subsection replace `(报告 §7.5 + 行级标记)` with `(报告 Test File Gaps 节 + 行级标记)`. Replace `### PR 变更分类(周报 §17)` with `### PR 变更分类(周报 PR Change Classification 节)`. In the 目录结构 tree, `validation-output-state.md` comment `阶段 7:验证、输出、状态、去重、报告格式、部署、质量线(§23-34)` stays (spec sections unchanged).

- [ ] **Step 4: Verify and commit**

```bash
grep -rn "§1[3-7]\|§7\.5\|§16\|§17" distributed-upstream-watch/skills/enrichment-and-dependency.md distributed-upstream-watch/SKILL.md
```
Expected: no report-section references remain (own-spec §N references such as §23-34 are fine).
README is Chinese — no CJK constraint.

```bash
git add distributed-upstream-watch/skills/enrichment-and-dependency.md distributed-upstream-watch/SKILL.md distributed-upstream-watch/README.md
git commit -m "feat(watch): section anchors updated to report format v2 headings"
```

---

### Task 3: Migrate report_2026-08-16.md to the new structure

**Files:**
- Modify: `.pta_upstream_watch/report_2026-08-16.md`

- [ ] **Step 1: Rewrite the report into the new skeleton**

Module assignment for this week's content (all content moves verbatim except noted):

| New module H3 | Content (old location) |
|---|---|
| `### c10d / ProcessGroup` | Input: legacy #193023 row (from §16-4/§13: capability bitset 编译期适配, merged 08-11 legacy carry); note 本期无新增 c10d 契约变更 (§4). Output: #193023 conclusion (对照 Backend.hpp 新接口做能力声明迁移, from §13/§16-4) + `PTA_MASTER_TEST_GAP` marker. |
| `### Test Infrastructure` | Input: #189863 row (§5 行, 去 Area 列) + 特性描述 (§4: backend() 走 get_default_backend_for_device) + legacy #193347/#187901/#189975/#191411 rows (§16-4 四条测试路径复跑, 标 legacy carry). Output: #189863 深挖 (§6 全文), 依赖行 (§7 行1), PU1 影响 (§9 行1), 回植决策 (§11 行1), 验证计划 Layer1-3 (§12 行1), 缺口标记; legacy 四条的复跑结论 (§16-4). |
| `### DCP / Checkpoint` | Input: #191909、#190672 rows (§5) + 特性 (§4). Output: 依赖行 (§7 行2-3), PU1 影响 (§9 行2), 回植 (§11 行2), 验证计划 (§12 行2), 缺口标记; #193115 不在此模块. |
| `### symm_mem` | Input: #193115 row (§5) + 特性 (§4 谓词重构). Output: 四问判定 (§10), 回植 DO_NOT_SYNC (§11 行3), 验证计划 (§12 行3), 缺口标记. |
| `### Misc: Mechanical Refactors and Noise` | Input: #179400/#179436/#184795/#191011 rows (§5, 去 Area 列). Output: 一句机械重构无语义变化 (NO_ACTION) + 缺口标记; 路径门未通过清单与未合入剔除 (§15 后两块) 作为 context lists 保留在本节. |

Overview: §1 bullets 全部保留 (含缺口计数 bullet, 其中 "§7.5" 改 "Test File Gaps"); §3 表格**逐字保留**(含 `torch baseline tag` 行); §2 统计全部保留(按域计数表的 key 保持原样, 加一行说明模块划分见 Module Analysis)。

Cross-cutting Conclusions:
- `### Test File Gaps`:原 §7.5 全文迁入;表列「在 §16 动作中」改「In Final Weekly Actions」(§16-1 → Final Weekly Actions item 1 等);结尾声明保留。
- `### Final Weekly Actions`:原 §16 三块原样(PTA actions this week / Do-not-sync list / Watch next),条目里的 "§7.5" 引用改 "Test File Gaps"。
- `### Do-not-sync List`:原 §14 全文(条目内 "§7.5" 改 "Test File Gaps")。
- `### Next Week Watchlist`:原 §13 表格原样。
- `### PR Change Classification`:原 §17 全文(开头覆盖范围句、counts 行、表格、结尾观察段;行内 "§7.5" 改 "Test File Gaps","§10" 改 "c10d 模块 Output")。

Header REPORT_STATUS quote block:保留原样。

- [ ] **Step 2: Completeness verification**

```bash
cd "D:\Dataall\dev\Ascend\Skills-For-PTA-Efficiency"
grep -c "189863\|193115\|191909\|190672\|179400\|179436\|184795\|191011\|193023\|193347\|187901\|189975\|191411" .pta_upstream_watch/report_2026-08-16.md
grep -c "PTA_MASTER_TEST_GAP" .pta_upstream_watch/report_2026-08-16.md
grep -n "torch baseline tag" .pta_upstream_watch/report_2026-08-16.md
for h in "## Overview" "## Module Analysis" "## Cross-cutting Conclusions" "### Test File Gaps" "### Final Weekly Actions" "### Do-not-sync List" "### Next Week Watchlist" "### PR Change Classification"; do grep -c "^$h$" .pta_upstream_watch/report_2026-08-16.md; done
```
Expected: 13 PRs all present (each ≥1); `PTA_MASTER_TEST_GAP` count unchanged from pre-migration (record before migrating: `git show HEAD:.pta_upstream_watch/report_2026-08-16.md | grep -c PTA_MASTER_TEST_GAP` → expected 27); baseline tag row present; each anchor heading exactly 1.

- [ ] **Step 3: Commit**

```bash
git add .pta_upstream_watch/report_2026-08-16.md
git commit -m "feat(watch): migrate report 2026-08-16 to module-based hierarchy"
```

---

### Task 4: Agent task-planning.md anchor updates

**Files:**
- Modify: `pta-adapt-agent/skills/task-planning.md`

- [ ] **Step 1: Apply the replacement table**

| Old string (unique fragment) | New string |
|---|---|
| `The report may carry §7.5 rows and` | `The report may carry Test File Gaps rows and` |
| `the report's §3 baseline table (torch baseline tag + commit)` | `the report's Baseline Status table (torch baseline tag + commit)` |
| `cross-check it against the report's classification tables (§4 Feature Evolution, §5 PR Lifecycle, §6 Deep Dive, §17)` | `cross-check it against the report's per-module sections (Module Analysis Input/Output) and the PR Change Classification section` |
| `from the report's classification (§5/§6/§17, or `seen_prs` for legacy PRs)` | `from the report's module Output conclusions and PR Change Classification (or `seen_prs` for legacy PRs)` |
| `overrides a passive `MONITOR_UPSTREAM`/`NO_ACTION` classification of the same PR in §4/§5/upstream `seen_prs`; the row's source is then §16 (the report's final engineering actions)` | `overrides a passive `MONITOR_UPSTREAM`/`NO_ACTION` classification of the same PR in the module tables or upstream `seen_prs`; the row's source is then Final Weekly Actions (the report's final engineering actions)` |
| `e.g. #189863 stays `TEST_ENABLEMENT_REQUIRED` per §4/§5/§6` | `e.g. #189863 stays `TEST_ENABLEMENT_REQUIRED` per its module Output conclusion` |
| `## 2.2 Gap-fill — §6 deep dive and §17 classification` | `## 2.2 Gap-fill — module deep dives and PR Change Classification` |
| `1. **§6 P0/P1 deep dive**: every P0/P1 PR deep-dived in §6` | `1. **Module Output deep dive**: every P0/P1 PR deep-dived in a module's Output subsection` |
| `2. **§14 do-not-sync list**` | `2. **Do-not-sync List**` |
| `3. **§17 classification rows**: every row of the §17 table that is not already covered by §16 (or by §6/§14)` | `3. **PR Change Classification rows**: every row of the classification table that is not already covered by Final Weekly Actions (or by module deep dives / the Do-not-sync List)` |
| `priority from the §17 row, action from the same PR's §5 Action column (or §4, for PRs §5 does not classify)` | `priority from the classification row, action from the PR's module Output conclusion` |
| `An item is "covered" by §16 when the same PR appears in §16 with an action — never create two rows for one PR. When §16 and §17 disagree on action or priority, §16 (the report's final engineering actions) wins` | `An item is "covered" by Final Weekly Actions when the same PR appears there with an action — never create two rows for one PR. When Final Weekly Actions and PR Change Classification disagree on action or priority, Final Weekly Actions (the report's final engineering actions) wins` |
| `## 2.3 Legacy references in §16` (heading) | `## 2.3 Legacy references in Final Weekly Actions` |
| `§16 routinely carries forward` | `Final Weekly Actions routinely carries forward` |
| `in the previous week's report (§17 or §16 of `report_<prev>.md`)` | `in the previous week's report (PR Change Classification or Final Weekly Actions of `report_<prev>.md`)` |
| `per report §14 they are not reported` | `per the report's Do-not-sync List they are not reported` |
| `§16 "Watch next" triggers` | `Final Weekly Actions "Watch next" triggers` |
| `(`§16` / `§6` / `§14` / `§17` / `legacy-§16`)` | `(`actions` / `module-output` / `do-not-sync` / `classification` / `legacy-actions`)` |
| `the report's §16 actions are themselves phrased` | `the report's Final Weekly Actions items are themselves phrased` |
| `- the §16 item text for the PR contains the token `PTA_MASTER_TEST_GAP`, or` | `- the Final Weekly Actions item text for the PR contains the token `PTA_MASTER_TEST_GAP`, or` |
| `1. Every §16 "PTA actions this week" item maps to exactly one row` | `1. Every Final Weekly Actions "PTA actions this week" item maps to exactly one row` |
| `2. Every §6 P0/P1 deep-dive item and every §17 row not covered by §16 maps to a row (Section 2.2).` | `2. Every module Output deep-dive item and every PR Change Classification row not covered by Final Weekly Actions maps to a row (Section 2.2).` |
| `8. Every held row (Section 2.6) carries gap evidence (the §16 `PTA_MASTER_TEST_GAP` token or` | `8. Every held row (Section 2.6) carries gap evidence (the Final Weekly Actions `PTA_MASTER_TEST_GAP` token or` |

- [ ] **Step 2: Sweep remaining report-§ references**

```bash
grep -n "§[0-9]" pta-adapt-agent/skills/task-planning.md | grep -v "Section [0-9]\|§2\.[0-9]\|Sections 3\|Section 4\|Section 5\|Section 7"
```
Expected: empty (remaining hits are the file's OWN section references like Section 2.2/§2.3/§2.6 — verify each by eye). CJK check: `python -c "t=open('pta-adapt-agent/skills/task-planning.md',encoding='utf-8').read(); print('CJK:', sum(1 for c in t if '一'<=c<='鿿'))"` → 0.

- [ ] **Step 3: Commit**

```bash
git add pta-adapt-agent/skills/task-planning.md
git commit -m "feat(adapt-agent): S1 parses report format v2 heading anchors"
```

---

### Task 5: Agent per-pr-iteration.md anchor updates

**Files:**
- Modify: `pta-adapt-agent/skills/per-pr-iteration.md`

- [ ] **Step 1: Apply the replacement table**

| Old string fragment | New string |
|---|---|
| `the §12 Validation Plan (Layer 1-4 test lists, Section 7), §8 Baseline Drift (drift evidence, Section 3.4), §7 test/implementation dependency watch` | `the module Output validation plans (Layer 1-4 test lists, Section 7), module Output drift rows (drift evidence, Section 3.4), module Output dependency rows` |
| `--commits <sha1,sha2,...> — cherry-pick the upstream merge commit(s) (report §11 backport set)` | `--commits <sha1,sha2,...> — cherry-pick the upstream merge commit(s) (module Output backport rows)` |
| `--tests <layer test path from the report §12 layer lists (Section 7)>` | `--tests <layer test path from the module Output validation-plan layer lists (Section 7)>` |
| `consult report §8 drift rows and failure_memory patterns` | `consult the module Output drift rows and failure_memory patterns` |
| `consult report §7/§8/§12; then decide` | `consult the module Output dependency/drift/validation rows; then decide` |
| `For rows whose report §12 Validation Plan prescribes layers` | `For rows whose module Output validation plan prescribes layers` |
| `comes from the layer lists of the row's PR (report §12)` | `comes from the layer lists of the row's PR (module Output validation plan)` |
| `take the result from the report's §12 NCCL reference row` | `take the result from the module Output validation plan's NCCL reference row` |

- [ ] **Step 2: Sweep and language check**

```bash
grep -n "§[0-9]" pta-adapt-agent/skills/per-pr-iteration.md | grep -v "Section [0-9]\|§2\.[0-9]\|Sections 3\|§3\.[0-9]"
python -c "t=open('pta-adapt-agent/skills/per-pr-iteration.md',encoding='utf-8').read(); print('CJK:', sum(1 for c in t if '一'<=c<='鿿'))"
```
Expected: no report-section references remain (`§3.1`-`§3.5` are the file's own subsections — keep); CJK 0.

- [ ] **Step 3: Commit**

```bash
git add pta-adapt-agent/skills/per-pr-iteration.md
git commit -m "feat(adapt-agent): S4 reads validation/backport data from module Output rows"
```

---

### Task 6: Agent output-and-report.md + baseline-and-build.md anchor updates

**Files:**
- Modify: `pta-adapt-agent/skills/output-and-report.md`
- Modify: `pta-adapt-agent/skills/baseline-and-build.md`

- [ ] **Step 1: output-and-report.md replacements**

| Old string fragment | New string |
|---|---|
| `§12 Validation Plan (Layer 1-4 test lists) and §3 baseline table (tag + commit` | `module Output validation plans (Layer 1-4 test lists) and Baseline Status table (tag + commit` |
| `the validation evidence follows the §12 layer list of the task's PR` | `the validation evidence follows the module Output validation-plan layer list of the task's PR` |
| every other `§12` occurrence in the file | `module Output validation plan` (check each with `grep -n "§12" ...`) |
| `§3 baseline table` (if any remain) | `Baseline Status table` |

- [ ] **Step 2: baseline-and-build.md replacement**

| Old string fragment | New string |
|---|---|
| `**Weekly report section 3**: `.pta_upstream_watch/report_<date>.md` — the `torch baseline tag` row is the authoritative baseline tag` | `**Weekly report Baseline Status section**: `.pta_upstream_watch/report_<date>.md` — the `torch baseline tag` row is the authoritative baseline tag` |

- [ ] **Step 3: Sweep, language check, commit**

```bash
grep -n "§[0-9]" pta-adapt-agent/skills/output-and-report.md pta-adapt-agent/skills/baseline-and-build.md | grep -v "Section [0-9]\|§[0-9]\.[0-9]"
python -c "
for p in ['pta-adapt-agent/skills/output-and-report.md','pta-adapt-agent/skills/baseline-and-build.md']:
    t=open(p,encoding='utf-8').read(); print(p,'CJK:',sum(1 for c in t if '一'<=c<='鿿'))"
git add pta-adapt-agent/skills/output-and-report.md pta-adapt-agent/skills/baseline-and-build.md
git commit -m "feat(adapt-agent): S3/S5-S6 reference report format v2 anchors"
```

---

### Task 7: Verification suite

- [ ] **Step 1: env_check.py parses the migrated report**

```bash
cd "D:\Dataall\dev\Ascend\Skills-For-PTA-Efficiency\pta-adapt-agent" && python tools/env_check.py --report ../.pta_upstream_watch/report_2026-08-16.md 2>/dev/null | python -c "import json,sys; d=json.load(sys.stdin); print('report_baseline_tag:', d['report_baseline_tag'])"
```
Expected: `report_baseline_tag: 2.14.0.dev20260719` (trailing note tolerated by the regex — the captured value before `(` or `|`).

- [ ] **Step 2: S1 anchor resolution drill**

For each anchor the agent's S1 depends on, confirm exactly one heading in the migrated report:

```bash
cd "D:\Dataall\dev\Ascend\Skills-For-PTA-Efficiency"
for h in "### Final Weekly Actions" "### PR Change Classification" "### Test File Gaps" "### Do-not-sync List" "### Baseline Status"; do printf "%s -> " "$h"; grep -c "^$h$" .pta_upstream_watch/report_2026-08-16.md; done
grep -n "Final Weekly Actions item" pta-adapt-agent/skills/task-planning.md | head -3
```
Expected: every count is 1; the drill: trace one §16-style item (Final Weekly Actions item 1, #189863) through updated task-planning §2.1 — its action resolves from the module Output conclusion (Test Infrastructure), priority P1, marker PTA_MASTER_TEST_GAP present → row T-003 held. Same result as the current plan = pass.

- [ ] **Step 3: Tool regression + full CJK sweep**

```bash
cd "D:\Dataall\dev\Ascend\Skills-For-PTA-Efficiency\pta-adapt-agent" && bash tools/tests/test_build.sh 2>&1 | tail -1 && bash tools/tests/test_adapt_pr.sh 2>&1 | tail -1 && python -m pytest tools/tests/test_env_check.py tools/tests/test_run_tests.py tools/tests/test_report_gen.py -q 2>&1 | tail -1
cd .. && python -c "
paths=['distributed-upstream-watch/skills/validation-output-state.md','distributed-upstream-watch/skills/enrichment-and-dependency.md','distributed-upstream-watch/SKILL.md','pta-adapt-agent/skills/task-planning.md','pta-adapt-agent/skills/per-pr-iteration.md','pta-adapt-agent/skills/output-and-report.md','pta-adapt-agent/skills/baseline-and-build.md']
bad=[p for p in paths if any('一'<=c<='鿿' for c in open(p,encoding='utf-8').read())]
print('CJK-free:', not bad, bad)"
```
Expected: `PASS: build.sh tests`, `PASS: adapt_pr.sh tests`, `13 passed`, `CJK-free: True []`.

---

### Task 8: Commit plan doc + push

- [ ] **Step 1: Commit the plan document (if not yet committed) and push**

```bash
cd "D:\Dataall\dev\Ascend\Skills-For-PTA-Efficiency"
git add docs/superpowers/plans/2026-08-26-weekly-report-restructure.md
git commit -m "docs: weekly report restructure implementation plan"
git log --oneline origin/master..HEAD
git push origin master
```
Expected: all restructure commits pushed to origin/master (gitcode).
