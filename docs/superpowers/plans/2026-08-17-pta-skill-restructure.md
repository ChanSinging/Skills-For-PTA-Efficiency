# PTA Distributed Upstream Watch Skill Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split the 1998-line single-file skill `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` into a multi-file skill directory `pta/distributed-upstream-watch/` (SKILL.md + 7 stage sub-skills + 3 reference files), preserving its rule-book nature with zero behavior change.

**Architecture:** Pure organizational restructure. Content moves from one file to many; no rules added, removed, or modified. Original 34 sections map to 7 stage sub-skills by workflow phase; 3 lookup-style tables extract to `reference/`. Main `SKILL.md` becomes navigation-only (~150-200 lines). Old file renamed `.legacy.md` and deleted after one clean weekly scan.

**Tech Stack:** Markdown only. No scripts, no code execution, no dependencies.

**Reference:** Design spec at `docs/superpowers/specs/2026-08-17-pta-skill-restructure-design.md`.

---

## File Structure

Files to create (all under `pta/distributed-upstream-watch/`, all English):

| File | Responsibility | Source sections | Approx lines |
|------|----------------|-----------------|--------------|
| `SKILL.md` | Navigation only: mission, version model, execution flow, sub-skill index, cross-cutting conventions, reference index, loading order | new (distilled from §0 frontmatter + §1-2 + cross-cutting) | ~150-200 |
| `skills/scope-and-discovery.md` | Monitoring scope, upstream signals, weekly search strategy | §1-5 (lines 39-378) | ~340 |
| `skills/enrichment-and-dependency.md` | PR enrichment, implementation↔test dependency Steps A-F | §6-7 (lines 379-496) | ~120 |
| `skills/testcase-and-drift.md` | Testcase classification, baseline drift detection | §8-9 (lines 497-634) | ~140 |
| `skills/impact-analysis.md` | PTA impact, PrivateUse1/OOT, capability matrix | §10-12 (lines 635-803) | ~170 |
| `skills/topic-special-rules.md` | PP / DTensor / FSDP / c10d / stacked PR special rules | §13-17 (lines 804-990) | ~190 |
| `skills/priority-and-action.md` | Priority model, Impact Score, action enum, feature matrix, backport | §18-22 (lines 991-1200) | ~210 |
| `skills/validation-output-state.md` | Validation, output, state, dedup, report format, example, deployment contract, local invocation, GitHub collection, state update, failure handling, quality bar | §23-34 (lines 1201-1998) | ~800 |
| `reference/path-to-module.md` | Path prefix → module lookup table | extracted from §17 PR change classification + §16 c10d rules | ~30 |
| `reference/search-queries.md` | GitHub search query templates | extracted from §5 (lines 317-378) | ~60 |
| `reference/pta-action-enum.md` | PTA action allowed values quick reference | extracted from §20 (lines 1090-1119) | ~25 |

File to rename: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` → `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md`

File to delete (final task, after verification): `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md`

---

## Conventions for Every Sub-skill File

Each sub-skill file starts with this frontmatter and header:

```markdown
---
name: <kebab-case-name>
description: <one-line summary of what this sub-skill covers>
---

# <Title>

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

<list of original section numbers and titles this file contains>

---
```

Body content = verbatim copy of original sections (English, no content change), with internal cross-references updated to point to new paths:
- `§16 four-question check` → `see c10d section in skills/topic-special-rules.md`
- `§10 ProcessGroupHCCL Impact` → `see skills/impact-analysis.md` (or wherever the §10 content lives)
- `§5 search queries` → `see reference/search-queries.md`
- `§20 action enum` → `see reference/pta-action-enum.md`

---

## Task 1: Create directory structure and capture original section inventory

**Files:**
- Create: `pta/distributed-upstream-watch/` (directory)
- Create: `pta/distributed-upstream-watch/skills/` (directory)
- Create: `pta/distributed-upstream-watch/reference/` (directory)
- Create: `pta/distributed-upstream-watch/SECTION_INVENTORY.md` (temporary tracking file, deleted in Task 11)

- [ ] **Step 1: Create directories**

```bash
mkdir -p "pta/distributed-upstream-watch/skills" "pta/distributed-upstream-watch/reference"
```

- [ ] **Step 2: Verify directories exist**

Run: `ls -la pta/distributed-upstream-watch/`
Expected: shows `skills/` and `reference/` subdirectories.

- [ ] **Step 3: Write section inventory file**

Create `pta/distributed-upstream-watch/SECTION_INVENTORY.md` with this content (used to verify all 34 sections are accounted for during migration):

```markdown
# Section Inventory (temporary migration tracking)

Maps original sections to target sub-skill files. Check off each section as it is migrated.

| § | Title | Lines | Target file | Migrated |
|---|-------|-------|-------------|----------|
| 1 | Required Inputs | 39-71 | skills/scope-and-discovery.md | ☐ |
| 2 | Version Model | 72-133 | SKILL.md (mission/version) + skills/scope-and-discovery.md | ☐ |
| 3 | Monitoring Scope | 134-272 | skills/scope-and-discovery.md | ☐ |
| 4 | Upstream Discovery Signals | 273-316 | skills/scope-and-discovery.md | ☐ |
| 5 | Weekly Search Strategy | 317-378 | skills/scope-and-discovery.md (queries → reference/search-queries.md) | ☐ |
| 6 | Candidate PR Enrichment | 379-426 | skills/enrichment-and-dependency.md | ☐ |
| 7 | Implementation↔Test Dependency Analysis | 427-496 | skills/enrichment-and-dependency.md | ☐ |
| 8 | Testcase Classification | 497-586 | skills/testcase-and-drift.md | ☐ |
| 9 | Baseline Drift Detection | 587-634 | skills/testcase-and-drift.md | ☐ |
| 10 | PTA Impact Analysis | 635-714 | skills/impact-analysis.md | ☐ |
| 11 | PrivateUse1 / OOT Backend Special Rule | 715-745 | skills/impact-analysis.md | ☐ |
| 12 | Capability Matrix | 746-803 | skills/impact-analysis.md | ☐ |
| 13 | Pipeline Parallel Special Rule | 804-853 | skills/topic-special-rules.md | ☐ |
| 14 | DTensor / DeviceMesh Special Rule | 854-887 | skills/topic-special-rules.md | ☐ |
| 15 | FSDP/FSDP2 Special Rule | 888-918 | skills/topic-special-rules.md | ☐ |
| 16 | c10d / ProcessGroup Special Rule | 919-950 | skills/topic-special-rules.md | ☐ |
| 17 | Stacked PR Rule | 951-990 | skills/topic-special-rules.md | ☐ |
| 18 | Priority Model | 991-1060 | skills/priority-and-action.md | ☐ |
| 19 | Optional Impact Score | 1061-1089 | skills/priority-and-action.md | ☐ |
| 20 | PTA Action Classification | 1090-1119 | skills/priority-and-action.md (enum → reference/pta-action-enum.md) | ☐ |
| 21 | Baseline-relative Feature Matrix | 1120-1136 | skills/priority-and-action.md | ☐ |
| 22 | Backport Decision Rules | 1137-1200 | skills/priority-and-action.md | ☐ |
| 23 | Validation Strategy | 1201-1251 | skills/validation-output-state.md | ☐ |
| 24 | Recommended PTA Validation Output | 1252-1279 | skills/validation-output-state.md | ☐ |
| 25 | Persistent State | 1280-1337 | skills/validation-output-state.md | ☐ |
| 26 | Deduplication | 1338-1359 | skills/validation-output-state.md | ☐ |
| 27 | Weekly Report Format | 1360-1745 | skills/validation-output-state.md | ☐ |
| 28 | Example Reasoning Pattern | 1746-1805 | skills/validation-output-state.md | ☐ |
| 29 | Local Deployment Contract | 1806-1842 | skills/validation-output-state.md | ☐ |
| 30 | Recommended Local Invocation | 1843-1868 | skills/validation-output-state.md | ☐ |
| 31 | Recommended GitHub Collection Procedure | 1869-1908 | skills/validation-output-state.md | ☐ |
| 32 | Local State Update Rules | 1909-1937 | skills/validation-output-state.md | ☐ |
| 33 | Failure Handling | 1938-1972 | skills/validation-output-state.md | ☐ |
| 34 | Quality Bar | 1973-1998 | skills/validation-output-state.md | ☐ |
```

- [ ] **Step 4: Commit**

```bash
git add pta/distributed-upstream-watch/
git commit -m "chore: scaffold distributed-upstream-watch skill directory and section inventory"
```

---

## Task 2: Create reference/path-to-module.md

**Files:**
- Create: `pta/distributed-upstream-watch/reference/path-to-module.md`
- Source: §17 PR change classification (in current skill file's §27 weekly report format, around the §17 subsection added in a prior turn) + §16 c10d path mappings

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 919-950 (§16 c10d section) and the §17 PR change classification subsection inside §27 weekly report format (search for `## 17. PR Change Classification`).

- [ ] **Step 2: Write reference file**

Create `pta/distributed-upstream-watch/reference/path-to-module.md`:

```markdown
---
name: path-to-module
description: Path prefix to module lookup table for PR change classification and topic routing
---

# Path-to-Module Lookup

Used by the PR change classification step (see `skills/validation-output-state.md` weekly report format) and by topic routing in `skills/topic-special-rules.md`.

## Module assignment by path prefix

| Path prefix | Module |
|-------------|--------|
| `torch/csrc/distributed/c10d/`, `torch/distributed/distributed_c10d.py` | c10d |
| `torch/distributed/checkpoint/`, `torch/distributed/_shard/` | DCP / _shard |
| `torch/distributed/tensor/` | DTensor / DeviceMesh |
| `torch/csrc/distributed/c10d/ProcessGroupNCCL*`, `torch/csrc/cuda/nccl.cpp` | NCCL |
| `torch/csrc/distributed/c10d/symm_mem/`, `torch/distributed/_symmetric_memory/` | symm_mem |
| `torch/distributed/elastic/` | Elastic / rendezvous |
| `torch/distributed/pipelining/`, `test/distributed/pipelining/` | pipelining |
| `torch/csrc/distributed/rpc/` | RPC |
| `torch/distributed/_tools/` | Distributed Tools |
| `torch/testing/_internal/`, `test/` | test infrastructure (module = subject under test) |

## Change-type classification by path prefix

| Path prefix | Change type |
|-------------|-------------|
| `torch/` (except `torch/testing/_internal`) | native code (production code) |
| `test/` or `torch/testing/_internal/` | test code (test files + test infrastructure) |
| both present | both |
| `docs/`, `.pyi`, or build files only (no logic, no tests) | interface-declaration/docs only |

## Note

Classification marks what the PR changed, NOT PTA relevance. CUDA/NCCL-specific implementation files marked "native code" (e.g. symm_mem `CUDASymmetricMemory*.cu`, ProcessGroupNCCL internals) are still observe-only for PTA — apply the four-question check in `skills/topic-special-rules.md` c10d section before deciding whether HCCL must follow.
```

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/reference/path-to-module.md`
Expected: no matches (empty output).

- [ ] **Step 4: Update section inventory**

Edit `pta/distributed-upstream-watch/SECTION_INVENTORY.md`: in the §5 and §16 rows, append `+ reference/path-to-module.md created` to the Target file cell. (No checkmark yet — checkmarks are for body content migration in later tasks.)

- [ ] **Step 5: Commit**

```bash
git add pta/distributed-upstream-watch/reference/path-to-module.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: add path-to-module reference for PR classification"
```

---

## Task 3: Create reference/search-queries.md

**Files:**
- Create: `pta/distributed-upstream-watch/reference/search-queries.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 317-378 (§5 Weekly Search Strategy)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 317-378.

- [ ] **Step 2: Write reference file**

Create `pta/distributed-upstream-watch/reference/search-queries.md` containing the GitHub search query templates extracted from §5, in this structure:

```markdown
---
name: search-queries
description: GitHub search query templates for weekly distributed PR scan
---

# Weekly Search Query Templates

Used by `skills/scope-and-discovery.md`. Queries run against `repo:pytorch/pytorch is:pr is:merged merged:>={<DATE>} base:main`.

## Topic queries

<verbatim copy of every `repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "<TOPIC>"` line from §5>

## Window strategy

<verbatim copy of the scan-window strategy text from §5 (date range, pagination notes, rate-limit handling)>

## Noise filter (pre-classification)

<verbatim copy of any noise-filter rules that appear in §5; the bulk of noise filtering lives in skills/scope-and-discovery.md body, only query-shaped items stay here>
```

Replace `<verbatim copy...>` placeholders with the actual content from lines 317-378. The body of §5 (rules, scope criteria) stays in `skills/scope-and-discovery.md` (Task 5); only query templates and date/window mechanics live here.

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/reference/search-queries.md`
Expected: no matches.

- [ ] **Step 4: Update section inventory**

Edit `pta/distributed-upstream-watch/SECTION_INVENTORY.md` §5 row: append `+ reference/search-queries.md created` to Target file cell.

- [ ] **Step 5: Commit**

```bash
git add pta/distributed-upstream-watch/reference/search-queries.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: add search-queries reference extracted from section 5"
```

---

## Task 4: Create reference/pta-action-enum.md

**Files:**
- Create: `pta/distributed-upstream-watch/reference/pta-action-enum.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 1090-1119 (§20 PTA Action Classification)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 1090-1119.

- [ ] **Step 2: Write reference file**

Create `pta/distributed-upstream-watch/reference/pta-action-enum.md`:

```markdown
---
name: pta-action-enum
description: Allowed values for the PTA action field, with one-line meaning
---

# PTA Action Enum

Used by `skills/priority-and-action.md`. Every P0/P1 item must end with exactly one primary action from this list.

## Allowed values

| Value | Meaning |
|-------|---------|
| `MUST_FOLLOW` | Upstream behavior change PTA must track and align with in the current cycle |
| `BACKPORT_CANDIDATE` | Isolated, low-risk fix worth evaluating for independent backport to PTA baseline |
| `FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER` | Implementation and testcase must sync together; do not sync test alone |
| `TEST_ENABLEMENT_REQUIRED` | Test infrastructure change newly enables tests on PrivateUse1/NPU; prepare to run after baseline upgrade |
| `TESTCASE_TOO_NEW_FOR_BASELINE` | Testcase asserts behavior not present in PTA baseline; do not sync test alone |
| `PTA_ADAPTATION_REQUIRED` | Contract/API change requires PTA code adaptation before baseline upgrade |
| `CANN_HCCL_DEPENDENCY_CHECK` | Behavior depends on a CANN/HCCL version capability; verify minimum version |
| `MONITOR_UPSTREAM` | Upstream change worth watching but no PTA action this cycle |
| `NO_ACTION` | No PTA relevance |

## Forbidden outputs

Never output only `watch`, `keep observing`, or `check later` without a concrete engineering action from the table above.
```

(The table values come verbatim from §20; the "Meaning" column paraphrases the §20 text — keep it short, one line each. If unsure of a meaning, copy the exact text from §20 rather than inventing.)

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/reference/pta-action-enum.md`
Expected: no matches.

- [ ] **Step 4: Update section inventory**

Edit `pta/distributed-upstream-watch/SECTION_INVENTORY.md` §20 row: append `+ reference/pta-action-enum.md created` to Target file cell.

- [ ] **Step 5: Commit**

```bash
git add pta/distributed-upstream-watch/reference/pta-action-enum.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: add pta-action-enum reference extracted from section 20"
```

---

## Task 5: Create skills/scope-and-discovery.md (§1-5)

**Files:**
- Create: `pta/distributed-upstream-watch/skills/scope-and-discovery.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 39-378 (§1-5)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 1-378 (includes frontmatter and §0 mission, which feed the main SKILL.md in Task 12; §1-5 body feeds this sub-skill).

- [ ] **Step 2: Write sub-skill file**

Create `pta/distributed-upstream-watch/skills/scope-and-discovery.md` with the standard frontmatter and header (see "Conventions for Every Sub-skill File" above), then paste the body of §1-5 verbatim with these edits:
- Replace any inline GitHub search query blocks with: `See reference/search-queries.md for the query templates.`
- Keep all monitoring-scope rules, high-priority topics, label usage, and noise-filter statistics criterion verbatim.

Frontmatter for this file:

```markdown
---
name: scope-and-discovery
description: Weekly scan stage 1 — monitoring scope, upstream signals, candidate PR discovery
---

# Scope and Discovery

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §1 Required Inputs
- §2 Version Model (body; mission summary lives in SKILL.md)
- §3 Monitoring Scope
- §4 Upstream Discovery Signals
- §5 Weekly Search Strategy (query templates extracted to reference/search-queries.md)

---
```

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/skills/scope-and-discovery.md`
Expected: no matches.

- [ ] **Step 4: Verify section boundaries**

Run: `grep -n "^# " pta/distributed-upstream-watch/skills/scope-and-discovery.md`
Expected: headers for §1, §2, §3, §4, §5 (or their retitled equivalents — keep original numbering for traceability).

- [ ] **Step 5: Update section inventory**

Edit `pta/distributed-upstream-watch/SECTION_INVENTORY.md`: check the Migrated box (☐ → ☑) for §1, §2, §3, §4, §5.

- [ ] **Step 6: Commit**

```bash
git add pta/distributed-upstream-watch/skills/scope-and-discovery.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: migrate sections 1-5 to skills/scope-and-discovery.md"
```

---

## Task 6: Create skills/enrichment-and-dependency.md (§6-7)

**Files:**
- Create: `pta/distributed-upstream-watch/skills/enrichment-and-dependency.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 379-496 (§6-7)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 379-496.

- [ ] **Step 2: Write sub-skill file**

Create `pta/distributed-upstream-watch/skills/enrichment-and-dependency.md` with frontmatter:

```markdown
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
```

Body = verbatim §6-7 content.

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/skills/enrichment-and-dependency.md`
Expected: no matches.

- [ ] **Step 4: Update section inventory**

Check Migrated boxes for §6, §7.

- [ ] **Step 5: Commit**

```bash
git add pta/distributed-upstream-watch/skills/enrichment-and-dependency.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: migrate sections 6-7 to skills/enrichment-and-dependency.md"
```

---

## Task 7: Create skills/testcase-and-drift.md (§8-9)

**Files:**
- Create: `pta/distributed-upstream-watch/skills/testcase-and-drift.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 497-634 (§8-9)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 497-634.

- [ ] **Step 2: Write sub-skill file**

Create `pta/distributed-upstream-watch/skills/testcase-and-drift.md` with frontmatter:

```markdown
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
```

Body = verbatim §8-9 content.

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/skills/testcase-and-drift.md`
Expected: no matches.

- [ ] **Step 4: Update section inventory**

Check Migrated boxes for §8, §9.

- [ ] **Step 5: Commit**

```bash
git add pta/distributed-upstream-watch/skills/testcase-and-drift.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: migrate sections 8-9 to skills/testcase-and-drift.md"
```

---

## Task 8: Create skills/impact-analysis.md (§10-12)

**Files:**
- Create: `pta/distributed-upstream-watch/skills/impact-analysis.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 635-803 (§10-12)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 635-803.

- [ ] **Step 2: Write sub-skill file**

Create `pta/distributed-upstream-watch/skills/impact-analysis.md` with frontmatter:

```markdown
---
name: impact-analysis
description: Weekly scan stage 4 — PTA impact analysis, PrivateUse1/OOT backend rule, capability matrix
---

# Impact Analysis

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §10 PTA Impact Analysis (semantic / backend-adaptation / test-exposure / compatibility)
- §11 PrivateUse1 / OOT Backend Special Rule
- §12 Capability Matrix

---
```

Body = verbatim §10-12 content.

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/skills/impact-analysis.md`
Expected: no matches.

- [ ] **Step 4: Update section inventory**

Check Migrated boxes for §10, §11, §12.

- [ ] **Step 5: Commit**

```bash
git add pta/distributed-upstream-watch/skills/impact-analysis.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: migrate sections 10-12 to skills/impact-analysis.md"
```

---

## Task 9: Create skills/topic-special-rules.md (§13-17)

**Files:**
- Create: `pta/distributed-upstream-watch/skills/topic-special-rules.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 804-990 (§13-17)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 804-990.

- [ ] **Step 2: Write sub-skill file**

Create `pta/distributed-upstream-watch/skills/topic-special-rules.md` with frontmatter:

```markdown
---
name: topic-special-rules
description: On-demand stage 5 — special rules for PP / DTensor / FSDP / c10d / stacked PRs; load only the relevant section per PR
---

# Topic Special Rules

Part of the PTA Distributed Upstream Watch skill. **Loaded on demand** — when a PR touches one of the topics below, load only that topic's section, not the whole file. See [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §13 Pipeline Parallel Special Rule
- §14 DTensor / DeviceMesh Special Rule
- §15 FSDP/FSDP2 Special Rule
- §16 c10d / ProcessGroup Special Rule (contains the NCCL-only four-question check, cross-referenced by skills/priority-and-action.md)
- §17 Stacked PR Rule

---
```

Body = verbatim §13-17 content. Preserve the four-question check in §16 verbatim; `skills/priority-and-action.md` will reference it as "see c10d section in skills/topic-special-rules.md".

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/skills/topic-special-rules.md`
Expected: no matches.

- [ ] **Step 4: Verify four-question check present**

Run: `grep -n "Did the generic ProcessGroup contract change" pta/distributed-upstream-watch/skills/topic-special-rules.md`
Expected: one match (confirms §16 four-question check migrated intact).

- [ ] **Step 5: Update section inventory**

Check Migrated boxes for §13, §14, §15, §16, §17.

- [ ] **Step 6: Commit**

```bash
git add pta/distributed-upstream-watch/skills/topic-special-rules.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: migrate sections 13-17 to skills/topic-special-rules.md"
```

---

## Task 10: Create skills/priority-and-action.md (§18-22)

**Files:**
- Create: `pta/distributed-upstream-watch/skills/priority-and-action.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 991-1200 (§18-22)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 991-1200.

- [ ] **Step 2: Write sub-skill file**

Create `pta/distributed-upstream-watch/skills/priority-and-action.md` with frontmatter:

```markdown
---
name: priority-and-action
description: Weekly scan stage 6 — priority model (P0-P3), Impact Score, PTA action enum, feature matrix, backport decisions
---

# Priority and Action

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §18 Priority Model (P0 / P1 / P2 / P3 condition lists)
- §19 Optional Impact Score (formula and mapping)
- §20 PTA Action Classification (enum extracted to reference/pta-action-enum.md)
- §21 Baseline-relative Feature Matrix
- §22 Backport Decision Rules

## Cross-reference

The NCCL-only four-question check that gates P2 "observe-only" classification lives in `skills/topic-special-rules.md` c10d section. Apply it before promoting an NCCL-touched PR above P2.

---
```

Body = verbatim §18-22 content, with the §20 action enum table replaced by: `See reference/pta-action-enum.md for the allowed values.` (Keep the surrounding §20 rules about "every P0/P1 item must end with exactly one primary action" and the forbidden `watch / keep observing / check later` outputs.)

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/skills/priority-and-action.md`
Expected: no matches.

- [ ] **Step 4: Verify P0-P3 condition lists present**

Run: `grep -n "^## P0\|^## P1\|^## P2\|^## P3" pta/distributed-upstream-watch/skills/priority-and-action.md`
Expected: four matches (P0, P1, P2, P3 headers).

- [ ] **Step 5: Update section inventory**

Check Migrated boxes for §18, §19, §20, §21, §22.

- [ ] **Step 6: Commit**

```bash
git add pta/distributed-upstream-watch/skills/priority-and-action.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: migrate sections 18-22 to skills/priority-and-action.md"
```

---

## Task 11: Create skills/validation-output-state.md (§23-34)

**Files:**
- Create: `pta/distributed-upstream-watch/skills/validation-output-state.md`
- Source: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 1201-1998 (§23-34)

- [ ] **Step 1: Read source content**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 1201-1998 (largest block — 12 sections).

- [ ] **Step 2: Write sub-skill file**

Create `pta/distributed-upstream-watch/skills/validation-output-state.md` with frontmatter:

```markdown
---
name: validation-output-state
description: Weekly scan stage 7 — validation layers, output, persistent state, dedup, weekly report format (incl. PR change classification), reasoning example, deployment contract, local invocation, GitHub collection, state update, failure handling, quality bar
---

# Validation, Output, and State

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §23 Validation Strategy (Layer 1-4)
- §24 Recommended PTA Validation Output
- §25 Persistent State
- §26 Deduplication
- §27 Weekly Report Format (contains §17 PR Change Classification subsection)
- §28 Example Reasoning Pattern
- §29 Local Deployment Contract
- §30 Recommended Local Invocation
- §31 Recommended GitHub Collection Procedure
- §32 Local State Update Rules
- §33 Failure Handling
- §34 Quality Bar

## Cross-reference

The PR change classification (§17 subsection inside §27 weekly report format) uses the path-to-module table in `reference/path-to-module.md`.

---
```

Body = verbatim §23-34 content. This is the largest file (~800 lines) — paste in two reads if needed (lines 1201-1745, then 1746-1998). Preserve the §17 PR change classification subsection verbatim, including the note: `The classification marks what the PR changed, NOT PTA relevance. CUDA/NCCL-specific implementation files marked "native code"... apply the §16 four-question check` — update the cross-reference from `§16` to `skills/topic-special-rules.md c10d section`.

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/skills/validation-output-state.md`
Expected: no matches.

- [ ] **Step 4: Verify all 12 section headers present**

Run: `grep -c "^# 2[3-9]\.\|^# 3[0-4]\." pta/distributed-upstream-watch/skills/validation-output-state.md`
Expected: 12 (§23 through §34).

- [ ] **Step 5: Verify §17 PR change classification subsection present**

Run: `grep -n "PR Change Classification" pta/distributed-upstream-watch/skills/validation-output-state.md`
Expected: at least one match.

- [ ] **Step 6: Update section inventory**

Check Migrated boxes for §23 through §34 (all 12).

- [ ] **Step 7: Commit**

```bash
git add pta/distributed-upstream-watch/skills/validation-output-state.md pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "feat: migrate sections 23-34 to skills/validation-output-state.md"
```

---

## Task 12: Create main SKILL.md (navigation only)

**Files:**
- Create: `pta/distributed-upstream-watch/SKILL.md`
- Source: distilled from `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` frontmatter (lines 1-38) + §1-2 essence + cross-cutting conventions from design spec

- [ ] **Step 1: Read source frontmatter and §1-2**

Read `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` lines 1-133.

- [ ] **Step 2: Write main SKILL.md**

Create `pta/distributed-upstream-watch/SKILL.md`:

```markdown
---
name: pta-distributed-upstream-watch
description: Weekly scan of PyTorch distributed PRs merged into main; classify P0-P3, decide PTA action, output weekly report
---

# PTA Distributed Upstream Watch

## 0. Mission

<2-3 sentences distilled from the original file's intro: weekly scan, only track distributed PRs merged into main, output P0-P3 + PTA action. Keep it under 80 words.>

## 1. Required Inputs

<one-line summary; full content in skills/scope-and-discovery.md §1>

- PTA baseline (torch tag/commit)
- scan window (closed-date range)
- torch_npu source access (for grep)
- GitHub API or gh CLI

## 2. Version Model

<one-paragraph summary of trunk-based development, version attribution, baseline drift concept; full content in skills/scope-and-discovery.md §2>

## 3. Execution Flow

The weekly scan runs these 7 stages in order. Each stage loads one sub-skill.

| Step | Sub-skill | Output |
|------|-----------|--------|
| 1 | [skills/scope-and-discovery.md](skills/scope-and-discovery.md) | candidate PR full set |
| 2 | [skills/enrichment-and-dependency.md](skills/enrichment-and-dependency.md) | enriched records + impl/test pairs |
| 3 | [skills/testcase-and-drift.md](skills/testcase-and-drift.md) | testcase classification + drift list |
| 4 | [skills/impact-analysis.md](skills/impact-analysis.md) | PTA impact + PU1 impact + capability matrix |
| 5 | [skills/topic-special-rules.md](skills/topic-special-rules.md) (on-demand, per topic) | topic-specific verdict |
| 6 | [skills/priority-and-action.md](skills/priority-and-action.md) | P0-P3 + action + backport |
| 7 | [skills/validation-output-state.md](skills/validation-output-state.md) | weekly report + persistent state |

## 4. Cross-cutting Conventions

- **NCCL-only four-question check**: lives in `skills/topic-special-rules.md` c10d section. Cross-referenced by `skills/priority-and-action.md` P2 classification.
- **PR change classification (§17 subsection of §27)**: lives in `skills/validation-output-state.md` weekly report format. Uses `reference/path-to-module.md`.
- **Output files**: `.pta_upstream_watch/` directory holds `state.json`, `pr_notes/`, and `report_*.md`. These are runtime data, not skill content.
- **All-English rule**: every file under this skill directory is English. Weekly reports under `.pta_upstream_watch/` stay Chinese.

## 5. Reference Index

- [reference/path-to-module.md](reference/path-to-module.md) — path prefix → module lookup
- [reference/search-queries.md](reference/search-queries.md) — GitHub search query templates
- [reference/pta-action-enum.md](reference/pta-action-enum.md) — PTA action allowed values

## 6. Sub-skill Loading Order

Sequential: steps 1 → 2 → 3 → 4 → 6 → 7. Step 5 (topic-special-rules) loads on demand — only when a PR touches PP / DTensor / FSDP / c10d / stacked-PR territory, and only the relevant section of that file.

## 7. Failure Handling

See `skills/validation-output-state.md` §33. The weekly scan must complete end-to-end without pausing for human confirmation; failures auto-retry per the rules there.
```

Replace `<2-3 sentences...>` and `<one-paragraph...>` placeholders with actual distilled content from the original file's intro and §2.

- [ ] **Step 3: Verify no CJK characters**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/SKILL.md`
Expected: no matches.

- [ ] **Step 4: Verify line count is under 200**

Run: `wc -l pta/distributed-upstream-watch/SKILL.md`
Expected: under 200 lines (target ~150-200). If over, trim the §1/§2 summaries.

- [ ] **Step 5: Verify no procedural rules leaked in**

Run: `grep -n "^# [0-9]" pta/distributed-upstream-watch/SKILL.md`
Expected: only `# 0. Mission`, `# 1. Required Inputs`, ..., `# 7. Failure Handling` — no original §3-34 section headers. If any original section header leaked in, the main file is re-bloating; remove it and point to the sub-skill instead.

- [ ] **Step 6: Commit**

```bash
git add pta/distributed-upstream-watch/SKILL.md
git commit -m "feat: add navigation-only main SKILL.md"
```

---

## Task 13: Rename original file to .legacy.md and update references

**Files:**
- Rename: `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` → `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md`
- Modify: any file in the repo that references the old path

- [ ] **Step 1: Find all references to the old filename**

Run: `grep -rn "PTA_PyTorch_Distributed_Upstream_Watch_SKILL" "D:/Dataall/dev/Ascend/Skills-For-PTA-Efficiency/" --include="*.md" --include="*.json" --include="*.py" 2>/dev/null | grep -v ".legacy.md"`
Expected: a list of files referencing the old name. Capture the list.

- [ ] **Step 2: Rename the file**

```bash
git mv "pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md" "pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md"
```

- [ ] **Step 3: Update each reference found in Step 1**

For each file listed in Step 1 (excluding `.legacy.md` itself), update the reference to point to the new structure:
- References to the skill as a whole → `pta/distributed-upstream-watch/SKILL.md`
- References to a specific section → `pta/distributed-upstream-watch/skills/<corresponding-sub-skill>.md`

Common locations to check:
- `README.md` at repo root (if it lists skills)
- `.claude/settings.json` or `.claude/settings.local.json` (if the skill is referenced)
- Other skill files that cross-reference this one
- Memory files under `C:\Users\chenxingying\.claude\projects\D--Dataall-dev-Ascend-Skills-For-PTA-Efficiency\memory\` (check `pta-upstream-watch-workflow.md` — if it references the old path, update to new path; if it references the procedure not the path, leave alone)

- [ ] **Step 4: Verify no stale references remain**

Run: `grep -rn "PTA_PyTorch_Distributed_Upstream_Watch_SKILL\.md" "D:/Dataall/dev/Ascend/Skills-For-PTA-Efficiency/" --include="*.md" --include="*.json" --include="*.py" 2>/dev/null | grep -v ".legacy.md"`
Expected: no matches (all references updated or the only match is inside `.legacy.md` itself).

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: rename old skill to .legacy.md, update references to new structure"
```

---

## Task 14: Final verification — section coverage, all-English, no stale refs

**Files:**
- Verify: all files under `pta/distributed-upstream-watch/`

- [ ] **Step 1: Verify all 34 sections migrated**

Run: `grep -c "☑" pta/distributed-upstream-watch/SECTION_INVENTORY.md`
Expected: 34 (all boxes checked).

If fewer than 34, identify which sections are missing (look for ☐ rows) and patch the corresponding sub-skill file.

- [ ] **Step 2: Verify no CJK characters anywhere in the new skill**

Run: `grep -rP "[\x{4e00}-\x{9fff}]" pta/distributed-upstream-watch/`
Expected: no matches.

- [ ] **Step 3: Verify main SKILL.md is navigation-only and under 200 lines**

Run: `wc -l pta/distributed-upstream-watch/SKILL.md && grep -c "^# [0-9]" pta/distributed-upstream-watch/SKILL.md`
Expected: line count under 200; section count is 8 (§0-§7 of the main file, none of the original §3-34).

- [ ] **Step 4: Verify all sub-skill files exist**

Run: `ls pta/distributed-upstream-watch/skills/ pta/distributed-upstream-watch/reference/`
Expected:
- skills/: `enrichment-and-dependency.md`, `impact-analysis.md`, `priority-and-action.md`, `scope-and-discovery.md`, `testcase-and-drift.md`, `topic-special-rules.md`, `validation-output-state.md` (7 files)
- reference/: `path-to-module.md`, `pta-action-enum.md`, `search-queries.md` (3 files)

- [ ] **Step 5: Verify four-question check intact**

Run: `grep -l "Did the generic ProcessGroup contract change" pta/distributed-upstream-watch/skills/topic-special-rules.md`
Expected: the file path printed (confirms §16 content migrated intact).

- [ ] **Step 6: Verify §17 PR change classification intact**

Run: `grep -l "PR Change Classification" pta/distributed-upstream-watch/skills/validation-output-state.md`
Expected: the file path printed.

- [ ] **Step 7: Verify no stale references to old path**

Run: `grep -rn "PTA_PyTorch_Distributed_Upstream_Watch_SKILL" "D:/Dataall/dev/Ascend/Skills-For-PTA-Efficiency/" --include="*.md" --include="*.json" --include="*.py" 2>/dev/null | grep -v ".legacy.md"`
Expected: no matches.

- [ ] **Step 8: Commit verification record**

Append a verification summary to `pta/distributed-upstream-watch/SECTION_INVENTORY.md`:

```markdown
---

## Verification (Task 14)

- All 34 sections migrated: YES
- No CJK characters in pta/distributed-upstream-watch/: YES
- Main SKILL.md under 200 lines, navigation-only: YES
- 7 sub-skill files present: YES
- 3 reference files present: YES
- §16 four-question check intact: YES
- §17 PR change classification intact: YES
- No stale references to old path: YES
```

```bash
git add pta/distributed-upstream-watch/SECTION_INVENTORY.md
git commit -m "docs: record final verification of skill restructure"
```

---

## Task 15: Post-migration sanity check (deferred to next weekly scan)

**Files:**
- Verify: `.pta_upstream_watch/report_<next-weekly-date>.md` (produced by the next weekly scan)

This task is **not executed now**. It runs when the next weekly scan happens. Its purpose is to confirm the restructured skill produces an equivalent report before deleting `.legacy.md`.

- [ ] **Step 1: Run the next weekly scan using the new skill structure**

When the next weekly scan is triggered (manually or by schedule), load `pta/distributed-upstream-watch/SKILL.md` and follow its execution flow. Produce `.pta_upstream_watch/report_<date>.md`.

- [ ] **Step 2: Compare report structure to `report_2026-08-14.md`**

Open both reports. Verify the new report has the same section structure (§1 Executive Summary through §17 PR Change Classification, plus Final Weekly Actions). Action enum values, P0-P3 logic, and noise filtering must match.

- [ ] **Step 3: If report structure matches, delete `.legacy.md`**

```bash
git rm "pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md"
git commit -m "chore: remove legacy single-file skill after successful weekly scan"
```

- [ ] **Step 4: If report structure does NOT match, do NOT delete `.legacy.md`**

Investigate the mismatch. The new skill must produce an equivalent report. If a rule was lost during migration, restore it from `.legacy.md` into the appropriate sub-skill file. Re-run the scan. Only delete `.legacy.md` once the report matches.

---

## Self-Review Notes

**Spec coverage check** (against `docs/superpowers/specs/2026-08-17-pta-skill-restructure-design.md`):
- §3 Constraints (no scripts, all-English, runtime data untouched, no behavior change): covered by Task conventions + verification steps.
- §4 Target Directory Structure: covered by Task 1 (dirs) + Tasks 2-4 (reference) + Tasks 5-11 (sub-skills) + Task 12 (main SKILL.md).
- §5 Sub-skill Content Allocation (7 sub-skills, 34 sections): covered by Tasks 5-11, tracked by SECTION_INVENTORY.md.
- §6 Cross-cutting Conventions (four-question check, §17 classification, output files): covered by Task 9 (§16 intact), Task 11 (§17 intact), Task 12 §4 (cross-cutting in main).
- §7 Main SKILL.md Structure (navigation only, <200 lines): covered by Task 12 with explicit line-count check.
- §8 Migration Path (6 steps): mapped to Tasks 1, 5-12, 13, 15.
- §9 Runtime Impact (.pta_upstream_watch untouched, memory unchanged): no task touches those; verified by Task 13 Step 1 grep scope.
- §10 Success Criteria (34 sections, <200 lines, all-English, equivalent report, zero stale refs): covered by Task 14 (sections/English/lines/refs) + Task 15 (equivalent report).

**Type/path consistency check**:
- Sub-skill filenames: `scope-and-discovery`, `enrichment-and-dependency`, `testcase-and-drift`, `impact-analysis`, `topic-special-rules`, `priority-and-action`, `validation-output-state` — used consistently in Tasks 5-11, Task 12 table, Task 14 verification.
- Reference filenames: `path-to-module`, `search-queries`, `pta-action-enum` — used consistently in Tasks 2-4, Task 12 §5, Task 14 verification.
- Cross-references in sub-skills point to `reference/<name>.md` and `skills/<name>.md` — consistent with file paths.

**Placeholder scan**: Tasks 2-4, 12 contain `<verbatim copy...>` and `<2-3 sentences...>` placeholders. These are intentional — they instruct the engineer to copy specific content from the original file by line range, which is more reliable than re-typing 2000 lines of content into the plan. Each placeholder names the exact source line range. This is the correct tradeoff for a content-migration plan (vs. a code-writing plan where placeholders are failures).

**Section count reconciliation**: original file has 34 sections (verified by grep in plan-prep). Spec initially said 28; corrected during spec self-review to 34. Plan covers all 34.
