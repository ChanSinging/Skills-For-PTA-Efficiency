# PTA Distributed Upstream Watch Skill Restructure Design

**Date**: 2026-08-17
**Author**: brainstorming session
**Status**: design (pending user review)

## 1. Goal

Restructure the single-file skill `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` (~2000 lines, 34 sections) into a multi-file skill directory modeled on the department's `pytorch-pr-analysis` layout (SKILL.md + sub-skills + reference), while preserving the skill's nature as a **rule book** (no pipeline scripts, AI stays the primary analyst).

## 2. Constraints

- **No scripts**: skill stays a procedural rule book; AI does the weekly scan analysis in-conversation; GitHub API called via curl inside the session, not via wrapper scripts.
- **All-English**: every file under `pta/*.md` must be English (per memory `feedback-skill-files-english.md`); weekly reports under `.pta_upstream_watch/report_*.md` stay Chinese.
- **Runtime data untouched**: `.pta_upstream_watch/` (state.json, pr_notes/, report_*.md) is data, not skill — stays in place, no migration.
- **No behavior change**: the restructured skill must produce the same weekly report the current single file produces. Restructure is purely organizational.

## 3. Non-goals

- Not adding pipeline scripts (fetch_prs.py, merge_analysis.py, etc.).
- Not introducing step gates / exit-code enforcement like the department skill.
- Not changing the P0–P3 priority model or PTA action enum.
- Not migrating runtime data.
- Not adding `.env`, `run_daily/`, or `community-pr-test-tracking/` — those belong to the department skill's pipeline nature, not this rule book.

## 4. Target Directory Structure

During the migration window (steps 1-5), both old and new coexist:

```
pta/
├── distributed-upstream-watch/
│   ├── SKILL.md                              # main entry: mission, version model, execution flow, sub-skill index
│   ├── skills/
│   │   ├── scope-and-discovery.md            # §1-5: mission/version/scope/signals/search
│   │   ├── enrichment-and-dependency.md      # §6-7: PR enrichment, Steps A-F
│   │   ├── testcase-and-drift.md             # §8-9: testcase classification, baseline drift
│   │   ├── impact-analysis.md                # §10-12: PTA impact, PrivateUse1, capability matrix
│   │   ├── topic-special-rules.md            # §13-17: PP/DTensor/FSDP/c10d/stacked PR
│   │   ├── priority-and-action.md            # §18-22: priority model, Impact Score, action, matrix, backport
│   │   └── validation-output-state.md        # §23-34: validation, output, state, dedup, report format, example, deployment contract, local invocation, GitHub collection, state update, failure handling, quality bar
│   └── reference/
│       ├── path-to-module.md                 # path prefix → module lookup (table)
│       ├── search-queries.md                 # GitHub search query templates (from §5)
│       └── pta-action-enum.md                # PTA action allowed values (from §20)
└── PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md   # renamed from old single-file, kept one weekly-scan cycle for fallback
```

After step 6 (next weekly scan runs clean), `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md` is deleted; final state keeps only `pta/distributed-upstream-watch/`.

## 5. Sub-skill Content Allocation

Each sub-skill covers one stage, has explicit input/output, and is loaded in order.

| Sub-skill | Original sections | Input | Output | Key content |
|-----------|-------------------|-------|--------|-------------|
| scope-and-discovery | §1-5 | scan window, baseline | candidate PR full set | monitoring scope (c10d/PP/FSDP/DTensor/test infra), high-priority topics, GitHub label usage, search query reference, noise-filter statistics criterion |
| enrichment-and-dependency | §6-7 | candidate PR list | enriched records + impl/test pairs | PR enrichment fields, Steps A-F (decode assertion → locate test → locate semantic → check PTA baseline → check adaptation → classify) |
| testcase-and-drift | §8-9 | enriched records | testcase classification + drift list | 8 testcase classes (BASELINE/FEATURE/BACKEND_ENABLEMENT/...), drift detection rules |
| impact-analysis | §10-12 | enriched records + classification | PTA impact assessment + PU1 impact + capability matrix entries | semantic/backend-adaptation/test-exposure/compatibility impact, PrivateUse1/OOT rule, capability matrix filling rules |
| topic-special-rules | §13-17 | PR topic label | topic-specific verdict | 5 special-rule chapters — loaded on demand: PP PR loads only PP section; this is the context-saving mechanism |
| priority-and-action | §18-22 | all upstream analysis results | P0-P3 + action label + backport decision | P0/P1/P2/P3 condition lists, Impact Score formula and mapping, PTA Action enum, feature matrix, backport decision matrix |
| validation-output-state | §23-34 | all analysis results | weekly report, pr_notes, state.json, run contract, quality bar | 4-layer validation (Layer 1-4), PTA validation output, persistent-state contract, dedup rules, weekly report format (incl. §17 PR change classification), reasoning example, local deployment contract, recommended local invocation, recommended GitHub collection procedure, local state update rules, failure handling, quality bar |

### Loading order

`scope-and-discovery` → `enrichment-and-dependency` → `testcase-and-drift` → `impact-analysis` → (topic-special-rules on-demand) → `priority-and-action` → `validation-output-state`

## 6. Cross-cutting Conventions (in main SKILL.md, not duplicated in sub-skills)

- **NCCL-only four-question check** (original §16): the four questions stay in `topic-special-rules.md` c10d section; `priority-and-action.md` P2判定 cross-references instead of repeating.
- **§17 PR change classification**: stays in `validation-output-state.md` weekly report format section (including the note "classification marks what the PR changed, NOT PTA relevance; CUDA/NCCL-specific implementation files marked native code are still observe-only — apply the §16 four-question check").
- **Output files**: `.pta_upstream_watch/` (state.json, pr_notes/, report_*.md) — described in main SKILL.md, not in each sub-skill.

## 7. Main SKILL.md Structure (target ~150-200 lines, navigation only, no rules)

```
---
name: pta-distributed-upstream-watch
description: Weekly scan of PyTorch distributed PRs merged into main; classify P0-P3, decide PTA action, output weekly report
---

# PTA Distributed Upstream Watch

## 0. Mission
(2-3 sentences: weekly scan, only track distributed PRs merged into main, output P0-P3 + PTA action)

## 1. Required Inputs
(baseline, scan window, torch_npu source access)

## 2. Version Model
(trunk-based development, version attribution, baseline drift concept)

## 3. Execution Flow
(7-step table, each step points to a sub-skill)
| Step | Sub-skill | Output |
|------|-----------|--------|
| 1 | skills/scope-and-discovery.md | candidate PR list |
| 2 | skills/enrichment-and-dependency.md | enriched PR + impl/test pairs |
| 3 | skills/testcase-and-drift.md | classification + drift list |
| 4 | skills/impact-analysis.md | impact assessment |
| 5 | skills/topic-special-rules.md (on-demand) | topic-specific verdict |
| 6 | skills/priority-and-action.md | P0-P3 + action + backport |
| 7 | skills/validation-output-state.md | weekly report + state |

## 4. Cross-cutting Conventions
- NCCL-only four-question check: see c10d section in skills/topic-special-rules.md
- PR change classification (§17): see skills/validation-output-state.md
- Output files: .pta_upstream_watch/ (state.json, pr_notes/, report_*.md)

## 5. Reference Index
- reference/path-to-module.md — path prefix → module lookup
- reference/search-queries.md — GitHub search query templates
- reference/pta-action-enum.md — PTA action allowed values

## 6. Sub-skill Loading Order
(sequential 1→7; sub-skill 5 triggered by topic)
```

**Discipline**: main SKILL.md does **not** contain rules — only "when to read which sub-skill". Rules live in sub-skills. This prevents the main file from re-bloating to 1900 lines.

## 8. Migration Path (6 steps; weekly scan unaffected)

| Step | Action | Risk | Mitigation |
|------|--------|------|------------|
| 1 | Create `pta/distributed-upstream-watch/` with `skills/` and `reference/` subdirs | none | — |
| 2 | Write 7 sub-skill files per §5 allocation (content from original 28 sections, all English) | section boundary misalignment | after each file, grep to confirm no section omitted |
| 3 | Write 3 reference files (extracted from original §5 query templates, §16 path mapping, §20 action enum) | original section left empty after extraction | reference is lookup-only; original section replaced with "see reference/" |
| 4 | Write main SKILL.md (navigation only) | accidentally re-inlining rules | strict adherence to §7 template; no section exceeds template length |
| 5 | Rename old file `PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` → `.legacy.md` | broken references | one-shot grep of `PTA_PyTorch_Distributed_Upstream_Watch_SKILL` across repo, update to new path |
| 6 | After next weekly scan runs clean, delete `.legacy.md` | — | keep one full weekly-scan cycle for fallback |

## 9. Runtime Impact

- `.pta_upstream_watch/` data directory (state.json, pr_notes/, report_*.md) untouched.
- Existing memory (`pta-upstream-watch-workflow`, `skill-files-all-english`, `feedback-skill-files-english`) requires no update — workflow memory records procedure, not file paths.
- The §17 PR change classification added in the prior turn migrates to `validation-output-state.md` weekly report format section.
- The "classification marks what the PR changed, NOT PTA relevance" note added in the prior turn migrates with §17.

## 10. Success Criteria

- All 34 original sections accounted for in exactly one sub-skill (verified by grep mapping table; §29-34 land in `validation-output-state.md` alongside §23-28).
- Main SKILL.md under 200 lines and contains no procedural rules.
- Every file under `pta/distributed-upstream-watch/` is English (verified by grep for CJK characters).
- Next weekly scan produces a report byte-equivalent in structure to `report_2026-08-14.md` (same sections, same action enum, same P0-P3 logic).
- Old single-file path grep returns zero references after rename (except inside `.legacy.md` itself).

## 11. Open Questions

None. All three core forks (depth, split strategy, directory location) resolved during brainstorming:
- depth: pure rule-book split, no scripts
- split: by-stage, 7 sub-skills
- location: `pta/distributed-upstream-watch/`
