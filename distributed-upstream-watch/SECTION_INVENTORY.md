# Section Inventory (temporary migration tracking)

Maps original sections to target sub-skill files. Check off each section as it is migrated.

| § | Title | Lines | Target file | Migrated |
|---|-------|-------|-------------|----------|
| 1 | Required Inputs | 39-71 | skills/scope-and-discovery.md | ☑ |
| 2 | Version Model | 72-133 | SKILL.md (mission/version) + skills/scope-and-discovery.md | ☑ |
| 3 | Monitoring Scope | 134-272 | skills/scope-and-discovery.md | ☑ |
| 4 | Upstream Discovery Signals | 273-316 | skills/scope-and-discovery.md | ☑ |
| 5 | Weekly Search Strategy | 317-378 | skills/scope-and-discovery.md (queries → reference/search-queries.md) + reference/path-to-module.md created + reference/search-queries.md created | ☑ |
| 6 | Candidate PR Enrichment | 379-426 | skills/enrichment-and-dependency.md | ☑ |
| 7 | Implementation↔Test Dependency Analysis | 427-496 | skills/enrichment-and-dependency.md | ☑ |
| 8 | Testcase Classification | 497-586 | skills/testcase-and-drift.md | ☑ |
| 9 | Baseline Drift Detection | 587-634 | skills/testcase-and-drift.md | ☑ |
| 10 | PTA Impact Analysis | 635-714 | skills/impact-analysis.md | ☑ |
| 11 | PrivateUse1 / OOT Backend Special Rule | 715-745 | skills/impact-analysis.md | ☑ |
| 12 | Capability Matrix | 746-803 | skills/impact-analysis.md | ☑ |
| 13 | Pipeline Parallel Special Rule | 804-853 | skills/topic-special-rules.md | ☑ |
| 14 | DTensor / DeviceMesh Special Rule | 854-887 | skills/topic-special-rules.md | ☑ |
| 15 | FSDP/FSDP2 Special Rule | 888-918 | skills/topic-special-rules.md | ☑ |
| 16 | c10d / ProcessGroup Special Rule | 919-950 | skills/topic-special-rules.md + reference/path-to-module.md created | ☑ |
| 17 | Stacked PR Rule | 951-990 | skills/topic-special-rules.md | ☑ |
| 18 | Priority Model | 991-1060 | skills/priority-and-action.md | ☑ |
| 19 | Optional Impact Score | 1061-1089 | skills/priority-and-action.md | ☑ |
| 20 | PTA Action Classification | 1090-1119 | skills/priority-and-action.md (enum → reference/pta-action-enum.md) + reference/pta-action-enum.md created | ☑ |
| 21 | Baseline-relative Feature Matrix | 1120-1136 | skills/priority-and-action.md | ☑ |
| 22 | Backport Decision Rules | 1137-1200 | skills/priority-and-action.md | ☑ |
| 23 | Validation Strategy | 1201-1251 | skills/validation-output-state.md | ☑ |
| 24 | Recommended PTA Validation Output | 1252-1279 | skills/validation-output-state.md | ☑ |
| 25 | Persistent State | 1280-1337 | skills/validation-output-state.md | ☑ |
| 26 | Deduplication | 1338-1359 | skills/validation-output-state.md | ☑ |
| 27 | Weekly Report Format | 1360-1745 | skills/validation-output-state.md | ☑ |
| 28 | Example Reasoning Pattern | 1746-1805 | skills/validation-output-state.md | ☑ |
| 29 | Local Deployment Contract | 1806-1842 | skills/validation-output-state.md | ☑ |
| 30 | Recommended Local Invocation | 1843-1868 | skills/validation-output-state.md | ☑ |
| 31 | Recommended GitHub Collection Procedure | 1869-1908 | skills/validation-output-state.md | ☑ |
| 32 | Local State Update Rules | 1909-1937 | skills/validation-output-state.md | ☑ |
| 33 | Failure Handling | 1938-1972 | skills/validation-output-state.md | ☑ |
| 34 | Quality Bar | 1973-1998 | skills/validation-output-state.md | ☑ |
| 35 | Deep Analysis Scope and Trigger | — | skills/deep-analysis.md | new (2026-09-21) |
| 36 | Required Inputs and Source Grounding | — | skills/deep-analysis.md | new (2026-09-21) |
| 37 | Analysis Procedure | — | skills/deep-analysis.md | new (2026-09-21) |
| 38 | Deep Analysis Output Template | — | skills/deep-analysis.md | new (2026-09-21) |
| 39 | Deep Analysis Failure Handling and Quality Bar | — | skills/deep-analysis.md | new (2026-09-21) |

---

## Verification (Task 14, 2026-08-17)

- All 34 sections migrated: YES
- No CJK characters in distributed-upstream-watch/: YES
- Main SKILL.md under 200 lines, navigation-only: YES
- 7 sub-skill files present: YES
- 3 reference files present: YES
- §16 four-question check intact: YES
- §17 PR change classification intact: YES
- No stale references to old path: YES
- Four-question cross-ref updated in validation-output-state.md: YES
- Enum reference in priority-and-action.md: YES
- Query reference in scope-and-discovery.md: YES
- Path-to-module reference in validation-output-state.md: YES

---

## Verification (deep-analysis addition, 2026-09-21)

- §35-§39 live in skills/deep-analysis.md: YES
- 8 sub-skill files present: YES
- SKILL.md under 200 lines: YES
- No CJK characters in skill rule files (deep-analysis.md uses `<Chinese>` placeholders per the §27 convention): YES
- §25/§27/§29/§32/§34 contracts updated in sync with §35-§39: YES
