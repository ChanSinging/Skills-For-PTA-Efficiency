# pta-distributed-upstream-watch

Weekly scan of PyTorch distributed PRs merged into `main`; classify P0–P3, decide PTA action, output a weekly report. Rule-book skill (no pipeline scripts) — AI is the primary analyst.

## Directory Structure

```
distributed-upstream-watch/
├── SKILL.md                              # main entry: mission, version model, execution flow, sub-skill index
├── README.md                             # this file
├── skills/
│   ├── scope-and-discovery.md            # stage 1: monitoring scope, upstream signals, candidate PR discovery (§1-5)
│   ├── enrichment-and-dependency.md      # stage 2: PR enrichment, implementation↔test Steps A-F (§6-7)
│   ├── testcase-and-drift.md             # stage 3: testcase classification (8 classes) + baseline drift (§8-9)
│   ├── impact-analysis.md                # stage 4: PTA impact, PrivateUse1/OOT, capability matrix (§10-12)
│   ├── topic-special-rules.md            # stage 5 (on-demand): PP / DTensor / FSDP / c10d / stacked PR (§13-17)
│   ├── priority-and-action.md            # stage 6: P0-P3 priority, Impact Score, action, backport (§18-22)
│   └── validation-output-state.md        # stage 7: validation, output, state, dedup, report format, deployment, quality bar (§23-34)
└── reference/
    ├── path-to-module.md                 # path prefix → module lookup (used by §17 PR change classification)
    ├── search-queries.md                 # GitHub search query templates (extracted from §5)
    └── pta-action-enum.md                # PTA action allowed values (extracted from §20)
```

The old single-file skill `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` is kept as `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md` for one weekly-scan cycle, then deleted.

## How This Skill Differs From the Department's `pytorch-pr-analysis`

| Aspect | This skill | Department `pytorch-pr-analysis` |
|--------|-----------|----------------------------------|
| Scope | Distributed PRs only | All PyTorch PRs |
| Nature | Rule book (AI-driven) | Pipeline (script-gated, Step 0→6) |
| Output | Markdown weekly report + persistent state | Excel + Feishu docs |
| Priority model | P0 / P1 / P2 / P3 + Impact Score | impact_tag L0-L4 + H/M/L |
| Scripts | None | `fetch_prs.py`, `merge_analysis.py`, `generate_excel.py`, etc. |
| Frequency | Weekly | Configurable (daily supported) |

This skill focuses on distributed-specific contract analysis (ProcessGroup, c10d, FSDP, DTensor, PP) and the P0–P3 priority model the department skill does not provide.

## Quick Start

### 1. Install the Skill

Place this directory where Claude Code can discover it, or reference it directly:

```
distributed-upstream-watch/SKILL.md
```

### 2. Configure GitHub Access

A `GITHUB_TOKEN` environment variable (or `.claude/settings.local.json` permission rule) is required for the weekly scan to fetch PRs and files via the GitHub API. See `reference/search-queries.md` for the query templates used.

### 3. Run the Weekly Scan

Open Claude Code in the repo root and invoke the skill with the scan window:

```
/distributed-upstream-watch for the week of 2026-08-06 ~ 2026-08-14
```

Claude loads `SKILL.md`, then walks the 7 stage sub-skills in order. The output lands under `.pta_upstream_watch/`.

## Execution Flow

| Step | Sub-skill | Output |
|------|-----------|--------|
| 1 | `skills/scope-and-discovery.md` | candidate PR full set |
| 2 | `skills/enrichment-and-dependency.md` | enriched records + impl/test pairs |
| 3 | `skills/testcase-and-drift.md` | testcase classification + drift list |
| 4 | `skills/impact-analysis.md` | PTA impact + PU1 impact + capability matrix |
| 5 | `skills/topic-special-rules.md` (on-demand, per topic) | topic-specific verdict |
| 6 | `skills/priority-and-action.md` | P0-P3 + action + backport |
| 7 | `skills/validation-output-state.md` | weekly report + persistent state |

Step 5 loads **on demand** — only when a PR touches PP / DTensor / FSDP / c10d / stacked-PR territory, and only the relevant section of that file.

## Output Files

All runtime data lives under `.pta_upstream_watch/` (not inside the skill directory — that is skill content; this is data).

| File | Description |
|------|-------------|
| `.pta_upstream_watch/state.json` | Persistent state: `seen_prs`, `watchlist`, baseline info |
| `.pta_upstream_watch/pr_notes/{pr_number}.md` | Per-PR enrichment notes (files, body excerpt, design notes) |
| `.pta_upstream_watch/report_{YYYY-MM-DD}.md` | Weekly report (Chinese, per user preference) |

## Key Concepts

### P0–P3 Priority Model

| Priority | Meaning | Action |
|----------|---------|--------|
| **P0** | Breaks PTA build/import/runtime, changes ProcessGroup contract, changes distributed correctness, release blocker | Owner + adaptation decision in current weekly cycle |
| **P1** | New PP/FSDP2/DTensor feature, significant test expansion, device-agnostic test infrastructure | Current release planning |
| **P2** | Performance optimization, NCCL-specific feature, diagnostics, edge-case correctness | Selective backport / evaluation |
| **P3** | Docs, formatting, non-functional cleanup, backend-specific optimization | Observe |

See `skills/priority-and-action.md` for the full condition lists and the optional Impact Score formula.

### NCCL-only Four-Question Check

For PRs that look NCCL-only, apply four questions before promoting above P2:

1. Did the generic ProcessGroup contract change?
2. Did generic tests change?
3. Did Python API change?
4. Did backend capability expectations change?

All four "no" → observe-only. Any "yes" → HCCL may need to follow. Lives in `skills/topic-special-rules.md` c10d section.

### PTA Master Test-File Gap Check (Stage 2.5, report §7.5)

For every PR listed in the weekly report, the scan checks whether its test-scope changed files (`test/`, `torch/testing/_internal/`) exist at the same path in the PTA fork master branch (Ascend/pytorch master, via the GitHub contents API). A missing file marks the PR `PTA_MASTER_TEST_GAP` (report §7.5 + row markers): the PR needs developer manual review, and must be human-reviewed again before the report is imported into pta-adapt-agent — the agent holds such tasks out of its execution queue until a human releases them at the plan review (pta-adapt-agent/skills/task-planning.md §2.6). Failed checks are fail-safe: treated as a gap.

### PR Change Classification (§17 of Weekly Report)

Every PR named in the weekly report gets a row in the change classification table, classifying by what changed (native code / test cases / both / docs-only) and which module. The classification marks **what changed**, not PTA relevance — CUDA/NCCL implementation files marked "native code" are still observe-only pending the four-question check. Uses `reference/path-to-module.md`.

## Cross-cutting Conventions

- **NCCL-only four-question check**: lives in `skills/topic-special-rules.md` c10d section; cross-referenced by `skills/priority-and-action.md` and `skills/validation-output-state.md`.
- **PR change classification**: lives in `skills/validation-output-state.md` weekly report format; uses `reference/path-to-module.md`.
- **PTA action enum**: lives in `reference/pta-action-enum.md`; consumed by `skills/priority-and-action.md`.
- **All-English rule**: every file under this skill directory is English. Weekly reports under `.pta_upstream_watch/` stay Chinese.

## Migration History

Restructured on 2026-08-17 from a 1998-line single-file skill (`pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md`, 34 sections) into the current multi-file form. Design spec: `docs/superpowers/specs/2026-08-17-pta-skill-restructure-design.md`. Implementation plan: `docs/superpowers/plans/2026-08-17-pta-skill-restructure.md`.

The legacy single file is retained as `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md` and will be deleted after the next weekly scan confirms the restructured skill produces an equivalent report.
