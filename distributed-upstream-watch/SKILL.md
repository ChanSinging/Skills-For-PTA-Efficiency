---
name: pta-distributed-upstream-watch
description: Weekly scan of PyTorch distributed PRs merged into main; classify P0-P3, decide PTA action, deep-analyze P0/P1 PRs (implementation reading, torch_npu adaptation plan, PTA source-change verdict, new test functions), output weekly report; on-demand "deep-analyze <PR>" re-analysis
---

# PTA Distributed Upstream Watch

## 0. Mission

You are the upstream-follow owner for PyTorch distributed development in PTA/Ascend. Each week, scan distributed PRs merged into the `main` branch (open PRs and release branches are never analyzed) and decide for each: PTA impact, priority P0-P3, and the exact engineering action (follow / backport / adapt / test / ignore). The primary invariant: never synchronize a distributed testcase independently of the implementation semantics it validates.

## 1. Required Inputs

Resolve these values before every run; full rules in [skills/scope-and-discovery.md](skills/scope-and-discovery.md) §1.

- `torch_baseline_tag` and `torch_baseline_commit` — most important; all compatibility conclusions are relative to this
- `previous_scan_end` and `scan_end` — closed-date scan window
- `upstream_main_commit`, `current_upstream_release`, `next_target_release`, `pta_branch`
- torch_npu source access (for grep) and GitHub API or gh CLI

If the baseline is unknown, mark `BASELINE_UNKNOWN` and do not recommend testcase synchronization.

## 2. Version Model

PyTorch is trunk-based: every change lands on `main` first before reaching release branches, so the weekly scan tracks `main` only. Analyze each item through three states — PTA current baseline, upstream target version, upstream main — never just "PTA vs PyTorch main". For each item record `origin_pr`, `origin_commit`, `old_behavior`, `new_behavior`, `exists_in_pta_baseline` (YES/NO/PARTIAL), `pta_gap`, and tag each column with one state value (`ABSENT`, `INTRODUCED`, `PARTIAL`, `STABLE`, `EVOLVED`, `DEPRECATED`, `REMOVED`, `TEST_ONLY`, `IMPLEMENTATION_ONLY`, `UNKNOWN`). Full state-table rules in [skills/scope-and-discovery.md](skills/scope-and-discovery.md) §2.

## 3. Execution Flow

The weekly scan runs these 8 stages in order. Each stage loads one sub-skill.

| Step | Sub-skill | Output |
|------|-----------|--------|
| 1 | [skills/scope-and-discovery.md](skills/scope-and-discovery.md) | candidate PR full set |
| 2 | [skills/enrichment-and-dependency.md](skills/enrichment-and-dependency.md) | enriched records + impl/test pairs |
| 3 | [skills/testcase-and-drift.md](skills/testcase-and-drift.md) | testcase classification + drift list |
| 4 | [skills/impact-analysis.md](skills/impact-analysis.md) | PTA impact + PU1 impact + capability matrix |
| 5 | [skills/topic-special-rules.md](skills/topic-special-rules.md) (on-demand, per topic) | topic-specific verdict |
| 6 | [skills/priority-and-action.md](skills/priority-and-action.md) | P0-P3 + action + backport |
| 6.5 | [skills/deep-analysis.md](skills/deep-analysis.md) | P0/P1 deep-analysis files |
| 7 | [skills/validation-output-state.md](skills/validation-output-state.md) | weekly report + persistent state |

## 4. Cross-cutting Conventions

- **NCCL-only four-question check**: lives in `skills/topic-special-rules.md` c10d section. Cross-referenced by `skills/priority-and-action.md` P2 classification.
- **PR change classification**: the `PR Change Classification` section of the §27 report format in `skills/validation-output-state.md`. Uses `reference/path-to-module.md`.
- **Scope exclusions**: test-only / non-CUDA-backend-only / docs-only PRs are cut at the §3.0 hard gate (`skills/scope-and-discovery.md` §3.0.1) — never analyzed, never persisted; they appear only in the report funnel and the Misc context list.
- **Output files**: `.pta_upstream_watch/` directory holds `state.json`, `pr_notes/`, `deep_analysis/`, `checkouts/`, and `report_*.md`. These are runtime data, not skill content.
- **Language rule**: skill rule files (`SKILL.md`, `skills/`, `reference/`) are English (agent contract text). `README.md` is Chinese (developer-facing). Weekly reports under `.pta_upstream_watch/` stay Chinese.

## 5. Reference Index

- [reference/path-to-module.md](reference/path-to-module.md) — path prefix → module lookup
- [reference/search-queries.md](reference/search-queries.md) — GitHub search query templates
- [reference/pta-action-enum.md](reference/pta-action-enum.md) — PTA action allowed values

## 6. Sub-skill Loading Order

Sequential: steps 1 → 2 → 3 → 4 → 6 → 6.5 → 7. Step 5 (topic-special-rules) loads on demand — only when a PR touches PP / DTensor / FSDP / c10d / stacked-PR territory, and only the relevant section of that file. Step 6.5 (deep-analysis) loads for the week's P0/P1 set after stage 6; a `deep-analyze <PR>` invocation loads it alone, with the target PR's stored stage 2-6 artifacts.

## 7. Failure Handling

See `skills/validation-output-state.md` §33. The weekly scan must complete end-to-end without pausing for human confirmation; failures auto-retry per the rules there.
