---
name: search-queries
description: GitHub search query templates and path-gate procedure for weekly distributed PR scan
---

# Weekly Search Query Templates

Used by `skills/scope-and-discovery.md` §5.1. The scan follows a 4-stage procedure: enumerate → fetch files → apply path gate → verify merge.

## Stage A — Enumeration query

Single query, no keyword filter (keyword filtering introduces false positives and false negatives — see §3.0 hard gate rationale):

```text
repo:pytorch/pytorch is:pr closed:<start>..<end> base:main
```

Use `closed:` not `merged:` — the `merged_at` field is unreliable in some API environments. Merge status is verified in Stage D.

Paginate at `per_page=100` until exhausted. Typical weekly volume: 50-200 PRs.

## Stage B — Fetch files (per PR)

For every PR from Stage A:

```text
GET /repos/pytorch/pytorch/pulls/{num}/files?per_page=100&page={n}
```

Paginate until a page returns fewer than 100 items. Collect `filename` for each file.

## Stage C — Hard path gate

A PR passes the gate iff at least one changed file starts with one of these prefixes (or equals the exact file path):

```text
torch/distributed/
torch/csrc/distributed/
test/distributed/
torch/testing/_internal/common_distributed.py
torch/testing/_internal/common_fsdp.py
torch/testing/_internal/distributed/
```

Discard all other PRs — they are not distributed PRs, regardless of labels or title keywords.

## Stage D — Merge verification

For each path-gate-passed PR:

```text
GET /repos/pytorch/pytorch/pulls/{num}
  → merge_commit_sha must be non-null
GET /repos/pytorch/pytorch/commits/{merge_commit_sha}
  → commit must exist in pytorch main
```

If `merge_commit_sha` is null, the PR was closed-without-merge — exclude from report, state.json, and pr_notes.

## Why not `path:` qualifier?

GitHub's issues/PRs search API does NOT support the `path:` qualifier (it returns 0 results for any path query). The `path:` qualifier only works on the code-search endpoint (`/search/code`), which searches file contents, not PR membership. Therefore the path gate MUST be applied post-hoc in Stage C after fetching each PR's files.

## Why not keyword/label search?

The department's `pytorch-pr-analysis` skill uses keyword + label search because it scans all PyTorch PRs. This skill is distributed-only; keyword/label search produces both:

- **False positives**: PRs labeled `module: tests/distributed` whose changed files are entirely in `torch/_dynamo/`, `test/inductor/`, `test/profiler/`, `.ci/` etc. (e.g. #192195 dynamo, #191312 inductor symm_mem registry, #185617 profiler, #191304 CI config).
- **False negatives**: mechanical C++ refactors (clang-tidy, C++20 operator!=, std::in_range) that touch distributed files incidentally without any distributed keyword in the title (e.g. #179400, #179436, #184795).

Path-gate membership is the only reliable criterion.

## Window strategy

Use an overlapping search window.

Default:

```text
previous successful scan end - 1 day
through
current scan end
```

If previous state is unavailable:

```text
last 14 days
```

## Statistics criterion

Membership in this week's statistics requires ALL of:

```text
1. closed date within scan window
2. base:main
3. ≥1 changed file under §3.0 path prefixes (Stage C)
4. merge_commit_sha non-null and commit exists in pytorch main (Stage D)
```

Noise items (PRs that pass the gate but are mechanical refactors with no distributed semantic change) are listed in the Noise Filtered section but still count toward the total.

Track merged PRs only. Do not collect, analyze, or report open PRs — no priority exception, no "high-value open PR" carve-out. The weekly scan covers an open PR when it merges.
