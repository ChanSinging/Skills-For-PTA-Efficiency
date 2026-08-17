---
name: search-queries
description: GitHub search query templates for weekly distributed PR scan
---

# Weekly Search Query Templates

Used by `skills/scope-and-discovery.md`. Queries run against `repo:pytorch/pytorch is:pr is:merged merged:>={<DATE>} base:main`.

## Topic queries

```text
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main label:"oncall: distributed"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main label:"oncall: distributed infra"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main label:"module: c10d"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main label:"module: dtensor"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main label:"module: fsdp"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main label:"module: pipelining"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main (ProcessGroup OR c10d OR FSDP OR DTensor OR pipelining OR DeviceMesh OR PrivateUse1 OR distributed)
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "ProcessGroup"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "pipeline parallel"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "FSDP2"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "fully_shard"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "DTensor"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "DeviceMesh"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "PrivateUse1"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "out-of-tree backend"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "test/distributed"
repo:pytorch/pytorch is:pr is:merged merged:>=<DATE> base:main "batch_isend_irecv"
```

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

Statistics criterion: all distributed-related PRs with merged date within the scan window and base main — capture the full set first, then classify by priority and noise rules. Do not truncate by label or count.

Track merged PRs only. Do not collect, analyze, or report open PRs — no priority exception, no "high-value open PR" carve-out. The weekly scan covers an open PR when it merges.

Search only:

```text
merged PRs
```

Membership in this week's statistics is decided by the `merged:` date, not the updated/created date.

Run independent search families.

All merged queries must include `base:main` to exclude release-branch merges; for every hit, re-check the merged date and base branch to keep the statistics criterion consistent.

## Noise filter (pre-classification)

Procedural noise-filter rules live in `skills/scope-and-discovery.md` body.
