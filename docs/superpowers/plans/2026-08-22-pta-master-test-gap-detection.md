# PTA Master Test-File Gap Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect, in the weekly `distributed-upstream-watch` scan, PRs whose test-scope files are missing from Ascend/pytorch master; mark them in the report (`PTA_MASTER_TEST_GAP`, §7.5) for human review; hold them out of the `pta-adapt-agent` execution queue until a human releases them at plan review.

**Architecture:** Rule-book edits only (no new tools). Watch side: a Stage 2.5 existence check via the GitHub contents API, gap fields persisted in `.pta_upstream_watch/state.json` `seen_prs`, a new report §7.5 + row markers. Agent side: an S1 hold rule in `task-planning.md` (held plan section, release at the existing dry-run plan-approval point) and an S6 held-row marker in `output-and-report.md`. Verification is a real-data drill against report_2026-08-16 + retrofit of that report and the pending plan.

**Tech Stack:** Markdown rule files (English-only convention), GitHub REST API (curl), Git Bash on Windows (scan machine).

**Spec:** `docs/superpowers/specs/2026-08-22-pta-master-test-gap-detection-design.md`

**Note on TDD:** the artifacts are agent rule books, not executable code — the pta-adapt-agent tool suite is unchanged. "Tests" here are: the all-English (no-CJK) check, grep anchor verification after each edit, and the end-to-end real-data drill (Tasks 7-9).

---

### Task 1: Watch stage 2.5 — gap check rules (enrichment-and-dependency.md)

**Files:**
- Modify: `distributed-upstream-watch/skills/enrichment-and-dependency.md`

- [ ] **Step 1: Add the Stage 2.5 section**

In the "## Sections covered" list, after the line `- §6 Candidate PR Enrichment`, insert:

```markdown
- §6.5 PTA Master Test-File Gap Check (Stage 2.5)
```

After the end of section 6 (the code block ending with `hardware_assumption` and the following `---`), i.e. immediately before `# 7. Mandatory Implementation ↔ Test Dependency Analysis`, insert:

```markdown
# 6.5. PTA Master Test-File Gap Check (Stage 2.5)

Runs at the end of stage 2 for every PR that will appear in this week's report: newly analyzed PRs, legacy PRs re-commanded by the report's §16, and gap-filled PRs (§6 deep-dive / §14 / §17 of the report). PRs not listed in the report are not checked.

Scope: every changed file of the PR whose path starts with `test/` or `torch/testing/_internal/` — all change types (added / modified / removed: a removed file missing from PTA master breaks the delete patch just the same). Files outside these prefixes are not checked.

For each in-scope path, check existence at the same path in the PTA fork master branch (Ascend/pytorch):

```bash
curl -s -o /dev/null -w "%{http_code}" \
  -H "Authorization: Bearer $GITHUB_TOKEN" \
  "https://api.github.com/repos/Ascend/pytorch/contents/<path>?ref=master"
```

- `200` → present; no gap.
- `404` → missing: append the path to the PR's `test_file_gap` list.
- any other status (403 rate limit, 5xx, network error) → append the path to `test_file_gap` AND set `test_file_gap_unknown: true` — fail-safe: an unverifiable file is treated as a gap; never silently pass.

Deduplicate: one API check per distinct path per scan (cache the result; several PRs touching the same test file check it once).

PRs with no in-scope files get no check and no fields. Observe/NO_ACTION PRs are checked too (they appear in §17); the marker is informational for them because they never enter the adapt agent's execution queue.

Outputs:

- `state.json` `seen_prs.<pr>.test_file_gap` (array of missing paths) and `seen_prs.<pr>.test_file_gap_unknown` (true when any check failed); omit both when there is no gap. Re-check and overwrite both fields every week the PR is listed again in the report (PTA master advances; a gap can close or open).
- The report's §7.5 section and the `PTA_MASTER_TEST_GAP` row markers (rendering rules in [skills/validation-output-state.md](validation-output-state.md) §27).

---
```

- [ ] **Step 2: Verify anchors and language**

Run:
```bash
grep -n "6.5. PTA Master Test-File Gap" distributed-upstream-watch/skills/enrichment-and-dependency.md
grep -c "§6.5 PTA Master" distributed-upstream-watch/skills/enrichment-and-dependency.md
python -c "t=open('distributed-upstream-watch/skills/enrichment-and-dependency.md',encoding='utf-8').read(); print('CJK:', sum(1 for c in t if '一'<=c<='鿿'))"
```
Expected: the section heading found once; the Sections-covered line found once; `CJK: 0`.

- [ ] **Step 3: Commit**

```bash
git add distributed-upstream-watch/skills/enrichment-and-dependency.md
git commit -m "feat(watch): stage 2.5 PTA master test-file gap check rules"
```

---

### Task 2: Watch report format + state schema (validation-output-state.md)

**Files:**
- Modify: `distributed-upstream-watch/skills/validation-output-state.md`

- [ ] **Step 1: Extend §25 state schema**

In §25 Persistent State, in the "For every tracked PR retain:" code block, after the line `last_reported_at`, insert:

```text
test_file_gap          (list of test-scope files missing from PTA master; Stage 2.5)
test_file_gap_unknown  (true when an existence check failed - fail-safe: treated as a gap)
```

- [ ] **Step 2: Add Exec Summary bullet**

In §27 → "## 1. Executive Summary" → the "Include:" code block, after `top engineering action`, insert:

```text
PTA master test-file gap count (PRs whose test files are missing from the PTA fork master, section 7.5)
```

- [ ] **Step 3: Insert §7.5 report section definition**

Immediately before `## 8. Baseline Drift Detection`, insert:

```markdown
## 7.5. PTA Master Test-File Gap (human review required)

Mandatory. Lists every PR of this week's report whose test-scope files (paths under `test/` or `torch/testing/_internal/`) are missing from the PTA fork master branch (Ascend/pytorch master). Source: the Stage 2.5 gap check ([skills/enrichment-and-dependency.md](enrichment-and-dependency.md) §6.5).

| PR | Missing test files | In §16 actions | Check unknown |
|---|---|---|---|
| #<num> | <missing paths, or `UNKNOWN (<path>)`> | yes / no | yes / no |

Rules:

- One row per PR with a non-empty `test_file_gap` (or `test_file_gap_unknown`).
- `Missing test files` — the path list from `seen_prs.<pr>.test_file_gap`; a path whose check failed renders as `UNKNOWN (<path>)`.
- Every affected row elsewhere in this report (§5 Important PR Lifecycle, §7 Dependency Watch, §14 Do-not-sync, §16 Final Weekly Actions, §17 PR Change Classification) carries the marker token `PTA_MASTER_TEST_GAP` appended to the row's text (a dedicated column is not required).
- A §16 action item for a gap PR MUST contain the token `PTA_MASTER_TEST_GAP` in the item text — the adapt agent's S1 keys on it (pta-adapt-agent/skills/task-planning.md §2.6).
- Close the section with a statement in the report language conveying exactly: the listed PRs' test files are missing from PTA master, automated adaptation is at risk and needs developer manual review, and before this report is imported into pta-adapt-agent the gap rows must be human-reviewed again to decide the handling (whole-file backport / defer to baseline upgrade / manual work).

If no PR has a gap:

```text
No PTA master test-file gaps detected this week.
```
```

- [ ] **Step 4: Extend §16 spec**

In §27 → "## 16. Final Weekly Actions", after the line `The action section must contain concrete engineering work.`, insert:

```markdown
An action item whose PR appears in §7.5 must include the token `PTA_MASTER_TEST_GAP` in its item text.
```

- [ ] **Step 5: Verify anchors and language**

Run:
```bash
grep -n "7.5. PTA Master Test-File Gap" distributed-upstream-watch/skills/validation-output-state.md
grep -n "PTA_MASTER_TEST_GAP" distributed-upstream-watch/skills/validation-output-state.md
python -c "t=open('distributed-upstream-watch/skills/validation-output-state.md',encoding='utf-8').read(); print('CJK:', sum(1 for c in t if '一'<=c<='鿿'))"
```
Expected: §7.5 heading once; `PTA_MASTER_TEST_GAP` present (≥ 3 occurrences: §7.5 rules ×2, §16 rule ×1); `CJK: 0`.

- [ ] **Step 6: Commit**

```bash
git add distributed-upstream-watch/skills/validation-output-state.md
git commit -m "feat(watch): report section 7.5 + PTA_MASTER_TEST_GAP markers + state schema"
```

---

### Task 3: Agent S1 hold rule (task-planning.md)

**Files:**
- Modify: `pta-adapt-agent/skills/task-planning.md`

- [ ] **Step 1: Extend §1 inputs**

In §1, input 1 (Weekly report), after the sentence `The report is Chinese; the plan is English.`, insert:

```markdown
The report may carry §7.5 rows and `PTA_MASTER_TEST_GAP` markers — PRs whose test-scope files are missing from the PTA fork master (Section 2.6).
```

In §1, input 2 (Upstream state), replace the text `(PR → priority + `pta_action` + `first_seen`)` with:

```markdown
(PR → priority + `pta_action` + `first_seen` + the Stage 2.5 gap fields `test_file_gap` / `test_file_gap_unknown`)
```

- [ ] **Step 2: Insert §2.6 hold rule**

Immediately before `## 3. Dedup`, insert:

```markdown
### 2.6 PTA master test-file gap hold

A candidate row whose PR carries a PTA master test-file gap is HELD: it must not enter the S4 execution queue until a human releases it at the plan review (the dry-run approval point, SKILL.md §4).

Hold trigger — either of:

- the §16 item text for the PR contains the token `PTA_MASTER_TEST_GAP`, or
- upstream `state.json` `seen_prs.<pr>.test_file_gap` is non-empty (checked when §2.3 resolves legacy PRs).

A held row keeps its task_type (the action → task mapping is unchanged — the gap is a gate on who executes, not a new engineering action), keeps its planned branch, and is emitted in the plan's "Held for human review" section (Section 5) — never inside the execution queue. The task record's `status` stays `pending` (the five-value status model is unchanged); the hold renders as `pending (held)` in the plan cell and is recorded in `notes`: "PTA master test gap: <missing files> — human review required before execution". The hold applies only to execution-type rows (ADAPT / TEST_ENABLE / BACKPORT); OBSERVE / DEFER / FOLLOW rows for gap PRs just note the gap in `notes`.

Release: at the plan review the human approves specific held rows; the orchestrator then moves each approved row into the execution queue (update the plan file and append to the task record `notes`: "gap reviewed and released by human at plan review <date>"). Unapproved rows stay held for the whole run and render with the human-confirmation marker in S6 (skills/output-and-report.md Section 3.5). A held row is NOT deferred: next week S1-S2 re-evaluates it against the fresh report and the refreshed `test_file_gap` state (a closed gap drops the hold).
```

- [ ] **Step 3: Extend §3 dedup (carry-forward of held rows)**

In §3, in the dedup table row for `` `status: pending` / `in_progress` ``, append at the end of the Action cell (after `Do not create a duplicate row.`):

```markdown
 A held row (Section 2.6) carries forward with its hold note; re-check the fresh `test_file_gap` state — a closed gap drops the hold.
```

- [ ] **Step 4: Extend §4 sorting**

In §4, after the paragraph defining the non-execution set (the one ending `...for the orchestrator's watchlist only.`), insert:

```markdown
Held rows (Section 2.6) are excluded from the execution-queue ordering entirely — they are listed in their own section after the execution queue and before the non-execution watchlist.
```

- [ ] **Step 5: Extend §5 plan format**

In §5, after the paragraph starting `Row order:` (the one ending `...put traceability (source §16/§17, gating notes) in the row's status-adjacent note or in a legend below the table.`), insert:

```markdown
Then the "Held for human review" section (between the execution queue and the non-execution watchlist): the same seven-column table, one row per held row (Section 2.6), status rendered as `pending (held)`, branch as planned, notes carrying the missing-file list. The section ends with a one-line legend: "held rows enter the execution queue only after human release at the plan review".
```

- [ ] **Step 6: Extend §6 self-check**

In §6, after item 7 (the seven-columns check), insert:

```markdown
8. Every held row (Section 2.6) carries gap evidence (the §16 `PTA_MASTER_TEST_GAP` token or `seen_prs.test_file_gap`); no gap-marked execution row sits in the execution queue; no held row was released without recorded human approval.
```

- [ ] **Step 7: Verify anchors and language**

Run:
```bash
grep -n "2.6 PTA master test-file gap hold" pta-adapt-agent/skills/task-planning.md
grep -c "PTA_MASTER_TEST_GAP" pta-adapt-agent/skills/task-planning.md
grep -n "Held for human review" pta-adapt-agent/skills/task-planning.md
python -c "t=open('pta-adapt-agent/skills/task-planning.md',encoding='utf-8').read(); print('CJK:', sum(1 for c in t if '一'<=c<='鿿'))"
```
Expected: §2.6 once; `PTA_MASTER_TEST_GAP` ≥ 2; "Held for human review" ≥ 2; `CJK: 0`.

- [ ] **Step 8: Commit**

```bash
git add pta-adapt-agent/skills/task-planning.md
git commit -m "feat(adapt-agent): S1 holds PTA-master test-gap PRs out of the execution queue"
```

---

### Task 4: Agent S6 held-row marker (output-and-report.md)

**Files:**
- Modify: `pta-adapt-agent/skills/output-and-report.md`

- [ ] **Step 1: Insert §3.5**

Immediately before `## 4. Branch Cleanup`, insert:

```markdown
### 3.5 Held-row marker (PTA master test gap)

For every task whose plan row stayed in the "Held for human review" section for the whole run (never released at the plan review), append below its rendered entry the held marker: the missing-file list and the report-language phrase stating that human confirmation is still required before the task can execute. The content comes from the task record's `notes` only — never invent gap paths that S1-S2 did not record. Released rows render normally (their notes carry the release record).
```

- [ ] **Step 2: Extend §6 self-check**

In §6, after item 8 (the no-CJK check), insert:

```markdown
9. Every never-released held row carries the held marker with the recorded gap list; no invented gap content (Section 3.5).
```

- [ ] **Step 3: Verify anchors and language**

Run:
```bash
grep -n "3.5 Held-row marker" pta-adapt-agent/skills/output-and-report.md
python -c "t=open('pta-adapt-agent/skills/output-and-report.md',encoding='utf-8').read(); print('CJK:', sum(1 for c in t if '一'<=c<='鿿'))"
```
Expected: §3.5 once; `CJK: 0`.

- [ ] **Step 4: Commit**

```bash
git add pta-adapt-agent/skills/output-and-report.md
git commit -m "feat(adapt-agent): S6 renders held (test-gap) rows with human-confirmation marker"
```

---

### Task 5: READMEs

**Files:**
- Modify: `distributed-upstream-watch/README.md`
- Modify: `pta-adapt-agent/README.md`

- [ ] **Step 1: Watch README — Key Concepts subsection**

In `distributed-upstream-watch/README.md`, after the `### NCCL-only Four-Question Check` subsection (after the line `All four "no" → observe-only. Any "yes" → HCCL may need to follow. Lives in `skills/topic-special-rules.md` c10d section.`), insert:

```markdown
### PTA Master Test-File Gap Check (Stage 2.5, report §7.5)

For every PR listed in the weekly report, the scan checks whether its test-scope changed files (`test/`, `torch/testing/_internal/`) exist at the same path in the PTA fork master branch (Ascend/pytorch master, via the GitHub contents API). A missing file marks the PR `PTA_MASTER_TEST_GAP` (report §7.5 + row markers): the PR needs developer manual review, and must be human-reviewed again before the report is imported into pta-adapt-agent — the agent holds such tasks out of its execution queue until a human releases them at the plan review (pta-adapt-agent/skills/task-planning.md §2.6). Failed checks are fail-safe: treated as a gap.
```

- [ ] **Step 2: Agent README — relationship paragraph**

In `pta-adapt-agent/README.md`, in the "Relationship to distributed-upstream-watch" section, after the sentence ending `...the adapt agent executes those actions on the NPU machine.`, insert:

```markdown
PRs whose test files are missing from the PTA fork master are marked `PTA_MASTER_TEST_GAP` in the report; S1-S2 holds them out of the execution queue (plan "Held for human review" section) until a human releases them at the plan review.
```

- [ ] **Step 3: Verify and commit**

Run:
```bash
grep -n "PTA Master Test-File Gap Check" distributed-upstream-watch/README.md
grep -n "PTA_MASTER_TEST_GAP" pta-adapt-agent/README.md
python -c "
for p in ['distributed-upstream-watch/README.md','pta-adapt-agent/README.md']:
    t=open(p,encoding='utf-8').read()
    print(p, 'CJK:', sum(1 for c in t if '一'<=c<='鿿'))"
```
Expected: each grep one hit; `CJK: 0` for both.

```bash
git add distributed-upstream-watch/README.md pta-adapt-agent/README.md
git commit -m "docs: PTA master test-file gap check in both skill READMEs"
```

---

### Task 6: Real-data drill — gap check against report_2026-08-16 PRs

**Files:**
- Create (scratch, not committed): `/tmp/pr_<n>_files.txt`, `/tmp/test_scope_files.txt`, `/tmp/gap_check_results.txt`
- Output data consumed by Tasks 7-8.

- [ ] **Step 1: Fetch the file lists of all 13 report PRs**

PR set: new-analysis 8 (189863, 193115, 191909, 190672, 179400, 179436, 184795, 191011) + §16 legacy 5 (193023, 193347, 187901, 189975, 191411). `GITHUB_TOKEN` must be set (same token as prior scans; unauthenticated works for these public repos but 60 req/h is tight).

```bash
for pr in 189863 193115 191909 190672 179400 179436 184795 191011 193023 193347 187901 189975 191411; do
  curl -s -H "Authorization: Bearer $GITHUB_TOKEN" \
    "https://api.github.com/repos/pytorch/pytorch/pulls/$pr/files?per_page=100" \
    | python -c "import json,sys; d=json.load(sys.stdin); print('\n'.join(f['filename'] for f in d) if isinstance(d,list) else 'API_ERROR:'+str(d.get('message')))" > /tmp/pr_${pr}_files.txt
  echo "== $pr: $(wc -l < /tmp/pr_${pr}_files.txt) files"
done
```

Expected: 13 files, each with a plausible file list (no `API_ERROR`).

- [ ] **Step 2: Extract distinct test-scope paths**

```bash
cat /tmp/pr_*_files.txt | sort -u | grep -E '^(test/|torch/testing/_internal/)' > /tmp/test_scope_files.txt
wc -l /tmp/test_scope_files.txt
```

Expected: a bounded list (typically 5-25 paths; includes at least `test/distributed/test_functional_api.py` and `torch/testing/_internal/common_distributed.py` from #189863).

- [ ] **Step 3: Check each path against Ascend/pytorch master**

```bash
while read -r path; do
  code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $GITHUB_TOKEN" \
    "https://api.github.com/repos/Ascend/pytorch/contents/$path?ref=master")
  echo "$code $path"
done < /tmp/test_scope_files.txt | tee /tmp/gap_check_results.txt
```

Expected: lines of `200 <path>` / `404 <path>` (any 403/5xx → that path is UNKNOWN per the fail-safe rule). Record which PR maps to which missing path (from the per-PR file lists).

- [ ] **Step 4: Sanity-check two results by hand**

Pick one `200` and one `404` path from `/tmp/gap_check_results.txt` and confirm via the GitHub web view (or `curl -s .../contents/<path>?ref=master` showing the JSON) that the verdict is real. This validates the check itself before its results are written into the report.

No commit (scratch data).

---

### Task 7: Retrofit report_2026-08-16.md + state.json with drill results

**Files:**
- Modify: `.pta_upstream_watch/report_2026-08-16.md`
- Modify: `.pta_upstream_watch/state.json`

- [ ] **Step 1: Insert §7.5 into the report**

Immediately before `## 8. Baseline Drift Detection`, insert (Chinese report language; `<...>` values filled from `/tmp/gap_check_results.txt` and the per-PR file lists):

```markdown
## 7.5. PTA 测试文件缺口(需人工 review)

> 来源:Stage 2.5 缺口检测——PR 改动的测试域文件(test/、torch/testing/_internal/)在 PTA master(Ascend/pytorch master)对应路径不存在。标记 `PTA_MASTER_TEST_GAP`。

| PR | 缺失测试文件 | 在 §16 动作中 | 检查未知 |
|----|--------------|----------------|-----------|
| #<pr> | <missing paths 或 `UNKNOWN (<path>)`> | yes/no | yes/no |

上表 PR 的测试文件在 PTA master 缺失,自动化适配存在风险:需开发者人工 review;本报告导入 pta-adapt-agent 前,须再次人工 review 确认处理方式(整文件回编 / 随基线升级 / 人工处理)。
```

If the drill found no gaps, insert instead: `## 7.5. PTA 测试文件缺口(需人工 review)\n\n本期未检测到 PTA master 测试文件缺口。`

- [ ] **Step 2: Add row markers**

For every gap PR from the drill: append `PTA_MASTER_TEST_GAP` (+ 中文短注,如「PTA master 缺失测试文件,需人工review」) to that PR's rows in §5, §7, §16, §17, and to the §1 Executive Summary add one bullet with the gap count. §16 条目文本必须含 token。无缺口则跳过本步。

- [ ] **Step 3: Update state.json gap fields**

For each of the 13 drill PRs, set `seen_prs.<pr>.test_file_gap` (array of missing paths) and — only when a check failed — `test_file_gap_unknown: true`. PRs with no gap get no fields. Validate JSON afterwards:

```bash
python -c "import json; json.load(open('.pta_upstream_watch/state.json',encoding='utf-8')); print('state.json valid')"
```

- [ ] **Step 4: Verify and commit**

Run:
```bash
grep -n "7.5" .pta_upstream_watch/report_2026-08-16.md | head -3
grep -c "PTA_MASTER_TEST_GAP" .pta_upstream_watch/report_2026-08-16.md
```
Expected: §7.5 present; marker count = (number of gap PRs with §16 items) ≥ 1 per gap PR appearing in §16 (0 if no gaps).

```bash
git add .pta_upstream_watch/report_2026-08-16.md .pta_upstream_watch/state.json
git commit -m "feat(watch): retrofit report 2026-08-16 with stage 2.5 gap results"
```

---

### Task 8: Re-run S1-S2 drill — regenerate plan + agent state with held rows

**Files:**
- Modify: `.pta_adapt_agent/plan_2026-08-16.md`
- Modify: `.pta_adapt_agent/state.json`

- [ ] **Step 1: Apply the updated S1 rules to the retrofitted report**

Follow the UPDATED `pta-adapt-agent/skills/task-planning.md` (§2.6 now active). For every execution row whose PR carries a gap (from Task 7 data): move it out of the "Execution queue" table into a new "## Held for human review" section (after the execution queue, before the non-execution watchlist), same seven columns, status rendered `pending (held)`. Keep every non-gap row byte-identical to the current plan (regression check). Update the same tasks in `.pta_adapt_agent/state.json`: `status` stays `pending`; `notes` gains "PTA master test gap: <missing files> — human review required before execution". OBSERVE/DEFER rows for gap PRs: append the gap to `notes` only. Update the plan's legend/notes section with the held explanation.

- [ ] **Step 2: Verify the regenerated plan**

Run:
```bash
grep -n "Held for human review" .pta_adapt_agent/plan_2026-08-16.md
grep -c "pending (held)" .pta_adapt_agent/plan_2026-08-16.md
python -c "import json; d=json.load(open('.pta_adapt_agent/state.json',encoding='utf-8')); print('valid;', len(d['weeks']['2026-08-16']['tasks']), 'tasks')"
```
Expected: held section present iff the drill found gaps; held-row count = gap PRs with execution-type tasks; non-gap rows unchanged; state.json valid with 13 tasks.

- [ ] **Step 3: Commit**

```bash
git add .pta_adapt_agent/plan_2026-08-16.md .pta_adapt_agent/state.json
git commit -m "feat(adapt-agent): hold test-gap tasks in plan 2026-08-16 pending human release"
```

---

### Task 9: Final verification + push

- [ ] **Step 1: Full regression — agent tool tests still pass (no tool changes, but confirm)**

```bash
cd pta-adapt-agent && bash tools/tests/test_build.sh 2>&1 | tail -1 && bash tools/tests/test_adapt_pr.sh 2>&1 | tail -1 && python -m pytest tools/tests/test_env_check.py tools/tests/test_run_tests.py tools/tests/test_report_gen.py -q 2>&1 | tail -1
```
Expected: `PASS: build.sh tests`, `PASS: adapt_pr.sh tests`, `13 passed`.

- [ ] **Step 2: All-English check across all modified skill files**

```bash
python -c "
import sys
paths=['distributed-upstream-watch/skills/enrichment-and-dependency.md','distributed-upstream-watch/skills/validation-output-state.md','distributed-upstream-watch/README.md','pta-adapt-agent/skills/task-planning.md','pta-adapt-agent/skills/output-and-report.md','pta-adapt-agent/README.md']
bad=[p for p in paths if any('一'<=c<='鿿' for c in open(p,encoding='utf-8').read())]
print('CJK-free:', not bad, bad)"
```
Expected: `CJK-free: True []`.

- [ ] **Step 3: Push (user-authorized)**

```bash
git log --oneline origin/master..HEAD
git push origin master
```
Expected: the feature commits pushed to `origin master` (gitcode.com remote).
