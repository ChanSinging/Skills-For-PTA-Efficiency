# PR 分析范围排除(测试类 / 非 CUDA 后端 / 文档类) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把测试类、非 CUDA 后端、文档类 PR 从 distributed-upstream-watch 的筛选范围剔除(§3.0 硬门加"范围"子句 + 新增 §3.0.1),pta-adapt-agent 同步不建任务;脚本层在 Stage C 机械实现路径判定。

**Architecture:** 单一权威口径——范围排除是 §3.0 硬门第二子句,Stage C(合入验证之前)执行;规则文本改在 skill 规则文件(英文)+ README(中文),脚本改动只做 E1/E3 纯路径与 E2 路径模式(`.pta_upstream_watch/stage_bc_pathgate.py`,untracked),标签/内容判断留在 AI 侧;用已存的 09-13 枚举数据离线复算验证(预期剔除集恰好 {#196225, #196786, #196409})。

**Tech Stack:** Markdown 规则文件;Python 3 标准库(json/os/sys);Git Bash(Windows)。

**Spec:** `docs/superpowers/specs/2026-10-10-pr-scope-exclusion-design.md`

**关键集成点(已核实):** `stage_bc_pathgate.py` 输出 JSON 的 `passed` 键被 `stage_d_mergeverify.py` 直接消费(`data["passed"]`)。新 schema 保持 `passed` = 通过"成员资格 ∧ 范围"的 PR,Stage D 及其下游(`stage2_enrich.py` → `write_pr_notes.py`)零改动继承过滤。

**不提交清单:** `.pta_upstream_watch/*.py`(脚本为 untracked 开发工具,仓库惯例不提交;仅 `tmp_*.json` 被 gitignore);`.claude/` 已 gitignore。规则文件按仓库惯例逐任务提交(本地 commit;push 留到全部完成后向用户确认)。

**基线事实(离线复算用):** `tmp_pathgate_2026-09-13.json` 中 `passed` 32 项(24 merged + 8 unmerged);剔除 3 项后 29 项;报告 `report_2026-09-13.md` 变更分类节"纯测试用例 3 个" = #196225 / #196786 / #196409,无 P0/P1 被剔。

---

### Task 1: Stage C 范围排除逻辑(stage_bc_pathgate.py)+ 离线验证器

**Files:**
- Create: `.pta_upstream_watch/verify_scope_exclusions.py`
- Modify: `.pta_upstream_watch/stage_bc_pathgate.py`(整体重写,文件仅 77 行)

- [ ] **Step 1: 写离线验证器(先于实现,期望失败)**

创建 `.pta_upstream_watch/verify_scope_exclusions.py`:

```python
"""Offline verifier for the §3.0.1 scope-exclusion logic (E1 test / E2 backend / E3 docs).

Run:  python .pta_upstream_watch/verify_scope_exclusions.py

Replays the exclusion logic over the stored 2026-09-13 enumeration data
(tmp_pathgate_2026-09-13.json). Expected: exactly #196225 / #196786 / #196409
excluded, all category "test" — matching report_2026-09-13.md's 纯测试用例 3 个.
The 8 unmerged members and the CUDA/NCCL/openreg PRs must stay in scope.
"""
import json
import os
import sys

os.environ.setdefault("GITHUB_TOKEN", "unused-offline")

import stage_bc_pathgate as s

HERE = os.path.dirname(os.path.abspath(__file__))

UNIT_CASES = [
    # (files, expected category)
    (["test/distributed/test_c10d.py"], "test"),
    (["torch/testing/_internal/common_distributed.py"], "test"),
    (["torch/testing/_internal/distributed/multi_threaded_pg.py",
      "test/distributed/test_multi_threaded_pg.py"], "test"),
    (["docs/source/distributed.rst"], "docs"),
    (["torch/distributed/README.md", "docs/source/dist.rst"], "docs"),
    (["aten/src/ATen/native/hip/Activation.cpp"], "backend"),
    (["aten/src/ATen/native/xpu/XPUFallback.template"], "backend"),
    (["torch/utils/hipify/hipify_python.py"], "backend"),
    (["torch/csrc/distributed/c10d/ProcessGroupXCCL.cpp"], "backend"),
    (["torch/distributed/_mps_utils.py"], "backend"),
    (["torch/distributed/_hip_utils.py"], "backend"),
    (["test/distributed/test_xccl.py",
      "torch/csrc/distributed/c10d/ProcessGroupXCCL.cpp"], "backend"),
    # kept (None)
    (["torch/distributed/distributed_c10d.py"], None),
    (["torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu"], None),
    (["torch/csrc/autograd/engine.cpp"], None),
    (["test/distributed/test_c10d.py", "torch/distributed/distributed_c10d.py"], None),
    (["docs/source/distributed.rst", "torch/distributed/distributed_c10d.py"], None),
    (["torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py"], None),
    (["torch/distributed/checkpoint/components.py"], None),
    ([], None),
]

REAL_EXPECTED_EXCLUDED = {196225: "test", 196786: "test", 196409: "test"}
REAL_KEPT_SPOT_CHECK = (196563, 189623, 196159, 196003, 194279, 180742)


def main():
    failures = []
    for files, expected in UNIT_CASES:
        got = s.scope_exclusion(files)
        ok = got == expected
        if not ok:
            failures.append((files, expected, got))
        print(f"[{'ok' if ok else 'FAIL'}] {files} -> {got!r} (expected {expected!r})")

    with open(os.path.join(HERE, "tmp_pathgate_2026-09-13.json"), encoding="utf-8") as f:
        d = json.load(f)

    excluded = {}
    for pr in d["passed"]:
        cat = s.scope_exclusion(pr["all_files"])
        if cat:
            excluded[pr["number"]] = cat
    ok = excluded == REAL_EXPECTED_EXCLUDED
    if not ok:
        failures.append(("real-data excluded set", REAL_EXPECTED_EXCLUDED, excluded))
    print(f"[{'ok' if ok else 'FAIL'}] real-data excluded: {excluded}")

    results = d["results"]
    for n in REAL_KEPT_SPOT_CHECK:
        cat = s.scope_exclusion(results[str(n)]["all_files"])
        ok = cat is None
        if not ok:
            failures.append((f"kept spot-check #{n}", None, cat))
        print(f"[{'ok' if ok else 'FAIL'}] kept spot-check #{n}: {cat!r}")

    membership = len(d["passed"])
    counts = {c: sum(1 for v in excluded.values() if v == c)
              for c in ("test", "backend", "docs")}
    kept = membership - len(excluded)
    print(f"funnel replay: membership passed {membership} -> scope-excluded "
          f"{len(excluded)} (test {counts['test']} / backend {counts['backend']} / "
          f"docs {counts['docs']}) -> passed {kept}")
    if (membership, kept) != (32, 29):
        failures.append(("funnel counts", (32, 29), (membership, kept)))

    if failures:
        print(f"FAILED: {len(failures)} case(s)")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行验证器,确认按预期失败**

Run: `python .pta_upstream_watch/verify_scope_exclusions.py`(仓库根目录执行;Python 自动把脚本目录加入 `sys.path`,`import stage_bc_pathgate` 可解析)
Expected: FAIL — `AttributeError: module 'stage_bc_pathgate' has no attribute 'scope_exclusion'`(验证器本身可加载,失败原因是旧模块缺新 API)

- [ ] **Step 3: 实现排除逻辑(重写 stage_bc_pathgate.py)**

用以下完整内容替换 `.pta_upstream_watch/stage_bc_pathgate.py`:

```python
import json
import os
import sys
import time
import urllib.request

TOKEN = os.environ["GITHUB_TOKEN"]
BASE = "https://api.github.com/repos/pytorch/pytorch"
PREFIXES = (
    "torch/distributed/",
    "torch/csrc/distributed/",
    "test/distributed/",
)
EXACT = (
    "torch/testing/_internal/common_distributed.py",
    "torch/testing/_internal/common_fsdp.py",
    "torch/testing/_internal/distributed/",
)

# §3.0.1 scope exclusions (path-based subset; label/content judgment stays AI-side)
BACKEND_DIR_SEGMENTS = ("/hip/", "/hipify/", "/xpu/", "/mps/", "/mtia/", "/rocm/")
BACKEND_SUFFIXES = (".hip",)
BACKEND_NAME_TOKENS = ("_xpu", "_mps", "_mtia", "_rocm", "_hip")
SCOPE_CATEGORY_ORDER = ("backend", "test", "docs")


def api(url):
    req = urllib.request.Request(url, headers={
        "Authorization": f"token {TOKEN}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "pta-upstream-watch",
    })
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            print(f"retry {attempt}: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def path_gate(filenames):
    hits = []
    for fn in filenames:
        if fn.startswith(PREFIXES) or fn.startswith(EXACT):
            hits.append(fn)
    return hits


def is_test_path(fn):
    return fn.startswith("test/") or fn.startswith("torch/testing/_internal/")


def is_docs_path(fn):
    return fn.startswith("docs/") or fn.endswith(".md") or fn.endswith(".rst")


def is_backend_path(fn):
    if fn.endswith(BACKEND_SUFFIXES):
        return True
    if any(seg in "/" + fn for seg in BACKEND_DIR_SEGMENTS):
        return True
    base = fn.rsplit("/", 1)[-1]
    stem = base.rsplit(".", 1)[0]
    if any(tok in stem for tok in BACKEND_NAME_TOKENS):
        return True
    return "ProcessGroupXCCL" in base


def scope_exclusion(filenames):
    """§3.0.1: category when EVERY file is excluded (E1 test / E2 backend / E3 docs), else None."""
    if not filenames:
        return None
    cats = set()
    for fn in filenames:
        if is_backend_path(fn):
            cats.add("backend")
        elif is_test_path(fn):
            cats.add("test")
        elif is_docs_path(fn):
            cats.add("docs")
        else:
            return None
    for c in SCOPE_CATEGORY_ORDER:
        if c in cats:
            return c
    return None


def main():
    with open(os.path.join(os.path.dirname(__file__), "tmp_prs_2026-09-13.json"), encoding="utf-8") as f:
        data = json.load(f)
    targets = data["in_window"] + data["pre_window"]
    results = {}
    membership_passed = []
    scope_excluded = []
    passed = []
    for i, pr in enumerate(targets):
        num = pr["number"]
        files = []
        for page in range(1, 5):
            url = f"{BASE}/pulls/{num}/files?per_page=100&page={page}"
            batch = api(url)
            if not batch:
                break
            files.extend(b["filename"] for b in batch)
            if len(batch) < 100:
                break
        hits = path_gate(files)
        cat = scope_exclusion(files) if hits else None
        pr["all_files"] = files
        pr["gate_hits"] = hits
        pr["gate_pass"] = bool(hits)
        pr["scope_category"] = cat
        pr["scope_excluded"] = bool(cat)
        results[str(num)] = pr
        if hits:
            membership_passed.append(pr)
            if cat:
                scope_excluded.append(pr)
            else:
                passed.append(pr)
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(targets)} done, {len(passed)} passed so far", file=sys.stderr)
    counts = {c: sum(1 for p in scope_excluded if p["scope_category"] == c)
              for c in SCOPE_CATEGORY_ORDER}
    print(f"membership passed: {len(membership_passed)} / {len(targets)} "
          f"-> scope-excluded: {len(scope_excluded)} "
          f"(test {counts['test']} / backend {counts['backend']} / docs {counts['docs']}) "
          f"-> passed: {len(passed)}")
    with open(os.path.join(os.path.dirname(__file__), "tmp_pathgate_2026-09-13.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "membership_passed": membership_passed,
                   "scope_excluded": scope_excluded, "passed": passed}, f,
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
```

要点(与 spec 一致性):
- E1/E3 纯路径;E2 只做路径模式(目录段 `/hip/` `/hipify/` `/xpu/` `/mps/` `/mtia/` `/rocm/`、后缀 `.hip`、文件名 token `_xpu/_mps/_mtia/_rocm`、basename 含 `ProcessGroupXCCL`);标签/内容判断不做进脚本(AI 侧终裁,spec §5.2)。
- 组合规则:任一文件不属于 E1∪E2∪E3 → 返回 None(保留);类别优先级 backend > test > docs(混合 test+backend 记 backend)。
- `scope_exclusion` 仅在成员资格通过时应用(非成员本就出范围,不标 `scope_category`)。
- 输出 schema:`results`(全量,每 PR 新增 `scope_category`/`scope_excluded`)+ `membership_passed` + `scope_excluded` + `passed`(= 范围通过者,`stage_d_mergeverify.py` 读的键语义收窄,无需改动)。

- [ ] **Step 4: 运行验证器,确认全部通过**

Run: `python .pta_upstream_watch/verify_scope_exclusions.py`
Expected: 全部 `[ok]`,结尾:
```
funnel replay: membership passed 32 -> scope-excluded 3 (test 3 / backend 0 / docs 0) -> passed 29
ALL PASS
```

- [ ] **Step 5: 不提交**

脚本为 untracked 开发工具,无 commit(仓库惯例)。`tmp_pathgate_2026-09-13.json` 被 gitignore 覆盖,验证器不改写它。

---

### Task 2: scope-and-discovery.md(§3.0 双子句 + 新增 §3.0.1 + §3.1/§3.4/§5.1)

**Files:**
- Modify: `distributed-upstream-watch/skills/scope-and-discovery.md`

- [ ] **Step 1: §3.0 开头改为双子句**

Edit old:
```
## 3.0 Hard membership gate (path-based, not label-based)

A PR is a distributed tracking target **only if** at least one changed file lives under one of these path prefixes (the §3.1–3.3 lists):
```
new:
```
## 3.0 Hard membership gate (path-based, not label-based)

A PR is a distributed tracking target **only if** BOTH clauses hold:

**Clause 1 — membership**: at least one changed file lives under one of these path prefixes (the §3.1–3.3 lists):
```

- [ ] **Step 2: 插入 Clause 2(scope)**

Edit old:
```
Plus the symm_mem and elastic paths under `torch/csrc/distributed/c10d/symm_mem/` and `torch/distributed/elastic/` (already covered by the prefixes above).

GitHub labels like `module: tests/distributed`, `oncall: distributed`, or keyword hits in the title/body are **hints for discovery, not membership criteria**.
```
new:
```
Plus the symm_mem and elastic paths under `torch/csrc/distributed/c10d/symm_mem/` and `torch/distributed/elastic/` (already covered by the prefixes above).

**Clause 2 — scope**: the PR is not scope-excluded (§3.0.1) — not every changed file falls into an excluded class (test-only / non-CUDA backend / docs-only).

GitHub labels like `module: tests/distributed`, `oncall: distributed`, or keyword hits in the title/body are **hints for discovery, not membership criteria**.
```

- [ ] **Step 3: §3.0 末段加限定语**

Edit old:
```
If a PR touches both distributed paths and non-distributed paths, it is a distributed PR (the distributed portion is analyzed; the rest is noted as context).
```
new:
```
If a PR touches both distributed paths and non-distributed paths, it is a distributed PR (the distributed portion is analyzed; the rest is noted as context) — unless every changed file is scope-excluded (§3.0.1).
```

- [ ] **Step 4: 新增 §3.0.1(插在 §3.1 之前)**

Edit old:
```
## 3.1 NOT tracked (additional exclusions)
```
new:
```
## 3.0.1 Scope exclusions (test-only / non-CUDA backend / docs-only)

A PR is **scope-excluded** when EVERY changed file falls into at least one of the three classes below. Any single file outside E1∪E2∪E3 (a generic-path file, a CUDA/NCCL path file, etc.) keeps the PR in scope; mixed PRs (implementation + tests, generic code + docs) are always kept.

- **E1 test**: path starts with `test/` or `torch/testing/_internal/`.
- **E2 non-CUDA backend**: the file is a non-CUDA backend implementation path (patterns below), or the whole PR's changes are confirmed non-CUDA-backend-only by label + content judgment (for files on generic paths whose changes take effect only on that backend — ROCm-only branches, hipification, backend wiring).
- **E3 docs**: path starts with `docs/`, or ends with `.md` / `.rst`.

Judgment mode: E1/E3 are pure path checks, no content inspection (a `.py` docstring-only change is NOT E3). E2 combines path patterns + labels + content judgment — path patterns and labels mark candidates; the content judgment (whether every change takes effect only on that non-CUDA backend) is made by the scanning AI, not the script.

E2 path patterns (directory segments / suffixes / filename tokens):

```text
aten/src/ATen/hip/          aten/src/ATen/native/hip/       *.hip
aten/src/ATen/xpu/          aten/src/ATen/native/xpu/
aten/src/ATen/mps/          aten/src/ATen/native/mps/
aten/src/ATen/native/mtia/  torch/csrc/{xpu,mps,mtia}/
c10/{hip,xpu}/              torch/utils/hipify/
torch/csrc/distributed/c10d/ProcessGroupXCCL*
filename tokens: _xpu / _mps / _mtia / _rocm / _hip (match exact path segments or name tokens; hipify-like near-misses must not match)
```

E2 label hints (case-insensitive substring match; evidence for the AI judgment, never the sole basis):

```text
rocm / module: rocm / ciflow/rocm* / module: xpu / ciflow/xpu /
module: mps / ciflow/mps / module: mtia / module: hpu
```

E2 content principle (AI): exclude only when every change in the PR takes effect solely on that non-CUDA backend. If any change touches a generic contract or generic-path semantics — whatever the motivation — keep the PR. HPU is largely out-of-tree; rely on labels + content judgment.

Explicitly kept (never E2):

- CUDA / NCCL / NVSHMEM (NVIDIA stack) — NCCL-only PRs are the main source of the c10d four-question check;
- openreg / out-of-tree registration machinery (generic, directly relevant to PrivateUse1/NPU);
- Gloo / MPI / UCC (generic / cross-backend);
- `.pyi` / build-file-only PRs (not docs by path — they may declare interface changes).

Consequence: a scope-excluded PR is not tracked, not analyzed, and never enters `state.json` / `pr_notes` / the report body; it appears only in the report's funnel counts and the Misc context list. Exclusion runs at Stage C (§5.1), before Stage D merge verification — excluded PRs are not merge-verified and their merge state stays unknown to the report.

## 3.1 NOT tracked (additional exclusions)
```

- [ ] **Step 5: §3.1 加三条排除条目**

Edit old:
```
- non-distributed PRs that merely mention distributed keywords in title/body/labels (e.g. a dynamo PR labeled `module: tests/distributed` because it affects distributed test tracing) — excluded per §3.0 hard gate

Release branch information is background reference for the version-drift / alignment window only, never a tracking or statistics target.
```
new:
```
- non-distributed PRs that merely mention distributed keywords in title/body/labels (e.g. a dynamo PR labeled `module: tests/distributed` because it affects distributed test tracing) — excluded per §3.0 hard gate
- test-only PRs — every changed file under `test/` or `torch/testing/_internal/` (§3.0.1 E1)
- non-CUDA-backend-only PRs — every changed file ROCm/HIP, XPU, MPS, MTIA, or HPU exclusive (§3.0.1 E2)
- docs-only PRs — every changed file under `docs/` or ending in `.md` / `.rst` (§3.0.1 E3)

Release branch information is background reference for the version-drift / alignment window only, never a tracking or statistics target.
```

- [ ] **Step 6: §3.4 改写(两条编辑)**

Edit 6a old:
```
Treat testcase and test-infra changes as first-class upstream changes.

Always monitor:
```
new:
```
Testcase and test-infra changes shipped inside an in-scope PR are first-class upstream changes — the implementation + tests paired shape is the normal high-value carrier (they still enter Stage 2.5 gap checks, testcase classification, and validation plans). A **test-only** PR (every changed file under `test/` or `torch/testing/_internal/`) is scope-excluded (§3.0.1 E1) and gets no analysis.

Always monitor (within in-scope PRs):
```

Edit 6b old:
```
Important rule:

> Removing a skip or enabling PrivateUse1 is a functional test-exposure event, not merely a testcase refactor.
```
new:
```
Important rule (applies within in-scope PRs only):

> Removing a skip or enabling PrivateUse1 is a functional test-exposure event, not merely a testcase refactor.
```

- [ ] **Step 7: §5.1 Stage C 更新为"成员资格 ∧ 范围"**

Edit old:
```
Stage C — Apply hard path gate (§3.0)
  Keep a PR iff at least one changed file starts with one of the §3.0 prefixes:
    torch/distributed/
    torch/csrc/distributed/
    test/distributed/
    torch/testing/_internal/common_distributed.py
    torch/testing/_internal/common_fsdp.py
    torch/testing/_internal/distributed/
  Discard all others — they are not distributed PRs, regardless of labels or title keywords.
```
new:
```
Stage C — Apply hard gate (§3.0: membership ∧ scope)
  Keep a PR iff BOTH hold:
    (a) membership — at least one changed file starts with one of the §3.0 prefixes:
          torch/distributed/
          torch/csrc/distributed/
          test/distributed/
          torch/testing/_internal/common_distributed.py
          torch/testing/_internal/common_fsdp.py
          torch/testing/_internal/distributed/
    (b) scope — the PR is not scope-excluded (§3.0.1): NOT every changed file is
        E1 test / E2 non-CUDA backend / E3 docs.
  Discard non-members (not distributed PRs, regardless of labels or title keywords);
  record scope-excluded members in the report funnel + Misc context list, then discard them.
```

- [ ] **Step 8: §5.1 收尾句同步**

Edit old:
```
Membership in this week's statistics is decided by the `closed:` date (Stage A) plus path-gate (Stage C) plus merge verification (Stage D).
```
new:
```
Membership in this week's statistics is decided by the `closed:` date (Stage A) plus the Stage C hard gate (membership ∧ scope exclusion) plus merge verification (Stage D).
```

- [ ] **Step 9: 提交**

```bash
git add distributed-upstream-watch/skills/scope-and-discovery.md
git commit -m "feat(watch): add §3.0.1 scope exclusions (test / non-CUDA backend / docs) to scope-and-discovery

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 3: validation-output-state.md(§27 报告格式六处)

**Files:**
- Modify: `distributed-upstream-watch/skills/validation-output-state.md`

- [ ] **Step 1: REPORT_STATUS 摘要漏斗**

Edit old:
```
the parenthetical is a compact production summary restating: the enumeration source and funnel counts (window closed base:main → path-gate pass → merged / unmerged excluded), the merge-verification rule actually applied
```
new:
```
the parenthetical is a compact production summary restating: the enumeration source and funnel counts (window closed base:main → membership pass → scope-excluded (test N / backend N / docs N) → merged / unmerged excluded), the merge-verification rule actually applied
```

- [ ] **Step 2: Misc 模块描述**

Edit old:
```
The Misc section also carries the old noise-filtered exclusions (path-gate failures, unmerged removals) as context lists.
```
new:
```
The Misc section also carries the noise-filtered exclusions as context lists: path-gate failures (non-members), §3.0.1 scope exclusions (test-only / non-CUDA-backend-only / docs-only names), and unmerged removals.
```

- [ ] **Step 3: Executive Summary 第 (1) 条**

Edit old:
```
(1) window-coverage statement — total merged distributed PRs in the window, plus the count of unmerged path-gate passers excluded from the report;
```
new:
```
(1) window-coverage statement — total merged distributed PRs in the window, the count of scope-excluded PRs (§3.0.1), plus the count of unmerged members excluded from the report;
```

- [ ] **Step 4: Baseline Status 表 scan method 行**

Edit old:
```
**Baseline Status** — the table exactly as before (PTA branch / torch baseline tag / torch baseline commit / upstream target / current upstream release / upstream-community main-branch latest commit / scan window / scan method / baseline lag and alignment).
```
new:
```
**Baseline Status** — the table exactly as before (PTA branch / torch baseline tag / torch baseline commit / upstream target / current upstream release / upstream-community main-branch latest commit / scan window / scan method — the row states Stage C as path gate ∧ scope exclusion (§3.0.1) / baseline lag and alignment).
```

- [ ] **Step 5: Scan Statistics 漏斗表**

Edit old:
```
**Scan Statistics** — first a single funnel table: window closed base:main enumeration (Stage A source named) → path-gate pass (§3.0) → merged (merge_commit_sha non-null + commit exists; row bolded) → unmerged path-gate passers excluded, listed in the row → P0/P1/P2/P3 counts → bold total row equal to the merged count.
```
new:
```
**Scan Statistics** — first a single funnel table: window closed base:main enumeration (Stage A source named) → membership pass (§3.0) → scope-excluded (§3.0.1, sub-counted test / non-CUDA backend / docs) → merged (merge_commit_sha non-null + commit exists; row bolded) → unmerged members excluded, listed in the row → P0/P1/P2/P3 counts → bold total row equal to the merged count.
```

- [ ] **Step 6: Scan Statistics 计数约定收尾**

Edit old:
```
then a closing counting-conventions note restating the definitions (window = closed date in window, base:main, §3.0 path gate, merge rule, unmerged excluded from totals)
```
new:
```
then a closing counting-conventions note restating the definitions (window = closed date in window, base:main, §3.0 hard gate incl. §3.0.1 scope exclusions, merge rule, unmerged excluded from totals)
```

- [ ] **Step 7: PR Change Classification 覆盖范围与计数口径**

Edit old:
```
covers every PR named anywhere in the report; classification must come from the GitHub API files payload via the path-to-module table, never guessed from the title. The section opens with a scope sentence — what the table covers, this week's PR count, and the rules: non-testing `torch/` files = native code, `test/` and `torch/testing/_internal/` files = test cases, both present = both — closed by a bold inline counts sentence in the report-language categories (native-only / test-only / both; docs-only added only when present), mirroring the previous report's wording.
```
new:
```
covers every in-scope PR named anywhere in the report (scope-excluded PRs never reach this table — they appear only in the funnel and the Misc context list); classification must come from the GitHub API files payload via the path-to-module table, never guessed from the title. The section opens with a scope sentence — what the table covers, this week's in-scope PR count, and the rules: non-testing `torch/` files = native code, `test/` and `torch/testing/_internal/` files = test cases, both present = both — closed by a bold inline counts sentence in the report-language categories (native-only / both; the interface-declaration-only category — `.pyi` / build-only — appears only when present), mirroring the previous report's wording.
```

- [ ] **Step 8: PR Change Classification 观察段阅读顺序**

Edit old:
```
Closes with a PTA-observation paragraph in the native-only / test-only / both reading order, with the four-question check cross-ref.
```
new:
```
Closes with a PTA-observation paragraph in the native-only / both reading order, with the four-question check cross-ref.
```

- [ ] **Step 9: 提交**

```bash
git add distributed-upstream-watch/skills/validation-output-state.md
git commit -m "feat(watch): §27 funnel, Misc list, classification counts for §3.0.1 scope exclusions

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 4: priority-and-action.md §18 + path-to-module.md + SKILL.md §4

**Files:**
- Modify: `distributed-upstream-watch/skills/priority-and-action.md`
- Modify: `distributed-upstream-watch/reference/path-to-module.md`
- Modify: `distributed-upstream-watch/SKILL.md`

- [ ] **Step 1: §18 P3 示例(去掉 docs 与泛化 backend-specific)**

Edit old:
```
```text
docs
formatting
non-functional cleanup
backend-specific optimization with no generic contract change
prototype
```
```
new:
```
```text
formatting
non-functional cleanup
CUDA/NCCL-specific optimization with no generic contract change
prototype
```
```

- [ ] **Step 2: path-to-module.md 分类表加范围排除注**

Edit old:
```
| `docs/`, `.pyi`, or build files only (no logic, no tests) | interface-declaration/docs only |

## Note
```
new:
```
| `docs/`, `.pyi`, or build files only (no logic, no tests) | interface-declaration/docs only |

Scope note: test-only, docs-only, and non-CUDA-backend-only PRs are scope-excluded by the watch skill's §3.0.1 and never reach this table. The `docs/... only` row is effectively reachable only through `.pyi` / build-file-only PRs; a `.py` docstring-only change classifies as native code by path.

## Note
```

- [ ] **Step 3: SKILL.md §4 加横切条目**

Edit old:
```
- **PR change classification**: the `PR Change Classification` section of the §27 report format in `skills/validation-output-state.md`. Uses `reference/path-to-module.md`.
```
new:
```
- **PR change classification**: the `PR Change Classification` section of the §27 report format in `skills/validation-output-state.md`. Uses `reference/path-to-module.md`.
- **Scope exclusions**: test-only / non-CUDA-backend-only / docs-only PRs are cut at the §3.0 hard gate (`skills/scope-and-discovery.md` §3.0.1) — never analyzed, never persisted; they appear only in the report funnel and the Misc context list.
```

- [ ] **Step 4: 提交**

```bash
git add distributed-upstream-watch/skills/priority-and-action.md distributed-upstream-watch/reference/path-to-module.md distributed-upstream-watch/SKILL.md
git commit -m "feat(watch): align P3 examples, path-to-module scope note, SKILL.md §4 bullet for §3.0.1

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 5: README.md(中文,关键概念 + P3 行同步)

**Files:**
- Modify: `distributed-upstream-watch/README.md`

- [ ] **Step 1: 优先级模型 P3 行同步**

Edit old:
```
| **P3** | 文档、格式化、非功能性清理、后端专属优化 | 观察 |
```
new:
```
| **P3** | 格式化、非功能性清理、CUDA/NCCL 专属优化、原型 | 观察 |
```

- [ ] **Step 2: 关键概念新增"范围排除(§3.0.1)"小节**

Edit old:
```
完整条件清单与可选 Impact Score 公式见 `skills/priority-and-action.md`。

### NCCL-only 四问检查
```
new:
```
完整条件清单与可选 Impact Score 公式见 `skills/priority-and-action.md`。

### 范围排除(§3.0.1)

通过路径门(§3.0 成员资格)后,以下三类 PR 仍被剔除——不分析、不入 `state.json` / `pr_notes` / 报告正文,只出现在报告漏斗计数与 Misc 上下文列表:

| 类别 | 判定方式 | 边界 |
|------|----------|------|
| E1 测试类 | 纯路径:全部改动文件在 `test/` 或 `torch/testing/_internal/` 下 | 实现+测试成对的 PR 不受影响;纯测试 PR 全剔除 |
| E2 其他后端 | 路径模式 + 标签 + 内容判断:ROCm/HIP、XPU、MPS、MTIA、HPU 专属改动 | CUDA/NCCL/NVSHMEM、openreg/OOT、Gloo/MPI/UCC 保留;含通用契约改动即保留 |
| E3 文档类 | 纯路径:全部文件在 `docs/` 下或以 `.md` / `.rst` 结尾 | `.py` docstring-only 改动不算文档类 |

组合规则:只要有任何一个文件不属于 E1∪E2∪E3(通用路径、CUDA 路径等),PR 保留。剔除在 Stage C 执行(位于合入验证之前,被剔 PR 的合入状态未知)。规则自 2026-10-10 起从下一次扫描生效,历史报告与 `state.json` 不追溯。

### NCCL-only 四问检查
```

- [ ] **Step 3: 提交**

```bash
git add distributed-upstream-watch/README.md
git commit -m "docs(watch): README 范围排除(§3.0.1)小节与 P3 行同步

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 6: pta-adapt-agent task-planning.md(§2.4 + §6)

**Files:**
- Modify: `pta-adapt-agent/skills/task-planning.md`

- [ ] **Step 1: §2.4 增加范围排除条目**

Edit old:
```
- Unmerged PRs (`merge_commit_sha` null / closed-without-merge, e.g. `#191476`, `#182233`): per the Final Weekly Actions do-not-sync block they are not reported and not persisted; the scanner will pick them up if they ever merge. No row.
```
new:
```
- Unmerged PRs (`merge_commit_sha` null / closed-without-merge, e.g. `#191476`, `#182233`): per the Final Weekly Actions do-not-sync block they are not reported and not persisted; the scanner will pick them up if they ever merge. No row.
- Scope-excluded PRs (test-only / non-CUDA-backend-only / docs-only per the watch skill's §3.0.1) never become tasks — not even when a Final Weekly Actions legacy carry-over (Section 2.3) references them. Skip the row and record a skip note in the plan header (e.g. `skipped #<pr>: scope-excluded (§3.0.1)`).
```

- [ ] **Step 2: §6 自检清单加第 9 项**

Edit old:
```
8. Every held row (Section 2.6) carries gap evidence (the Final Weekly Actions `PTA_MASTER_TEST_GAP` token or `seen_prs.test_file_gap`); no gap-marked execution row sits in the execution queue; no held row was released without recorded human approval.
```
new:
```
8. Every held row (Section 2.6) carries gap evidence (the Final Weekly Actions `PTA_MASTER_TEST_GAP` token or `seen_prs.test_file_gap`); no gap-marked execution row sits in the execution queue; no held row was released without recorded human approval.
9. No scope-excluded PR (test-only / non-CUDA-backend-only / docs-only, watch §3.0.1) has a task row — including legacy carry-overs referenced by Final Weekly Actions; each skip is recorded as a skip note in the plan header.
```

- [ ] **Step 3: 提交**

```bash
git add pta-adapt-agent/skills/task-planning.md
git commit -m "feat(adapt-agent): task-planning §2.4/§6 skip scope-excluded PRs (§3.0.1)

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>"
```

---

### Task 7: 同步已安装副本 + 一致性自查

**Files:**
- Sync: `distributed-upstream-watch/` → `~/.claude/skills/distributed-upstream-watch/`(pta-adapt-agent 未安装,仅仓库内更新)

- [ ] **Step 1: 同步前查看漂移**

Run: `diff -rq "D:/Dataall/dev/Ascend/Skills-For-PTA-Efficiency/distributed-upstream-watch" "$HOME/.claude/skills/distributed-upstream-watch"`
Expected: 列出本计划改动的文件(scope-and-discovery.md / validation-output-state.md / priority-and-action.md / path-to-module.md / SKILL.md / README.md)为 differ(改前两树一致,改后仅这些差异)

- [ ] **Step 2: 复制同步**

Run: `cp -r "D:/Dataall/dev/Ascend/Skills-For-PTA-Efficiency/distributed-upstream-watch/." "$HOME/.claude/skills/distributed-upstream-watch/"`

- [ ] **Step 3: 同步后自查(期望无输出=一致)**

Run: `diff -rq "D:/Dataall/dev/Ascend/Skills-For-PTA-Efficiency/distributed-upstream-watch" "$HOME/.claude/skills/distributed-upstream-watch"`
Expected: 无输出

- [ ] **Step 4: 英文规则文件 CJK 自查(仓库惯例)**

Run:
```bash
python -c "
import pathlib, re
pat = re.compile('[\\u4e00-\\u9fff]')
files = [p for p in pathlib.Path('distributed-upstream-watch').rglob('*.md') if p.name != 'README.md']
files += [pathlib.Path('pta-adapt-agent/skills/task-planning.md')]
bad = [str(f) for f in files if pat.search(f.read_text(encoding='utf-8'))]
print(bad if bad else 'no CJK in English rule files')
"
```
Expected: `no CJK in English rule files`(§3.0.1 与 §27 的 `<Chinese>` 占位符不含 CJK 字符;README.md 已排除)

- [ ] **Step 5: §3.0.1 交叉引用一致性**

Run: `grep -rn "3.0.1" distributed-upstream-watch/ pta-adapt-agent/skills/task-planning.md`
Expected: 命中 scope-and-discovery.md(§3.0 clause 2、§3.0.1 定义、§3.1 三条、§5.1 Stage C)、validation-output-state.md(REPORT_STATUS/ExecSum/Scan Statistics/Misc/Classification/scan method)、path-to-module.md(scope note)、SKILL.md §4、README.md(小节)、task-planning.md §2.4/§6;无指向不存在章节的引用

- [ ] **Step 6: 全量验证器复跑(终检)**

Run: `python .pta_upstream_watch/verify_scope_exclusions.py`
Expected: `ALL PASS`(与 Task 1 相同输出)

- [ ] **Step 7: 汇总,等待用户确认 push**

不提交、不 push。向用户汇报:本地 commit 列表(含此前未 push 的 e753a67 spec commit)与同步结果;push 需用户确认后执行。

---

## Self-Review 记录

- **Spec 覆盖:** §3 判定规则 → Task 1(脚本)+ Task 2(§3.0/§3.0.1/§3.1/§3.4/§5.1);§4 一致性调整 → Task 3(§27 六处)+ Task 4(P3/path-to-module/SKILL);§5 文件清单 → Task 1-6 全覆盖(README 中文 → Task 5;task-planning → Task 6);§6 生效/同步 → Task 5(README 生效说明)+ Task 7;§7 验证方案 → Task 1 Step 1-4(离线复算)+ Task 7(规则一致性、同步自查)。§8 非目标未引入额外改动。
- **占位符扫描:** 无 TBD/TODO;所有编辑含完整 old/new 文本;所有代码块为可运行完整内容。
- **一致性:** 类别命名统一为 `test` / `backend` / `docs`(脚本)与"测试/其他后端/文档"(报告漏斗);`scope_exclusion` 返回值与验证器断言一致;`passed` 键语义收窄且 stage_d 消费点已核实。
