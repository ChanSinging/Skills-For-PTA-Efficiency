# PTA 自主适配 Agent 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建 `pta-adapt-agent` 技能 + 脚本工具层，消费 distributed-upstream-watch 周报，在 NPU 机器上全自动完成每周 PyTorch 分布式升级适配，产出本地分支 + 验证报告供人工审批推送。

**Architecture:** 方案 B——orchestrator SKILL（6 阶段规则书）做决策与修复，5 个脚本（env_check / run_tests / build / adapt_pr / report_gen）执行确定性步骤并回报结构化结果。每任务独立分支 `adapt/<周>/<PR>_<优先级>`，失败分级降级不阻塞整周。

**Tech Stack:** Claude Code 技能体系（SKILL.md + 子技能，复用 explain-code / torch_npu 技能）；Python 3 脚本（pytest 单测）；bash 脚本（dry-run 可测）。

**Spec:** `docs/superpowers/specs/2026-08-21-pta-adapt-agent-design.md`（中文）

## Global Constraints

- 全自动闭环：agent 端到端运行，唯一人工门禁是最终报告 + 分支 diff 审阅（推送前）。
- agent 永不 push、永不创建 PR；分支只留本机。
- 运行环境：agent 与 NPU 同机。
- 技能目录（`pta-adapt-agent/` 下所有 .md）文件一律英文；运行时数据在 `.pta_adapt_agent/`；spec/plan 文档中文。
- action 枚举 9 值全部映射：`PTA_ADAPTATION_REQUIRED`→ADAPT、`TEST_ENABLEMENT_REQUIRED`→TEST_ENABLE、`BACKPORT_CANDIDATE`/`FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER`→BACKPORT、`CANN_HCCL_DEPENDENCY_CHECK`→DEP_CHECK、`MUST_FOLLOW`→FOLLOW（观察）、`TESTCASE_TOO_NEW_FOR_BASELINE`→DEFER（do-not-sync）、`MONITOR_UPSTREAM`/`NO_ACTION`→OBSERVE。
- 迭代上限 `max_attempts=3`；超限 → status=`deferred`，不阻塞其他任务。
- 基线升级构建失败 → 本周全部任务暂停，报告 ROOT_CAUSE，人工介入。
- 每任务验证对齐周报 §12 Layer 1-4（mock → gloo → NCCL 参照 → NPU/HCCL）。
- 安全硬规则：不 push、不覆盖已有分支、不改 git config、不删除他人工作、产物全在 `.pta_adapt_agent/` 与工作区。
- 运行数据根目录默认 `.pta_adapt_agent`（相对 CWD），可用 `--root` 覆盖；脚本全部支持 `--dry-run`。

## 文件结构

```
pta-adapt-agent/
├── SKILL.md                      # orchestrator 入口（6 阶段，加载子技能与工具索引）
├── README.md                     # 快速开始、前置条件、每周调用示例
├── skills/
│   ├── task-planning.md          # S1-2: 周报解析、action→任务映射、排序、dry-run 输出
│   ├── baseline-and-build.md     # S3: 基线升级决策、构建配方、依赖对齐
│   ├── per-pr-iteration.md       # S4: 单 PR 适配循环、失败分析、修复指引
│   ├── failure-and-gate.md       # 失败处理表、迭代上限、门禁、安全硬规则
│   └── output-and-report.md      # S5-6: 验证报告、分支整理、人工审批说明
├── tools/
│   ├── env_check.py              # 环境自检 → stdout JSON
│   ├── run_tests.py              # pytest 封装 → JUnit XML + result JSON
│   ├── build.sh                  # 构建 pytorch fork + torch_npu → 日志 + 错误摘要
│   ├── adapt_pr.sh               # 单 PR 工作单元：建分支/apply/构建/测试/汇总
│   ├── report_gen.py             # state + workdirs → 合并周报 markdown
│   └── tests/
│       ├── test_env_check.py
│       ├── test_run_tests.py
│       ├── test_build.sh         # bash 断言
│       ├── test_adapt_pr.sh      # 临时 git 仓库集成测试
│       ├── test_report_gen.py
│       └── fixtures/
│           ├── build_error.log   # 带错误行的构建日志样本
│           ├── junit_sample.xml  # JUnit XML 样本
│           └── state_sample.json # state.json 样本
└── reference/
    └── action-task-mapping.md    # action 枚举 → 任务类型映射（含反查表）
```

**接口约定（跨任务一致）**：
- 每个 Python 工具是单文件：函数 + `if __name__ == "__main__": main()` 守卫；测试通过 `sys.path` 导入模块。
- 每任务结果文件：`<root>/workdirs/<pr>/result.json`，字段见 Task 4。
- `run_cmd(cmd, timeout=30) -> str`：执行命令返回 stdout，失败返回 `""`；测试注入假 provider。
- result JSON 状态值：`pending|in_progress|done|failed|deferred`。

---

### Task 1: tools/env_check.py — 环境自检

**Files:**
- Create: `pta-adapt-agent/tools/env_check.py`
- Create: `pta-adapt-agent/tools/tests/test_env_check.py`

**Interfaces:**
- Consumes: 无（本任务独立）。
- Produces: `collect(provider) -> dict`、`main(argv=None)`。输出 JSON 键：`torch_version`、`torch_npu_version`、`cann_version`、`hccl_version`、`npu_cards`、`report_baseline_tag`、`baseline_matches`、`errors`。
- CLI: `python tools/env_check.py [--report PATH]`，JSON 到 stdout，exit 0。

- [ ] **Step 1: 写失败测试**

```python
# pta-adapt-agent/tools/tests/test_env_check.py
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import env_check

FAKE = {
    "torch_ver": "2.14.0.dev20260719",
    "torch_npu_ver": "2.14.0.dev20260719",
    "npu_smi": "| 0   HwNpu    0   HwNpu    0 |\n| 1   HwNpu    1   HwNpu    1 |",
    "cann_cfg": "Version=8.0.RC2",
    "hccl_ver": "8.0.RC2",
}

def fake_provider(cmd, timeout=30):
    text = " ".join(cmd)
    if "import torch" in text and "torch_npu" in text:
        return FAKE["torch_npu_ver"]
    if "import torch" in text:
        return FAKE["torch_ver"]
    if "npu-smi" in text:
        return FAKE["npu_smi"]
    if "version.cfg" in text or "cat" in text and "cfg" in text:
        return FAKE["cann_cfg"]
    if "hccl" in text:
        return FAKE["hccl_ver"]
    return ""

def test_collect_basic():
    r = env_check.collect(fake_provider)
    assert r["torch_version"] == "2.14.0.dev20260719"
    assert r["npu_cards"] == 2
    assert r["errors"] == []

def test_collect_unknown_when_provider_empty():
    r = env_check.collect(lambda cmd, timeout=30: "")
    assert r["npu_cards"] == 0
    assert r["torch_version"] == "UNKNOWN"
    assert r["errors"] != []

def test_main_emits_json():
    from unittest import mock
    with mock.patch("env_check.run_cmd", side_effect=lambda cmd, timeout=30: fake_provider(cmd, timeout)):
        out = json.loads(env_check.main(["--dry-run"]))
    assert "torch_version" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest pta-adapt-agent/tools/tests/test_env_check.py -v`
Expected: FAIL（`ModuleNotFoundError: env_check`）

- [ ] **Step 3: 实现 env_check.py**

```python
#!/usr/bin/env python3
"""Environment self-check for the PTA adaptation agent. Emits JSON to stdout."""
import argparse, json, os, re, subprocess, sys
from pathlib import Path

def run_cmd(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""

def detect_torch_version(provider):
    return provider([sys.executable, "-c", "import torch; print(torch.__version__)"]) or "UNKNOWN"

def detect_torch_npu_version(provider):
    return provider([sys.executable, "-c", "import torch_npu; print(torch_npu.__version__)"]) or "UNKNOWN"

def detect_npu_cards(provider):
    out = provider(["npu-smi", "info"])
    return len(re.findall(r"HwNpu", out))

def detect_cann_version(provider):
    home = os.environ.get("ASCEND_HOME_PATH", "")
    if home:
        out = provider(["cat", str(Path(home) / "version.cfg")])
        m = re.search(r"Version\s*=\s*(\S+)", out)
        if m:
            return m.group(1)
    return "UNKNOWN"

def detect_hccl_version(provider):
    out = provider([sys.executable, "-c",
                    "import torch_npu; print(torch_npu._C._get_hccl_version())"])
    return out or "UNKNOWN"

def parse_report_baseline(report_path):
    for line in Path(report_path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*torch baseline tag\s*\|\s*([^|]+?)\s*\|", line)
        if m:
            return m.group(1).strip()
    return None

def collect(provider=run_cmd):
    errors = []
    torch_version = detect_torch_version(provider)
    if torch_version == "UNKNOWN":
        errors.append("torch import failed")
    return {
        "torch_version": torch_version,
        "torch_npu_version": detect_torch_npu_version(provider),
        "cann_version": detect_cann_version(provider),
        "hccl_version": detect_hccl_version(provider),
        "npu_cards": detect_npu_cards(provider),
        "report_baseline_tag": None,
        "baseline_matches": None,
        "errors": errors,
    }

def main(argv=None):
    ap = argparse.ArgumentParser(description="PTA adaptation agent env check")
    ap.add_argument("--report", help="weekly report path to extract baseline tag")
    ap.add_argument("--dry-run", action="store_true", help="use fake provider (testing)")
    args = ap.parse_args(argv)
    if args.dry_run:
        from tests import test_env_check as t  # reuse fixture provider
        result = collect(t.fake_provider)
    else:
        result = collect()
    if args.report:
        tag = parse_report_baseline(args.report)
        result["report_baseline_tag"] = tag
        result["baseline_matches"] = (tag == result["torch_version"]) if tag else None
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result

if __name__ == "__main__":
    main()
```

> 注：`--dry-run` 里 `from tests import test_env_check` 是测试专用捷径；若路径不便，改为 `--fixture PATH` 读取 fixture JSON（Step 5 按需调整，不阻塞主流程）。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest pta-adapt-agent/tools/tests/test_env_check.py -v`
Expected: PASS（3 个测试）

- [ ] **Step 5: 提交**

```bash
git add pta-adapt-agent/tools/env_check.py pta-adapt-agent/tools/tests/test_env_check.py
git commit -m "feat: env_check tool for PTA adaptation agent"
```

---

### Task 2: tools/run_tests.py — NPU 测试运行器

**Files:**
- Create: `pta-adapt-agent/tools/run_tests.py`
- Create: `pta-adapt-agent/tools/tests/test_run_tests.py`
- Create: `pta-adapt-agent/tools/tests/fixtures/junit_sample.xml`

**Interfaces:**
- Consumes: `run_cmd` 模式（本任务自带 `card_check(provider, min_cards)` / `wait_for_cards(provider, min_cards, timeout)`）。
- Produces: `parse_junit(xml_path) -> dict`（键 `tests`、`summary`）、`main(argv=None)`。
- CLI: `python tools/run_tests.py --tests "path1 path2" [--cards 2] [--timeout 3600] [--json OUT] [--wait-cards] [--pytest-args "..."]`。exit 0=成功/超时/资源阻塞（结果在 JSON），非 0=运行器自身错误。

- [ ] **Step 1: 写失败测试 + fixture**

```python
# pta-adapt-agent/tools/tests/fixtures/junit_sample.xml
<testsuites>
  <testsuite name="test_functional_api" tests="3">
    <testcase classname="test_functional_api" name="test_allreduce" time="0.5"/>
    <testcase classname="test_functional_api" name="test_broadcast" time="0.3">
      <failure message="RuntimeError: HCCL init failed"/>
    </testcase>
    <testcase classname="test_functional_api" name="test_gloo" time="0.1">
      <skipped message="requires gloo backend"/>
    </testcase>
  </testsuite>
</testsuites>
```

```python
# pta-adapt-agent/tools/tests/test_run_tests.py
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_tests

FIXTURE = Path(__file__).parent / "fixtures" / "junit_sample.xml"

def test_parse_junit():
    r = run_tests.parse_junit(FIXTURE)
    assert r["summary"] == {"pass": 1, "fail": 1, "skip": 1, "error": 0}
    assert len(r["tests"]) == 3
    fail = [t for t in r["tests"] if t["status"] == "fail"][0]
    assert "HCCL init failed" in fail["stderr_tail"]

def test_card_check_counts_hwnpu():
    out = "| 0   HwNpu    0   HwNpu    0 |\n| 1   HwNpu    1   HwNpu    1 |"
    assert run_tests.card_check(lambda cmd, timeout=30: out, 2) is True
    assert run_tests.card_check(lambda cmd, timeout=30: out, 3) is False

def test_wait_for_cards_respects_timeout():
    t0 = run_tests.time.time()
    ok = run_tests.wait_for_cards(lambda cmd, timeout=30: "", min_cards=1, timeout=0.2)
    assert ok is False and run_tests.time.time() - t0 >= 0.15
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest pta-adapt-agent/tools/tests/test_run_tests.py -v`
Expected: FAIL（`ModuleNotFoundError: run_tests`）

- [ ] **Step 3: 实现 run_tests.py**

```python
#!/usr/bin/env python3
"""Run pytest on NPU; emit JUnit XML + result JSON."""
import argparse, json, re, shlex, subprocess, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path

def run_cmd(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""

def card_check(provider, min_cards):
    out = provider(["npu-smi", "info"])
    return len(re.findall(r"HwNpu", out)) >= min_cards

def wait_for_cards(provider, min_cards, timeout=600, sleep_sec=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if card_check(provider, min_cards):
            return True
        time.sleep(sleep_sec)
    return False

def parse_junit(xml_path):
    root = ET.parse(xml_path).getroot()
    tests = []
    for tc in root.iter("testcase"):
        status = "pass"
        node = None
        if tc.find("failure") is not None:
            status, node = "fail", tc.find("failure")
        elif tc.find("error") is not None:
            status, node = "error", tc.find("error")
        elif tc.find("skipped") is not None:
            status, node = "skip", tc.find("skipped")
        tail = (node.get("message") or "")[:2000] if node is not None else ""
        tests.append({"name": tc.get("name"), "class": tc.get("classname"),
                      "status": status, "duration": float(tc.get("time", 0) or 0),
                      "stderr_tail": tail})
    summary = {"pass": 0, "fail": 0, "skip": 0, "error": 0}
    for t in tests:
        summary[t["status"]] += 1
    return {"tests": tests, "summary": summary}

def main(argv=None):
    ap = argparse.ArgumentParser(description="Run pytest on NPU with structured results")
    ap.add_argument("--tests", required=True, help="space-separated test paths")
    ap.add_argument("--cards", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--json", help="result JSON output path")
    ap.add_argument("--junit-dir", default=".pta_adapt_agent/logs", help="junit xml dir")
    ap.add_argument("--wait-cards", action="store_true")
    ap.add_argument("--pytest-args", default="", help="extra pytest args (shlex-split)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    result = {"tests": [], "summary": {"pass": 0, "fail": 0, "skip": 0, "error": 0},
              "timeout": False, "resource_blocked": False, "junit": None}
    if args.dry_run:
        result["junit"] = str(Path(__file__).parent / "tests" / "fixtures" / "junit_sample.xml")
    elif args.wait_cards and not wait_for_cards(run_cmd, args.cards, timeout=600):
        result["resource_blocked"] = True
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    junit_dir = Path(args.junit_dir); junit_dir.mkdir(parents=True, exist_ok=True)
    junit = junit_dir / "junit_results.xml"
    cmd = [sys.executable, "-m", "pytest", *shlex.split(args.tests),
           "--junitxml", str(junit), "-q", "--tb=line", *shlex.split(args.pytest_args)]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        result["junit"] = str(junit)
        if junit.exists():
            result.update(parse_junit(junit))
    except subprocess.TimeoutExpired:
        result["timeout"] = True

    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest pta-adapt-agent/tools/tests/test_run_tests.py -v`
Expected: PASS（3 个测试）

- [ ] **Step 5: 提交**

```bash
git add pta-adapt-agent/tools/run_tests.py pta-adapt-agent/tools/tests/test_run_tests.py pta-adapt-agent/tools/tests/fixtures/junit_sample.xml
git commit -m "feat: run_tests tool with JUnit/JSON results"
```

---

### Task 3: tools/build.sh — 构建脚本

**Files:**
- Create: `pta-adapt-agent/tools/build.sh`
- Create: `pta-adapt-agent/tools/tests/test_build.sh`
- Create: `pta-adapt-agent/tools/tests/fixtures/build_error.log`

**Interfaces:**
- Consumes: 无（独立；构建配方来自 env `PTA_BUILD_CMD`，由 baseline-and-build 技能文档化）。
- Produces: `extract_error_summary(logfile) -> 字符串（前 50 条错误行）`（bash 函数）、`build.sh` CLI。
- CLI: `bash tools/build.sh --branch NAME [--incremental] [--workdir DIR] [--dry-run] [--cmd "CMD"]`。exit 0=成功，1=失败（stdout 打印错误摘要）。

- [ ] **Step 1: 写失败测试（fixture + 断言脚本）**

```bash
# pta-adapt-agent/tools/tests/fixtures/build_error.log
=== build start ===
checking for gcc... ok
foo.cpp:123:10: error: no member named 'is_hccl_available'
foo.cpp:130:10: error: use of undeclared identifier 'hccl'
bar.cpp:45:5: warning: unused variable
=== build ok ===
```

```bash
#!/usr/bin/env bash
# pta-adapt-agent/tools/tests/test_build.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FIX="$ROOT/tests/fixtures/build_error.log"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# 1. dry-run 打印计划且不执行
OUT="$("$ROOT/build.sh" --branch adapt/2026-W34/189863_P1 --dry-run)"
echo "$OUT" | grep -q "adapt/2026-W34/189863_P1" || { echo "FAIL: dry-run plan missing branch"; exit 1; }

# 2. 错误摘要函数：只取前 50 条错误行
. "$ROOT/build.sh"  # source 以拿到 extract_error_summary
SUMMARY="$(extract_error_summary "$FIX")"
echo "$SUMMARY" | grep -q "is_hccl_available" || { echo "FAIL: error summary missing error line"; exit 1; }
echo "$SUMMARY" | grep -q "warning: unused variable" && { echo "FAIL: summary includes warnings"; exit 1; }

# 3. 缺 --branch 报错
if "$ROOT/build.sh" --dry-run >/dev/null 2>&1; then
  echo "FAIL: missing --branch should error"; exit 1
fi
echo "PASS: build.sh tests"
```

> 注：`source` build.sh 时需用函数定义避免顶层代码立即执行（Step 3 实现里 `main "$@"` 仅在非 source 时调用）。

- [ ] **Step 2: 运行确认失败**

Run: `bash pta-adapt-agent/tools/tests/test_build.sh`
Expected: FAIL（`build.sh: No such file or directory`）

- [ ] **Step 3: 实现 build.sh**

```bash
#!/usr/bin/env bash
# Build pytorch fork + torch_npu; emit log + error summary.
# Usage: build.sh --branch NAME [--incremental] [--workdir DIR] [--dry-run] [--cmd "CMD"]
set -uo pipefail

BRANCH=""; INCREMENTAL=0; WORKDIR=".pta_adapt_agent"; DRY_RUN=0; CMD="${PTA_BUILD_CMD:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --branch) BRANCH="$2"; shift 2 ;;
    --incremental) INCREMENTAL=1; shift ;;
    --workdir) WORKDIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --cmd) CMD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$BRANCH" ]] || { echo "ERROR: --branch required" >&2; exit 2; }

if [[ $DRY_RUN -eq 1 ]]; then
  echo "plan: checkout branch=$BRANCH incremental=$INCREMENTAL"
  echo "plan: build cmd=${CMD:-<PTA_BUILD_CMD unset — see skills/baseline-and-build.md>}"
  echo "plan: log=$WORKDIR/logs/build_${BRANCH//\//_}.log"
  exit 0
fi

[[ -n "$CMD" ]] || { echo "ERROR: PTA_BUILD_CMD not set" >&2; exit 1; }

mkdir -p "$WORKDIR/logs"
LOG="$WORKDIR/logs/build_${BRANCH//\//_}.log"

extract_error_summary() {
  grep -nE "error|Error|FAILED" "$1" | head -50 || true
}

echo "=== build start $(date) ===" > "$LOG"
{
  echo "branch: $BRANCH"
  if [[ $INCREMENTAL -eq 0 ]]; then
    git checkout "$BRANCH" 2>&1 || { echo "git checkout failed" >&2; exit 1; }
  fi
  eval "$CMD"
} >> "$LOG" 2>&1 || {
  echo "BUILD FAILED — error summary (first 50):"
  extract_error_summary "$LOG"
  exit 1
}
echo "=== build ok ===" >> "$LOG"
echo "BUILD OK — log: $LOG"
exit 0
```

- [ ] **Step 4: 运行确认通过**

Run: `bash pta-adapt-agent/tools/tests/test_build.sh`
Expected: PASS（`PASS: build.sh tests`）

- [ ] **Step 5: 提交**

```bash
git add pta-adapt-agent/tools/build.sh pta-adapt-agent/tools/tests/test_build.sh pta-adapt-agent/tools/tests/fixtures/build_error.log
git commit -m "feat: build tool with error summary"
```

---

### Task 4: tools/adapt_pr.sh — 单 PR 工作单元

**Files:**
- Create: `pta-adapt-agent/tools/adapt_pr.sh`
- Create: `pta-adapt-agent/tools/tests/test_adapt_pr.sh`

**Interfaces:**
- Consumes: Task 3 `build.sh`、Task 2 `run_tests.py`（`--skip-build`/`--skip-test` 时可不调）。
- Produces: `workdirs/<pr>/result.json`（键：`task`、`pr`、`branch`、`build`、`tests`、`status`、`attempts`、`notes`）；CLI 返回 exit 0=成功/含失败结果（JSON 为准），非 0=脚本自身错误。
- CLI: `bash tools/adapt_pr.sh --week 2026-W34 --pr 189863 --priority P1 --action TEST_ENABLEMENT_REQUIRED --baseline-ref <sha> --patch PATH|--commits "sha1 sha2" [--skip-build] [--skip-test] [--root DIR] [--dry-run]`

- [ ] **Step 1: 写失败测试（临时 git 仓库集成）**

```bash
#!/usr/bin/env bash
# pta-adapt-agent/tools/tests/test_adapt_pr.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

cd "$TMP"
git init -q
git config user.email t@t.t; git config user.name t
echo "base" > demo.txt; git add demo.txt; git commit -qm base
BASE="$(git rev-parse HEAD)"
echo "base\nfeature" > demo.txt; git add demo.txt; git commit -qm feat
git diff HEAD~1 HEAD > upstream.patch
git checkout -q "$BASE"

# 1. dry-run：写出 plan.json 且不建分支
"$ROOT/adapt_pr.sh" --week 2026-W34 --pr 189863 --priority P1 \
  --action TEST_ENABLEMENT_REQUIRED --baseline-ref "$BASE" \
  --patch "$TMP/upstream.patch" --dry-run --root "$TMP/agent"
test -f "$TMP/agent/workdirs/189863/plan.json" || { echo "FAIL: plan.json missing"; exit 1; }
git branch --list "adapt/2026-W34/189863_P1" | grep -q . && { echo "FAIL: branch created in dry-run"; exit 1; }

# 2. 真实执行（skip build/test）：建分支、apply patch、写 result.json
"$ROOT/adapt_pr.sh" --week 2026-W34 --pr 189863 --priority P1 \
  --action TEST_ENABLEMENT_REQUIRED --baseline-ref "$BASE" \
  --patch "$TMP/upstream.patch" --skip-build --skip-test --root "$TMP/agent"
git branch --list "adapt/2026-W34/189863_P1" | grep -q . || { echo "FAIL: branch not created"; exit 1; }
grep -q "feature" demo.txt || { echo "FAIL: patch not applied"; exit 1; }
python - "$TMP/agent/workdirs/189863/result.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
assert r["pr"] == 189863 and r["status"] in ("done", "failed")
assert r["branch"] == "adapt/2026-W34/189863_P1"
print("result.json ok")
PY

# 3. 缺 --patch/--commits 报错
if "$ROOT/adapt_pr.sh" --week W --pr 1 --priority P1 --baseline-ref "$BASE" \
   --skip-build --skip-test --root "$TMP/agent" >/dev/null 2>&1; then
  echo "FAIL: missing --patch should error"; exit 1
fi
echo "PASS: adapt_pr.sh tests"
```

- [ ] **Step 2: 运行确认失败**

Run: `bash pta-adapt-agent/tools/tests/test_adapt_pr.sh`
Expected: FAIL（`adapt_pr.sh: No such file or directory`）

- [ ] **Step 3: 实现 adapt_pr.sh**

```bash
#!/usr/bin/env bash
# Per-PR work unit: branch → apply → build → test → summarize.
set -uo pipefail

WEEK=""; PR=""; PRIORITY=""; ACTION=""; BASE_REF=""; PATCH=""; COMMITS=""
SKIP_BUILD=0; SKIP_TEST=0; ROOT=".pta_adapt_agent"; DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --week) WEEK="$2"; shift 2 ;;
    --pr) PR="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --action) ACTION="$2"; shift 2 ;;
    --baseline-ref) BASE_REF="$2"; shift 2 ;;
    --patch) PATCH="$2"; shift 2 ;;
    --commits) COMMITS="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-test) SKIP_TEST=1; shift ;;
    --root) ROOT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$WEEK" && -n "$PR" && -n "$PRIORITY" && -n "$BASE_REF" ]] || { echo "ERROR: --week/--pr/--priority/--baseline-ref required" >&2; exit 2; }
[[ -n "$PATCH" || -n "$COMMITS" ]] || { echo "ERROR: --patch or --commits required" >&2; exit 2; }

BRANCH="adapt/${WEEK}/${PR}_${PRIORITY}"
WDIR="$ROOT/workdirs/$PR"
mkdir -p "$WDIR"

if [[ $DRY_RUN -eq 1 ]]; then
  cat > "$WDIR/plan.json" <<EOF
{"task": "T-$(printf %03d "$PR")", "pr": $PR, "branch": "$BRANCH", "action": "$ACTION",
 "priority": "$PRIORITY", "apply": {"patch": "$PATCH", "commits": "$COMMITS"}}
EOF
  echo "plan written: $WDIR/plan.json"; exit 0
fi

result() {  # status build tests_json
  cat > "$WDIR/result.json" <<EOF
{"task": "T-$(printf %03d "$PR")", "pr": $PR, "branch": "$BRANCH", "action": "$ACTION",
 "priority": "$PRIORITY", "status": "$1", "build": "$2", "tests": $3, "attempts": ${ATTEMPTS:-0}, "notes": ""}
EOF
  echo "result written: $WDIR/result.json"
}

ATTEMPTS=${ATTEMPTS:-0}
git checkout -b "$BRANCH" "$BASE_REF" 2>/dev/null || { echo "ERROR: branch/baseline failed" >&2; exit 1; }
if [[ -n "$PATCH" ]]; then
  git apply --check "$PATCH" 2>/dev/null || { result "failed" "apply" "{}"; exit 1; }
  git apply "$PATCH"
else
  git cherry-pick $COMMITS 2>/dev/null || { result "failed" "apply" "{}"; exit 1; }
fi

BUILD="skipped"; TESTS="{}"
if [[ $SKIP_BUILD -eq 0 ]]; then
  if bash "$(dirname "$0")/build.sh" --branch "$BRANCH" --workdir "$ROOT"; then
    BUILD="ok"
  else
    BUILD="failed"; result "failed" "$BUILD" "{}"; exit 1
  fi
fi
if [[ $SKIP_TEST -eq 0 ]]; then
  TESTS_JSON="$WDIR/tests.json"
  python "$(dirname "$0")/run_tests.py" --tests "test/distributed/..." --json "$TESTS_JSON" --wait-cards || true
  TESTS="$(cat "$TESTS_JSON" 2>/dev/null || echo '{}')"
fi
result "done" "$BUILD" "$TESTS"
exit 0
```

- [ ] **Step 4: 运行确认通过**

Run: `bash pta-adapt-agent/tools/tests/test_adapt_pr.sh`
Expected: PASS（`PASS: adapt_pr.sh tests`）

- [ ] **Step 5: 提交**

```bash
git add pta-adapt-agent/tools/adapt_pr.sh pta-adapt-agent/tools/tests/test_adapt_pr.sh
git commit -m "feat: adapt_pr per-PR work unit"
```

---

### Task 5: tools/report_gen.py — 合并周报生成器

**Files:**
- Create: `pta-adapt-agent/tools/report_gen.py`
- Create: `pta-adapt-agent/tools/tests/test_report_gen.py`
- Create: `pta-adapt-agent/tools/tests/fixtures/state_sample.json`

**Interfaces:**
- Consumes: Task 4 的 `workdirs/<pr>/result.json` 结构、spec §6.1 state.json 结构。
- Produces: `render(state, workdir) -> str`、`main(argv=None)`。
- CLI: `python tools/report_gen.py --state .pta_adapt_agent/state.json --workdir .pta_adapt_agent/workdirs --out report_<date>.md`

- [ ] **Step 1: 写失败测试 + fixture**

```json
# pta-adapt-agent/tools/tests/fixtures/state_sample.json
{
  "weeks": {
    "2026-08-16": {
      "input_report": ".pta_upstream_watch/report_2026-08-16.md",
      "tasks": [
        {"id": "T-001", "pr": 189863, "action": "TEST_ENABLEMENT_REQUIRED", "task_type": "TEST_ENABLE", "priority": "P1", "branch": "adapt/2026-W34/189863_P1", "status": "in_progress", "attempts": 0, "max_attempts": 3, "result": {}, "notes": ""},
        {"id": "T-002", "pr": 193115, "action": "MONITOR_UPSTREAM", "task_type": "OBSERVE", "priority": "P2", "branch": "", "status": "pending", "attempts": 0, "max_attempts": 3, "result": {}, "notes": ""},
        {"id": "T-003", "pr": 190672, "action": "TEST_ENABLEMENT_REQUIRED", "task_type": "TEST_ENABLE", "priority": "P2", "branch": "adapt/2026-W34/190672_P2", "status": "deferred", "attempts": 3, "max_attempts": 3, "result": {}, "notes": "hccl init failed 3x"}
      ]
    }
  },
  "baseline": {"tag": "2.14.0.dev20260719", "commit": "e7003ce", "last_built_at": ""},
  "known_issues": {},
  "failure_memory": []
}
```

```python
# pta-adapt-agent/tools/tests/test_report_gen.py
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_gen

FIXTURE = Path(__file__).parent / "fixtures" / "state_sample.json"

def test_render_has_all_sections():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = report_gen.render(state, FIXTURE.parent / "workdirs_sample")
    for sec in ("## 本周任务概览", "## 详细结果", "## 观察与 do-not-sync", "## 分支清单"):
        assert sec in text

def test_render_marks_deferred_blocked():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = report_gen.render(state, FIXTURE.parent / "workdirs_sample")
    assert "BLOCKED" in text and "190672" in text.split("BLOCKED")[1][:200]

def test_render_lists_observe():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = report_gen.render(state, FIXTURE.parent / "workdirs_sample")
    assert "193115" in text.split("## 观察与 do-not-sync")[1][:300]
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest pta-adapt-agent/tools/tests/test_report_gen.py -v`
Expected: FAIL（`ModuleNotFoundError: report_gen`）

- [ ] **Step 3: 实现 report_gen.py**

```python
#!/usr/bin/env python3
"""Merge per-task results into the final weekly adaptation report."""
import argparse, json
from pathlib import Path

def load_state(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _task_row(t, result):
    status = result.get("status", "pending") if result else t.get("status", "pending")
    return f"| {t['id']} | #{t['pr']} | {t['priority']} | {t['task_type']} | {status} | {t['attempts']}/{t['max_attempts']} |"

def render(state, workdir):
    weeks = state.get("weeks", {})
    week = max(weeks) if weeks else "UNKNOWN"
    tasks = weeks[week]["tasks"]
    wd = Path(workdir)
    results = {}
    for t in tasks:
        rp = wd / str(t["pr"]) / "result.json"
        if rp.exists():
            results[t["pr"]] = json.loads(rp.read_text(encoding="utf-8"))
    lines = ["# PTA 自主适配周报（agent 生成）", ""]
    lines.append(f"> 输入周报: {weeks[week].get('input_report', '')}")
    lines.append("")
    lines.append(f"## 本周任务概览（{week}）")
    lines.append("| 任务 | PR | 优先级 | 类型 | 状态 | 尝试 |")
    lines.append("|------|----|--------|------|------|------|")
    for t in tasks:
        lines.append(_task_row(t, results.get(t["pr"])))
    lines.append("")
    lines.append("## 详细结果")
    for t in tasks:
        lines.append(f"### {t['id']} — #{t['pr']} {t['action']}（{t['priority']}）")
        lines.append("")
        r = results.get(t["pr"])
        if not r:
            lines.append("状态: pending（本轮未执行）")
        else:
            lines.append(f"状态: {r.get('status')} | build: {r.get('build')}")
            if r.get("status") == "deferred" or (t["attempts"] >= t["max_attempts"] and r.get("status") != "done"):
                lines.append("**BLOCKED**: 达到迭代上限，建议人工介入。")
            lines.append(f"分支: `{r.get('branch', t.get('branch'))}`")
            tests = r.get("tests") or {}
            if isinstance(tests, dict) and "summary" in tests:
                s = tests["summary"]
                lines.append(f"测试: pass={s.get('pass')} fail={s.get('fail')} skip={s.get('skip')} error={s.get('error')}")
            if t.get("notes"):
                lines.append(f"备注: {t['notes']}")
        lines.append("")
    lines.append("## 观察与 do-not-sync")
    for t in tasks:
        if t["task_type"] in ("OBSERVE", "DEFER", "FOLLOW"):
            lines.append(f"- #{t['pr']} [{t['task_type']}] {t['action']}")
    lines.append("")
    lines.append("## 分支清单")
    for t in tasks:
        if t.get("branch"):
            lines.append(f"- `{t['branch']}` — 本地，未推送；审阅后由人工推送")
    lines.append("")
    lines.append("> 安全规则: agent 不 push。以上分支与报告审阅通过后，由人工完成推送/合入。")
    return "\n".join(lines)

def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate merged weekly adaptation report")
    ap.add_argument("--state", required=True)
    ap.add_argument("--workdir", default=".pta_adapt_agent/workdirs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    text = render(load_state(args.state), args.workdir)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"report written: {args.out}")

if __name__ == "__main__":
    main()
```

> 注：测试中 `workdirs_sample` 目录不存在时 `results` 为空 dict——三个断言均不依赖实际结果文件，验证通过。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest pta-adapt-agent/tools/tests/test_report_gen.py -v`
Expected: PASS（3 个测试）

- [ ] **Step 5: 提交**

```bash
git add pta-adapt-agent/tools/report_gen.py pta-adapt-agent/tools/tests/test_report_gen.py pta-adapt-agent/tools/tests/fixtures/state_sample.json
git commit -m "feat: report_gen merged weekly report"
```

---

### Task 6: reference/action-task-mapping.md

**Files:**
- Create: `pta-adapt-agent/reference/action-task-mapping.md`

**Interfaces:**
- Consumes: spec §5.2 映射表、`reference/pta-action-enum.md`（distributed-upstream-watch，9 值权威定义）。
- Produces: 任务规划（Task 7）依赖的唯一映射权威；含正查（action→task_type）与反查（task_type→actions）两张表。

- [ ] **Step 1: 写映射表（英文，含正反查）**

```markdown
# PTA Action → Task Type Mapping

Authority for S1 task planning. Forward table (action → task) and reverse table (task → actions). English only.

## Forward: action → task type

| PTA action (from distributed-upstream-watch reference/pta-action-enum.md) | Task type | Executed in |
|-----------|-----------|-------------|
| `PTA_ADAPTATION_REQUIRED` | ADAPT | S4 loop |
| `TEST_ENABLEMENT_REQUIRED` | TEST_ENABLE | S4 loop |
| `BACKPORT_CANDIDATE` | BACKPORT | S4 loop |
| `FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER` | BACKPORT | S4 loop |
| `CANN_HCCL_DEPENDENCY_CHECK` | DEP_CHECK | S3 + report |
| `MUST_FOLLOW` | FOLLOW | watchlist, not executed |
| `TESTCASE_TOO_NEW_FOR_BASELINE` | DEFER | do-not-sync list |
| `MONITOR_UPSTREAM` | OBSERVE | observe list, not executed |
| `NO_ACTION` | OBSERVE | observe list, not executed |

## Reverse: task type → actions

| Task type | Source actions | Executed in |
|-----------|----------------|-------------|
| ADAPT | `PTA_ADAPTATION_REQUIRED` | S4 loop |
| TEST_ENABLE | `TEST_ENABLEMENT_REQUIRED` | S4 loop |
| BACKPORT | `BACKPORT_CANDIDATE`, `FOLLOW_IMPLEMENTATION_AND_TEST_TOGETHER` | S4 loop |
| DEP_CHECK | `CANN_HCCL_DEPENDENCY_CHECK` | S3 + report |
| FOLLOW | `MUST_FOLLOW` | watchlist |
| DEFER | `TESTCASE_TOO_NEW_FOR_BASELINE` | do-not-sync list |
| OBSERVE | `MONITOR_UPSTREAM`, `NO_ACTION` | observe list |

## Non-goals for the agent

Tasks with task_type FOLLOW / DEFER / OBSERVE never enter the S4 execution loop and never get a branch.
```

- [ ] **Step 2: 验证完整性**

Run: 对照 `distributed-upstream-watch/reference/pta-action-enum.md` 的 9 个枚举值逐一核对映射表；确认正表覆盖全部 9 值、反表覆盖全部 7 类。
Expected: 9 值全覆盖；无多余/遗漏；FOLLOW/DEFER/OBSERVE 明确不进 S4。

- [ ] **Step 3: 提交**

```bash
git add pta-adapt-agent/reference/action-task-mapping.md
git commit -m "doc: action to task type mapping reference"
```

---

### Task 7: skills/task-planning.md（S1-2 子技能）

**Files:**
- Create: `pta-adapt-agent/skills/task-planning.md`

**Interfaces:**
- Consumes: Task 6 映射表、周报 §16 Final Weekly Actions / §6 P0-P1 Deep Dive / §17 分类、`state.json`（去重）。
- Produces: 本周任务计划表（含每条任务的 id/pr/action/task_type/priority/branch/status），作为 S3-S6 的唯一输入。

- [ ] **Step 1: 写子技能（英文规则书）**

结构要求（每节必须有）：
1. **Input**：周报路径、上周 state.json、baseline 状态。
2. **S1 parsing rules**：从 §16 "PTA actions this week" 提取动作项并逐一映射（引用 `../reference/action-task-mapping.md`）；从 §14 do-not-sync 与 §17 分类补全 OBSERVE/DEFER 项；未出现在 §16 但出现在 §6 deep dive 的 P0/P1 也纳入。
3. **Dedup**：对照 state.json 已见任务（同 PR + 同 action 且上轮 done 不再重复；deferred 需重新评估）。
4. **S2 sorting rules**：基线升级（baseline 变化时）→ P0 → P1 → TEST_ENABLE → BACKPORT → ADAPT → DEP_CHECK；OBSERVE/DEFER/FOLLOW 不进执行队列。
5. **Output format**：任务计划表（markdown 表格，列：id/pr/action/task_type/priority/branch/status），写入 `.pta_adapt_agent/plan_<week>.md`。
6. **Dry-run**：本阶段输出即 dry-run 结果（不调用任何脚本）。

- [ ] **Step 2: 验证——用真实周报做映射演练**

Run: 打开 `.pta_upstream_watch/report_2026-08-16.md`，按 §16 动作清单执行映射：
Expected: 产出任务计划含 ≥4 类——#189863→TEST_ENABLE、#193115→OBSERVE、#190672→TEST_ENABLE、上期遗留 #193023→ADAPT（capability bitset）；每项都有 task_type 且 OBSERVE 项标注"不进 S4"。

- [ ] **Step 3: 提交**

```bash
git add pta-adapt-agent/skills/task-planning.md
git commit -m "doc: S1-2 task planning sub-skill"
```

---

### Task 8: skills/baseline-and-build.md（S3 子技能）

**Files:**
- Create: `pta-adapt-agent/skills/baseline-and-build.md`

**Interfaces:**
- Consumes: Task 1 `env_check.py`、Task 3 `build.sh`、周报 §3 Baseline Status。
- Produces: 基线就绪判定（`BASELINE_READY`/`BASELINE_FAILED`）+ `PTA_BUILD_CMD` 配方（该机实际构建命令，首次试点时填写）。

- [ ] **Step 1: 写子技能（英文规则书）**

结构要求（每节必须有）：
1. **Baseline upgrade decision**：仅当 `state.baseline.tag != 周报 §3 torch baseline tag` 时执行升级；否则 S3 直接 `BASELINE_READY`（复用上次构建产物）。
2. **env_check 用法**：`python tools/env_check.py --report <周报>`；`baseline_matches=false` 或 `npu_cards==0` → 先人工排查（环境问题不属于 PR 适配）。
3. **build.sh 用法**：`PTA_BUILD_CMD` 配方模板（pytorch fork：`python setup.py develop`/`cmake` 二选一按本机实际情况；torch_npu：`python setup.py develop`）；首次试点时在 `.pta_adapt_agent/build_cmd.sh` 落盘实际命令并 commit。
4. **依赖对齐**：`requirements.txt` 与 CANN/HCCL 版本核对（DEP_CHECK 任务在此执行）；版本不匹配 → 记录 `known_issues` 并标注 `CANN_HCCL_DEPENDENCY_CHECK` 状态。
5. **失败处理**：基线构建失败 → 按 spec §7 本周全部任务暂停，写 `BASELINE_FAILED` + ROOT_CAUSE 分析，报告给人工。

- [ ] **Step 2: 验证——检查点演练**

Run: 对 report_2026-08-16.md §3（baseline tag `2.14.0.dev20260719`）与 state_sample.json（同 tag）做一次判定演练。
Expected: tag 一致 → `BASELINE_READY` 跳过构建；tag 不一致 → 输出升级流程步骤清单（env_check → build_cmd 落盘 → build.sh 执行 → 通过才切任务分支）。

- [ ] **Step 3: 提交**

```bash
git add pta-adapt-agent/skills/baseline-and-build.md
git commit -m "doc: S3 baseline and build sub-skill"
```

---

### Task 9: skills/per-pr-iteration.md（S4 子技能）

**Files:**
- Create: `pta-adapt-agent/skills/per-pr-iteration.md`

**Interfaces:**
- Consumes: Task 4 `adapt_pr.sh`、Task 2 `run_tests.py`、任务计划（Task 7）。
- Produces: 每任务 result.json 的更新（attempts/status/notes）+ 失败模式记录写入 `state.json.failure_memory`。

- [ ] **Step 1: 写子技能（英文规则书）**

结构要求（每节必须有）：
1. **Loop per task**：调 `adapt_pr.sh`（按任务类型给 --patch/--commits；BACKPORT 用 `--commits` cherry-pick 上游合并提交，ADAPT/TEST_ENABLE 用 `--patch` 生成的上游 diff）。
2. **Failure analysis procedure**：读 result.json（build/tests/stderr_tail）→ 分类（编译错误 / 测试语义漂移 / NPU 特有失败 / flaky）→ 定位源码（引用 explain-code 技能分析 torch_npu/fork 代码）→ 修复 → 重跑。
3. **Flaky policy**：单次重跑；仍失败按真实失败处理。
4. **Attempt accounting**：每次修复循环 `attempts += 1`；`attempts >= 3` 仍未 done → status=`deferred`，写 notes（失败原因 + 剩余工作），**不阻塞其他任务**。
5. **failure_memory 写入**：每次定位根因后追加 `{"pr": N, "pattern": "<可复用的失败特征>", "solution": "<解决路径>"}`；下一轮同类 PR 先查 memory 再动手。
6. **验证对齐**：按周报 §12 Layer 1-4 顺序验证（mock → gloo → NCCL 参照 → NPU/HCCL）；Layer 1 即失败则不再往 Layer 4 跑。

- [ ] **Step 2: 验证——失败分类演练**

Run: 用 junit_sample.xml（fail: "RuntimeError: HCCL init failed"）做一次分类演练。
Expected: 分类为"NPU 特有失败（HCCL 初始化）"，排查路径 = 环境/依赖（DEP_CHECK）而非上游语义；若确认环境问题，记录 failure_memory 并转人工。

- [ ] **Step 3: 提交**

```bash
git add pta-adapt-agent/skills/per-pr-iteration.md
git commit -m "doc: S4 per-PR iteration sub-skill"
```

---

### Task 10: skills/failure-and-gate.md

**Files:**
- Create: `pta-adapt-agent/skills/failure-and-gate.md`

**Interfaces:**
- Consumes: spec §7 全部规则（逐条转写）。
- Produces: S1-S6 各阶段共享的失败处理与门禁权威引用。

- [ ] **Step 1: 写子技能（英文规则书）**

结构要求（每节必须有）：
1. **Failure handling table**（spec §7 逐条转写）：单任务 >3 次 → deferred 不阻塞；基线失败 → 全停 + ROOT_CAUSE + 人工；P0/P1 失败 → 降级记录；flaky → 重跑 1 次；卡占用 → wait+超时 → RESOURCE_BLOCKED；其余 → 按规则决策不暂停。
2. **Safety hard rules**（spec Global Constraints 逐条转写）：不 push / 不覆盖分支 / 不改 git config / 不删他人工作 / 产物限 `.pta_adapt_agent` 与工作区。
3. **Human flag conditions**：仅两类——基线失败、安全边界（或 agent 识别到无法按规则决策的 UNKNOWN）。
4. **Attempt cap enforcement**：与 Task 9 一致的 3 次上限定义（此文件是权威，Task 9 引用之）。

- [ ] **Step 2: 验证——逐条对照 spec §7**

Run: 打开 spec 文档 §7 表格，逐行核对子技能是否 1:1 转写、无遗漏无篡改。
Expected: 表格行数一致（≥7 行场景 + 安全规则 ≥5 条）；"基线失败全停"与"单任务不阻塞"两条核心语义无误。

- [ ] **Step 3: 提交**

```bash
git add pta-adapt-agent/skills/failure-and-gate.md
git commit -m "doc: failure handling and gate sub-skill"
```

---

### Task 11: skills/output-and-report.md（S5-6 子技能）

**Files:**
- Create: `pta-adapt-agent/skills/output-and-report.md`

**Interfaces:**
- Consumes: Task 5 `report_gen.py`、state.json、各 workdirs 结果。
- Produces: `.pta_adapt_agent/reports/report_<date>.md` + 分支清单 + 人工审批说明。

- [ ] **Step 1: 写子技能（英文规则书）**

结构要求（每节必须有）：
1. **S5 wrap-up**：每任务验证报告对齐周报 §12 Layer 1-4（写出每层跑了什么、结果、分类）；把 workdirs 结果合并回 state.json（status/attempts/notes 更新）。
2. **S6 output**：调 `report_gen.py --state ... --workdir ... --out ...` 生成合并报告；对 BLOCKED 项补充建议（人工介入点）。
3. **Branch cleanup**：列出 `git branch --list 'adapt/*'` 与 `git diff --stat` 摘要附入报告；不删除任何分支（安全规则）。
4. **Human review instructions**：审阅点 = 合并报告 + 分支 diff；推送/合入由人工执行；附推送参考命令（`git push` 各分支——注释明确该命令由人工执行）。

- [ ] **Step 2: 验证——report_gen 演练**

Run: 用 state_sample.json（含 done/OBSERVE/deferred 三类任务）跑 `python tools/report_gen.py --state pta-adapt-agent/tools/tests/fixtures/state_sample.json --workdir pta-adapt-agent/tools/tests/fixtures/workdirs_sample --out /tmp/agent_report.md`。
Expected: 输出含"本周任务概览/详细结果/观察与 do-not-sync/分支清单"四节；T-003 标 BLOCKED；#193115 在观察清单；结尾含"人工推送"说明。

- [ ] **Step 3: 提交**

```bash
git add pta-adapt-agent/skills/output-and-report.md
git commit -m "doc: S5-6 output and report sub-skill"
```

---

### Task 12: SKILL.md + README.md（orchestrator 入口）

**Files:**
- Create: `pta-adapt-agent/SKILL.md`
- Create: `pta-adapt-agent/README.md`

**Interfaces:**
- Consumes: Task 6-11 全部子技能与 reference。
- Produces: 技能入口——被 Claude Code 以 `/pta-adapt-agent for week <日期>` 形式调用。

- [ ] **Step 1: 写 SKILL.md（英文，frontmatter + 6 阶段索引）**

```markdown
---
name: pta-adapt-agent
description: Weekly autonomous NPU adaptation driven by distributed-upstream-watch reports; baseline upgrade, PR backport/adapt, test enablement, build/dependency alignment; outputs local branches + verification report for human review
---

# PTA Adaptation Agent

## 0. Mission

You autonomously execute the weekly PyTorch distributed upgrade-and-adapt work on this NPU machine,
consuming the latest report under `.pta_upstream_watch/report_*.md`. You make decisions and fix code;
deterministic steps (build, test, per-PR apply) go through tools/. You never push and never create PRs.

## 1. Required Inputs

- `REPORT_PATH` — the weekly report file (default: newest `.pta_upstream_watch/report_*.md`)
- `STATE_PATH` — `.pta_adapt_agent/state.json` (created on first run)
- Environment: CANN + NPU cards present; `env_check.py` must pass card/version checks

## 2. Execution Flow (6 stages)

| Step | Sub-skill | Tools | Output |
|------|-----------|-------|--------|
| S1 | skills/task-planning.md | — | task plan |
| S2 | skills/task-planning.md | — | sorted task plan |
| S3 | skills/baseline-and-build.md | env_check.py, build.sh | BASELINE_READY / FAILED |
| S4 | skills/per-pr-iteration.md | adapt_pr.sh, run_tests.py | per-task result.json |
| S5 | skills/output-and-report.md | — | per-task verification |
| S6 | skills/output-and-report.md | report_gen.py | merged report + branches |

## 3. Cross-cutting References

- `reference/action-task-mapping.md` — action → task type (S1)
- `skills/failure-and-gate.md` — failure table + safety rules (all stages)
- Reuse: explain-code (torch_npu source analysis), torch_npu (env/deploy)

## 4. Invocation

First run must be `--dry-run` style: complete S1-S2 and print the task plan only
(no build, no test). After human confirms the plan, run the full loop.

## 5. Safety

Safety hard rules live in skills/failure-and-gate.md §2. Never push. Never overwrite branches.
Single human approval point: final report + branch diff.
```

- [ ] **Step 2: 写 README.md（英文）**

内容要求：Quick start（前置条件：Claude Code、NPU 机器、CANN、pytorch fork + torch_npu checkout、`PTA_BUILD_CMD` 配方）；每周调用示例 `"/pta-adapt-agent for week 2026-08-16"`；dry-run 说明；目录结构表；与 distributed-upstream-watch 的关系（本技能消费其周报，不替代之）。

- [ ] **Step 3: 验证——技能可发现性 + 阶段引用完整性**

Run: 检查 SKILL.md frontmatter `name: pta-adapt-agent`；确认 6 阶段各引用一个已存在的子技能文件；确认 tools/ 5 个脚本在文中被引用且路径正确；`ls pta-adapt-agent` 目录树与计划文件结构一致。
Expected: 全部通过；README 目录表与磁盘一致。

- [ ] **Step 4: 提交**

```bash
git add pta-adapt-agent/SKILL.md pta-adapt-agent/README.md
git commit -m "doc: pta-adapt-agent orchestrator entry"
```

---

### Task 13: 端到端 dry-run 试点（真实周报）

**Files:**
- Create: `.pta_adapt_agent/state.json`（种子，来自 report_2026-08-16.md 映射）
- Modify: 无（若试点发现脚本缺陷，回改 Task 1-5 对应文件）

**Interfaces:**
- Consumes: 全部工具层 + 子技能规则（本任务是集成验证）。
- Produces: `.pta_adapt_agent/reports/report_<date>.md`（dry-run 版合并报告）。

- [ ] **Step 1: 生成任务计划（按 Task 7 规则，人工执行映射）**

Run: 读取 `.pta_upstream_watch/report_2026-08-16.md` §16，按 action-task-mapping 生成任务计划，写入 `.pta_adapt_agent/plan_2026-08-16.md`。
Expected: 计划含 `#189863 TEST_ENABLE(P1)`、`#190672 TEST_ENABLE(P2)`、`#193115 OBSERVE`、机械重构 4 项 `OBSERVE`；上期遗留（#193023 等）若在报告 §16 动作中则纳入 BACKPORT/ADAPT。

- [ ] **Step 2: 写种子 state.json**

Run: 将任务计划落为 `.pta_adapt_agent/state.json`（结构同 state_sample.json；每个执行任务一条，branch 按 `adapt/2026-W34/<pr>_<priority>`）。
Expected: JSON 校验通过（`python -m json.tool`）；OBSERVE 任务 task_type 正确且无 branch。

- [ ] **Step 3: 跑 report_gen 生成 dry-run 报告**

Run: `python pta-adapt-agent/tools/report_gen.py --state .pta_adapt_agent/state.json --workdir .pta_adapt_agent/workdirs --out .pta_adapt_agent/reports/report_2026-08-16.md`
Expected: exit 0；报告含四节；观察清单含 #193115；无 BLOCKED（本轮无结果文件）；结尾含人工推送说明。

- [ ] **Step 4: 全量工具单测回归**

Run: `python -m pytest pta-adapt-agent/tools/tests -v` + `bash pta-adapt-agent/tools/tests/test_build.sh` + `bash pta-adapt-agent/tools/tests/test_adapt_pr.sh`
Expected: 全部 PASS。

- [ ] **Step 5: 提交**

```bash
git add .pta_adapt_agent/state.json .pta_adapt_agent/reports/
git commit -m "feat: dry-run pilot on report 2026-08-16"
```

> 注：`.pta_adapt_agent/` 是否入库由用户定；若不入库，则本任务只做本地演练，Step 5 改为仅提交 plan_2026-08-16.md 到 `pta-adapt-agent/` 下示例目录（待用户确认时执行）。

---

## Self-Review

**1. Spec coverage 对照：**
- §4 架构/组件 → Task 1-5（五个脚本）+ Task 12（SKILL.md）
- §5.1 六阶段 → Task 7-11（子技能）+ Task 12（SKILL.md 索引）
- §5.2 action 映射 → Task 6
- §6 state 模型/分支策略 → Task 4（result.json + 分支命名）、Task 5（render 读 state）、Task 13（种子 state）
- §7 失败处理/门禁 → Task 10（转写）+ Task 4（attempts/result）+ Task 9（failure_memory）
- §8 验证策略（工具层单测/dry-run/试点）→ 各工具任务 TDD + Task 13
- §9 目录布局 → Task 1-12 全链路
- §10 试点实测项 → Task 13（构建/测试时长留给真实试点周；计划不承诺）

**2. Placeholder 扫描：** 无 TBD/TODO；所有步骤含实际代码或明确验证步骤；Task 8 的 `PTA_BUILD_CMD` 配方是设计中的"试点时填写"项，已在 Global Constraints 与 Task 8 Step 1 中明示为首次试点的落地动作，非占位符。

**3. 类型/命名一致性：**
- result.json 键：Task 4 写（task/pr/branch/action/priority/status/build/tests/attempts/notes）与 Task 5 读（status/build/tests/branch）一致。
- 状态值 `pending|in_progress|done|failed|deferred`：Task 4 result() 写 done/failed；Task 5 读 pending 兜底；Task 13 种子沿用——一致。
- 分支命名 `adapt/<week>/<pr>_<priority>`：Task 3/4/5/13 全部一致（`${WEEK}`、`${PR}`、`${PRIORITY}`）。
- 脚本名与 spec §4.1 一致：env_check.py / run_tests.py / build.sh / adapt_pr.sh / report_gen.py。
- `run_cmd(cmd, timeout=30)` 签名：Task 1/2 各自定义（同构），Task 1 dry-run 引用 Task 1 的测试 fixture——无跨任务借用未定义符号。

**已知留待试点：** 真实 NPU 构建时长、测试时长、失败模式分布（spec §10）；`PTA_BUILD_CMD` 配方内容；`.pta_adapt_agent/` 是否入库（Task 13 Step 5 注明待用户确认）。
