#!/usr/bin/env python3
"""Run pytest on NPU; emit JUnit XML + result JSON."""
import argparse, json, os, re, shlex, subprocess, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path

def run_cmd(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""

def sanitize_pythonpath(value):
    # The machine profile exports PYTHONPATH with a trailing separator
    # (".../site-packages:"), and an EMPTY PYTHONPATH entry aliases the
    # current directory. Invoked from the PTA repo root, that makes
    # `import torch_npu` resolve to the in-tree source tree (which has no
    # compiled _C extension) instead of the installed wheel, and torch's
    # backend autoload dies at collection with "ModuleNotFoundError: No
    # module named 'torch_npu._C'". Drop empty entries; keep the real
    # (CANN) paths.
    return os.pathsep.join(p for p in value.split(os.pathsep) if p)

def card_check(provider, min_cards):
    out = provider(["npu-smi", "info"])
    # One row per card in `npu-smi info` output: `| <idx> <name> <health> ...`.
    # The name is an alphanumeric product name (910B2, 310P3, HwNpu, ...) and
    # must contain a letter: chip sub-rows carry a bus-id (`0000:C1:00.0`,
    # contains ':') and the trailing process table carries `| <npu> <chip> |`
    # rows whose second column is a purely numeric chip index — neither is a
    # card row.
    return len(re.findall(r"^\s*\|\s*\d+\s+\d*[A-Za-z][0-9A-Za-z]*\s", out, re.MULTILINE)) >= min_cards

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
              "timeout": False, "resource_blocked": False, "junit": None, "crash": False}
    if args.dry_run:
        result["junit"] = str(Path(__file__).parent / "tests" / "fixtures" / "junit_sample.xml")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    elif args.wait_cards and not wait_for_cards(run_cmd, args.cards, timeout=600):
        result["resource_blocked"] = True
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    junit_dir = Path(args.junit_dir); junit_dir.mkdir(parents=True, exist_ok=True)
    junit = junit_dir / "junit_results.xml"
    # -P keeps `python -m` from prepending CWD to sys.path: run from the PTA
    # repo root, that entry resolves `import torch_npu` to the in-tree source
    # tree instead of the installed wheel (see sanitize_pythonpath).
    cmd = [sys.executable, "-P", "-m", "pytest", *shlex.split(args.tests),
           "--junitxml", str(junit), "-q", "--tb=line", *shlex.split(args.pytest_args)]
    env = os.environ.copy()
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = sanitize_pythonpath(env["PYTHONPATH"])
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, env=env)
        result["pytest_rc"] = cp.returncode
        result["junit"] = str(junit)
        if junit.exists():
            result.update(parse_junit(junit))
    except subprocess.TimeoutExpired:
        result["timeout"] = True
    # Crash guard: a non-zero pytest exit that produced no parsed testcases (e.g.
    # segfault/OOM/INTERNALERROR, or "no tests collected") must never be readable
    # as a clean pass — downstream rules (per-pr-iteration.md Section 5) key the
    # done-pass verdict off `crash` and the parsed `tests` list.
    if result.get("pytest_rc", 0) != 0 and not result["tests"]:
        result["crash"] = True

    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result

if __name__ == "__main__":
    main()
