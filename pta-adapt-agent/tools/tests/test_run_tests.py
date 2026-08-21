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

def test_dry_run_no_subprocess(monkeypatch):
    import subprocess
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append(a) or subprocess.CompletedProcess(a[0], 0, stdout="", stderr=""))
    r = run_tests.main(["--dry-run", "--tests", "x", "--junit-dir", "should_not_exist"])
    assert calls == []
    assert r["junit"].endswith("junit_sample.xml")
