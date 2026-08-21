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

def test_pytest_crash_is_marked(monkeypatch, tmp_path):
    # pytest dies (segfault/OOM) with a non-zero exit and no junit produced:
    # the result must carry the crash marker and never look like a clean pass.
    import subprocess
    monkeypatch.setattr(subprocess, "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=""))
    r = run_tests.main(["--tests", "x", "--junit-dir", str(tmp_path / "logs")])
    assert r["pytest_rc"] == 1
    assert r["crash"] is True
    assert r["tests"] == []
    assert r["summary"] == {"pass": 0, "fail": 0, "skip": 0, "error": 0}

def test_pytest_rc5_no_tests_collected_is_a_crash(monkeypatch, tmp_path):
    # pytest exit 5 (no tests collected) must not read as a done-pass either.
    import subprocess
    junit_dir = tmp_path / "logs"
    monkeypatch.setattr(subprocess, "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 5, stdout="", stderr=""))
    r = run_tests.main(["--tests", "x", "--junit-dir", str(junit_dir)])
    assert r["pytest_rc"] == 5
    assert r["crash"] is True
    assert r["tests"] == []

def test_failing_tests_with_junit_are_not_a_crash(monkeypatch, tmp_path):
    # A normal failing run (rc 1) still parsed testcases from junit: it is a
    # failing run (fail > 0), not a crash.
    import shutil, subprocess
    junit_dir = tmp_path / "logs"
    junit_dir.mkdir(parents=True)
    shutil.copy(FIXTURE, junit_dir / "junit_results.xml")
    monkeypatch.setattr(subprocess, "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=""))
    r = run_tests.main(["--tests", "x", "--junit-dir", str(junit_dir)])
    assert r["pytest_rc"] == 1
    assert r["crash"] is False
    assert len(r["tests"]) == 3
    assert r["summary"]["fail"] == 1
