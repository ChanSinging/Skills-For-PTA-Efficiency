import json, os, sys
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

# Same `npu-smi info` shape as test_env_check.REAL_NPU_SMI, trimmed to 2 cards:
# card rows carry the product name after the index; chip sub-rows leave that
# field empty (bus-id in the next column) and must not count.
NPU_SMI_2CARDS = """\
+---------------------------+---------------+
| NPU   Name                | Health        |
| Chip                      | Bus-Id        |
+===========================+===============+
| 0     910B2               | Alarm         |
| 0                         | 0000:C1:00.0  |
+===========================+===============+
| 1     910B2               | OK            |
| 0                         | 0000:C2:00.0  |
+===========================+===============+
| No running processes found in NPU 0        |
"""

def test_card_check_real_npu_smi_format():
    assert run_tests.card_check(lambda cmd, timeout=30: NPU_SMI_2CARDS, 2) is True
    assert run_tests.card_check(lambda cmd, timeout=30: NPU_SMI_2CARDS, 3) is False

# Same regression as test_env_check.NPU_SMI_WITH_PROCS: when other containers
# hold NPU contexts, the non-interactive `npu-smi info` output grows a process
# table whose `| <npu> <chip> |` rows carry a purely numeric chip index in the
# name column — they must not count as cards.
NPU_SMI_PROCS = """\
| NPU     Chip              | Process id    | Process name         | Memory(MB)             | PID in container        |
+===========================+===============+======================+========================+=========================+
| 0       0                 | 3238158       |                      | 2061                   | 1050838                 |
| 1       0                 | 3238159       |                      | 2061                   | 1050839                 |
| 2       0                 | 3238160       |                      | 2061                   | 1050840                 |
| 3       0                 | 3238161       |                      | 2061                   | 1050841                 |
"""

def test_card_check_ignores_process_table_rows():
    out = NPU_SMI_2CARDS + NPU_SMI_PROCS
    assert run_tests.card_check(lambda cmd, timeout=30: out, 2) is True
    assert run_tests.card_check(lambda cmd, timeout=30: out, 3) is False

def test_sanitize_pythonpath_strips_empty_entries():
    # Machine reality: the profile PYTHONPATH carries a trailing separator
    # (and sometimes a middle empty entry); an empty entry aliases CWD, and
    # from the PTA repo root the in-tree torch_npu/ shadows the installed
    # wheel — pytest then dies at collection with ModuleNotFoundError: No
    # module named 'torch_npu._C'. Real (CANN) entries must survive.
    dirty = os.pathsep.join(["/cann/a", "/cann/b", "", ""])
    assert run_tests.sanitize_pythonpath(dirty) == "/cann/a" + os.pathsep + "/cann/b"
    assert run_tests.sanitize_pythonpath("") == ""

def test_pytest_invocation_isolated_from_cwd(monkeypatch, tmp_path):
    # The child pytest must run with -P (no CWD prepend from `python -m`) and
    # a PYTHONPATH stripped of empty entries, so running from a repo root that
    # carries an in-tree torch_npu/ can never shadow the installed wheel.
    import subprocess
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("PYTHONPATH", "/cann/a" + os.pathsep)
    run_tests.main(["--tests", "x", "--junit-dir", str(tmp_path / "logs")])
    assert seen["cmd"][1] == "-P" and seen["cmd"][2:4] == ["-m", "pytest"]
    assert seen["env"]["PYTHONPATH"] == "/cann/a"

def test_wait_for_cards_respects_timeout():
    t0 = run_tests.time.time()
    ok = run_tests.wait_for_cards(lambda cmd, timeout=30: "", min_cards=1, timeout=0.2)
    assert ok is False and run_tests.time.time() - t0 >= 0.15

def test_dry_run_no_subprocess(monkeypatch, tmp_path):
    import subprocess
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append(a) or subprocess.CompletedProcess(a[0], 0, stdout="", stderr=""))
    r = run_tests.main(["--dry-run", "--tests", "x", "--junit-dir", str(tmp_path / "logs")])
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
