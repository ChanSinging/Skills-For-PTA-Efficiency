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

# Real `npu-smi info` shape (npu-smi 26.0.rc1, 910B2 machine): card rows carry
# the product name after the index; chip sub-rows leave that field EMPTY and put
# the bus-id (0000:C1:00.0) in the next column, so only card rows match. Header
# rows ("NPU   Name"), separator lines, and the process-table tail must not
# count either.
REAL_NPU_SMI = """\
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)             Temp(C)                 Hugepages-Usage(page)   |
| Chip                      | Bus-Id        | AICore(%)            Memory-Usage(MB)        HBM-Usage(MB)           |
+===========================+===============+======================================================================+
| 0     910B2               | Alarm         | 134.9                50                      0    / 0                |
| 0                         | 0000:C1:00.0  | 0                    0    / 0                3447 / 65536            |
+===========================+===============+======================================================================+
| 1     910B2               | OK            | 95.2                 47                      0    / 0                |
| 0                         | 0000:C2:00.0  | 0                    0    / 0                3448 / 65536            |
+===========================+===============+======================================================================+
| 2     910B2               | OK            | 90.0                 49                      0    / 0                |
| 0                         | 0000:81:00.0  | 0                    0    / 0                3455 / 65536            |
+===========================+===============+======================================================================+
| No running processes found in NPU 0                                                                              |
+===========================+===============+======================================================================+
"""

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

def test_detect_npu_cards_real_npu_smi_format():
    # 3 card rows, not 6 (chip sub-rows), not 5+ (headers / process tail).
    assert env_check.detect_npu_cards(lambda cmd, timeout=30: REAL_NPU_SMI) == 3

def test_detect_npu_cards_product_name_agnostic():
    # Card names are product names (910B2, 310P3, HwNpu, ...) — never assume one.
    out = "| 0     310P3    | OK |\n| 1     910B2    | OK |"
    assert env_check.detect_npu_cards(lambda cmd, timeout=30: out) == 2

# When other containers hold NPU contexts, `npu-smi info` (run non-interactively,
# e.g. via subprocess) appends a per-card process table whose rows look like
# `| 0       0                 | 3238158       | ...` — the second column is a
# purely numeric chip index, not a product name. Those rows must not count as
# cards (observed inflating npu_cards 8 -> 16 on a shared machine).
NPU_SMI_WITH_PROCS = """\
+-----------------------------------------------------------------------------------------------------+
| NPU     Chip              | Process id    | Process name         | Memory(MB)             | PID in container        |
+===========================+===============+======================+========================+=========================+
| 0       0                 | 3238158       |                      | 2061                   | 1050838                 |
| 1       0                 | 3238159       |                      | 2061                   | 1050839                 |
| 2       0                 | 3238160       |                      | 2061                   | 1050840                 |
| 3       0                 | 3238161       |                      | 2061                   | 1050841                 |
| 4       0                 | 3238162       |                      | 2061                   | 1050842                 |
| 5       0                 | 3238163       |                      | 2061                   | 1050843                 |
| 6       0                 | 3238164       |                      | 2061                   | 1050844                 |
| 7       0                 | 3238165       |                      | 2061                   | 1050845                 |
+===========================+===============+======================+========================+=========================+
"""

def test_detect_npu_cards_ignores_process_table_rows():
    # Card table + trailing process table: 2 cards, not 2 + 8 process rows.
    out = REAL_NPU_SMI + NPU_SMI_WITH_PROCS
    assert env_check.detect_npu_cards(lambda cmd, timeout=30: out) == 3

def test_collect_unknown_when_provider_empty():
    r = env_check.collect(lambda cmd, timeout=30: "")
    assert r["npu_cards"] == 0
    assert r["torch_version"] == "UNKNOWN"
    assert r["errors"] != []

def test_strip_local_segment():
    # The aarch64 nightly wheel reports "2.14.0.dev20260719+cpu" for baseline
    # tag "2.14.0.dev20260719" — the +cpu local segment is a build tag, not a
    # different release.
    assert env_check.strip_local_segment("2.14.0.dev20260719+cpu") == "2.14.0.dev20260719"
    assert env_check.strip_local_segment("2.14.0.dev20260719") == "2.14.0.dev20260719"
    assert env_check.strip_local_segment("2.15.0.dev20260902+cpu") == "2.15.0.dev20260902"
    assert env_check.strip_local_segment("UNKNOWN") == "UNKNOWN"

def test_main_baseline_matches_ignores_local_segment(tmp_path):
    # Real report row shape: tag with a parenthetical annotation; real wheel
    # version carries the +cpu local segment. baseline_matches must be True.
    report = tmp_path / "report.md"
    report.write_text(
        "| torch baseline tag | 2.14.0.dev20260719(requirements.txt 固定) |\n",
        encoding="utf-8",
    )
    from unittest import mock

    def provider(cmd, timeout=30):
        text = " ".join(cmd)
        if "import torch_npu" in text:
            return "2.14.0.dev20260719+git5598d29"
        if "import torch" in text:
            return "2.14.0.dev20260719+cpu"
        return ""

    with mock.patch("env_check.run_cmd", side_effect=provider):
        out = json.loads(env_check.main(["--report", str(report)]))
    assert out["report_baseline_tag"] == "2.14.0.dev20260719"
    assert out["baseline_matches"] is True

def test_main_baseline_mismatch_on_different_release(tmp_path):
    # A different release (not just a local segment) must not match.
    report = tmp_path / "report.md"
    report.write_text("| torch baseline tag | 2.14.0.dev20260719 |\n", encoding="utf-8")
    from unittest import mock

    def provider(cmd, timeout=30):
        text = " ".join(cmd)
        if "import torch" in text:
            return "2.13.0+cpu"
        return ""

    with mock.patch("env_check.run_cmd", side_effect=provider):
        out = json.loads(env_check.main(["--report", str(report)]))
    assert out["baseline_matches"] is False

def test_main_emits_json():
    from unittest import mock
    with mock.patch("env_check.run_cmd", side_effect=lambda cmd, timeout=30: fake_provider(cmd, timeout)):
        out = json.loads(env_check.main(["--dry-run"]))
    assert "torch_version" in out
