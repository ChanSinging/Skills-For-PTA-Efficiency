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
