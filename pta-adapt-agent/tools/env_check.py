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
    # One row per card in `npu-smi info` output; count rows (not HwNpu
    # occurrences, which appear twice per row).
    return len(re.findall(r"^\s*\|\s*\d+\s+HwNpu", out, re.MULTILINE))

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
        m = re.match(r"\|\s*torch baseline tag\s*\|\s*([^|(]+)", line)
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
        # Empty provider: every command returns "", so all versions come back
        # "UNKNOWN", npu_cards is 0, errors is non-empty.
        result = collect(lambda cmd, timeout=30: "")
    else:
        result = collect(run_cmd)
    if args.report:
        tag = parse_report_baseline(args.report)
        result["report_baseline_tag"] = tag
        result["baseline_matches"] = (tag == result["torch_version"]) if tag else None
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    return text

if __name__ == "__main__":
    main()
