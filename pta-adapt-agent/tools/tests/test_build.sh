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
