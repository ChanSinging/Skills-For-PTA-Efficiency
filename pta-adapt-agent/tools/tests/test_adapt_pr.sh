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

# 3. patch 无法应用（文件不存在）：退出码 0 且 result.json status=failed
cat > "$TMP/bad.patch" <<'PATCH'
diff --git a/missing.txt b/missing.txt
index 0000000..1111111
--- a/missing.txt
+++ b/missing.txt
@@ -1 +1 @@
-base
+changed
PATCH
set +e
"$ROOT/adapt_pr.sh" --week 2026-W34 --pr 189864 --priority P1 \
  --action TEST_ENABLEMENT_REQUIRED --baseline-ref "$BASE" \
  --patch "$TMP/bad.patch" --skip-build --skip-test --root "$TMP/agent" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" -eq 0 ] || { echo "FAIL: unappliable patch should exit 0"; exit 1; }
grep -q '"status": "failed"' "$TMP/agent/workdirs/189864/result.json" || { echo "FAIL: result.json missing failed status"; exit 1; }
echo "unappliable patch → exit 0, status failed"

# 4. 缺 --patch/--commits 报错
if "$ROOT/adapt_pr.sh" --week W --pr 1 --priority P1 --baseline-ref "$BASE" \
   --skip-build --skip-test --root "$TMP/agent" >/dev/null 2>&1; then
  echo "FAIL: missing --patch should error"; exit 1
fi

# 5. --tests passthrough: the custom test path must reach run_tests.py and run.
# Test 2 applied the patch without committing, and checkout -b carries that dirty
# tree forward — reset to a clean tree at the baseline first (throwaway repo).
git reset --hard -q "$BASE"
# A fake npu-smi on PATH makes run_tests.py's card wait succeed instantly.
mkdir -p "$TMP/bin"
cat > "$TMP/bin/npu-smi" <<'SHIM'
#!/usr/bin/env bash
printf '| 0   HwNpu    0   HwNpu    0 |\n| 1   HwNpu    1   HwNpu    1 |\n'
SHIM
chmod +x "$TMP/bin/npu-smi"
export PATH="$TMP/bin:$PATH"
# Windows: CreateProcess resolves .exe only — npu-smi.exe (a bash copy) runs the
# script file "info" from the CWD.
if command -v bash.exe >/dev/null 2>&1; then
  cp "$(command -v bash.exe)" "$TMP/bin/npu-smi.exe"
  cat > "$TMP/info" <<'SHIM'
printf '| 0   HwNpu    0   HwNpu    0 |\n| 1   HwNpu    1   HwNpu    1 |\n'
SHIM
fi
cat > "$TMP/test_passthrough.py" <<'PY'
def test_passthrough_ok():
    assert True
PY
"$ROOT/adapt_pr.sh" --week 2026-W34 --pr 189865 --priority P1 \
  --action TEST_ENABLEMENT_REQUIRED --baseline-ref "$BASE" \
  --patch "$TMP/upstream.patch" --skip-build --root "$TMP/agent" --tests "test_passthrough.py"
python - "$TMP/agent/workdirs/189865/tests.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
# A hardcoded test/distributed/... would collect nothing (rc 5, pass 0).
assert r["summary"]["pass"] == 1, r
assert r.get("pytest_rc") == 0 and not r.get("crash"), r
print("tests.json ok: --tests passed through")
PY
# 5b. junit must land in the per-PR workdir, never leak into the repo CWD
# (a CWD-relative default would create .pta_adapt_agent/ inside the clone).
test -f "$TMP/agent/workdirs/189865/junit/junit_results.xml" || { echo "FAIL: junit not in per-PR workdir"; exit 1; }
test ! -e .pta_adapt_agent || { echo "FAIL: junit leaked into repo CWD"; exit 1; }
echo "PASS: adapt_pr.sh tests"
