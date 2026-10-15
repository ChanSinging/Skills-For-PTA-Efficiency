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

# 2. 真实执行（skip build/test）：建分支、apply patch、提交、写 result.json
"$ROOT/adapt_pr.sh" --week 2026-W34 --pr 189863 --priority P1 \
  --action TEST_ENABLEMENT_REQUIRED --baseline-ref "$BASE" \
  --patch "$TMP/upstream.patch" --skip-build --skip-test --root "$TMP/agent"
git branch --list "adapt/2026-W34/189863_P1" | grep -q . || { echo "FAIL: branch not created"; exit 1; }
grep -q "feature" demo.txt || { echo "FAIL: patch not applied"; exit 1; }
# 分支必须携带提交（交付物是分支 diff，可审阅、可推送）
git diff --stat "$BASE".."adapt/2026-W34/189863_P1" | grep -q "demo.txt" || { echo "FAIL: branch carries no commit"; exit 1; }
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
# Work units commit their change, but reset to a known-clean baseline anyway
# (throwaway repo; every work unit starts from the baseline ref).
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

# 6. --verify：不建分支、不提交；临时套用测试补丁、跑一遍、还原、写 result.json(branch="")
git reset --hard -q "$BASE"
cat > test_verify_cases.py <<'PY'
def test_verify_case():
    assert True
PY
git add test_verify_cases.py
git diff --cached > "$TMP/verify_cases.patch"
git reset --hard -q "$BASE"
"$ROOT/adapt_pr.sh" --week 2026-W34 --pr 189866 --priority P2 \
  --action TEST_ENABLEMENT_REQUIRED --baseline-ref "$BASE" \
  --verify --patch "$TMP/verify_cases.patch" --root "$TMP/agent" --tests "test_verify_cases.py"
git branch --list "adapt/2026-W34/189866_P2" | grep -q . && { echo "FAIL: verify created a branch"; exit 1; }
test ! -e test_verify_cases.py || { echo "FAIL: verify patch not reverted"; exit 1; }
python - "$TMP/agent/workdirs/189866/result.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
assert r["branch"] == "", r
assert r["build"] == "n/a", r
assert r["status"] == "done", r
assert r["tests"]["summary"]["pass"] == 1, r
print("verify result.json ok")
PY

# 6b. --verify + 无法应用的补丁 → exit 0、status failed/apply、branch 为空
"$ROOT/adapt_pr.sh" --week 2026-W34 --pr 189867 --priority P2 \
  --action TEST_ENABLEMENT_REQUIRED --baseline-ref "$BASE" \
  --verify --patch "$TMP/bad.patch" --root "$TMP/agent" --tests "test_passthrough.py" >/dev/null 2>&1
grep -q '"status": "failed"' "$TMP/agent/workdirs/189867/result.json" || { echo "FAIL: verify apply-fail status"; exit 1; }
grep -q '"branch": ""' "$TMP/agent/workdirs/189867/result.json" || { echo "FAIL: verify branch not empty"; exit 1; }

# 6c. --verify 与 --commits/--skip-test 互斥 → 用法错误
if "$ROOT/adapt_pr.sh" --week W --pr 1 --priority P1 --baseline-ref "$BASE" \
   --verify --commits abc --root "$TMP/agent" >/dev/null 2>&1; then
  echo "FAIL: --verify + --commits should error"; exit 1
fi
if "$ROOT/adapt_pr.sh" --week W --pr 1 --priority P1 --baseline-ref "$BASE" \
   --verify --skip-test --root "$TMP/agent" >/dev/null 2>&1; then
  echo "FAIL: --verify + --skip-test should error"; exit 1
fi
echo "PASS: adapt_pr.sh tests"
