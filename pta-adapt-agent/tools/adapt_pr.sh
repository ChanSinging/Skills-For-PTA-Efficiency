#!/usr/bin/env bash
# Per-PR work unit: branch → apply → build → test → summarize.
set -uo pipefail

WEEK=""; PR=""; PRIORITY=""; ACTION=""; BASE_REF=""; PATCH=""; COMMITS=""
SKIP_BUILD=0; SKIP_TEST=0; ROOT=".pta_adapt_agent"; TESTS_PATH="test/distributed/..."; DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --week) WEEK="$2"; shift 2 ;;
    --pr) PR="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --action) ACTION="$2"; shift 2 ;;
    --baseline-ref) BASE_REF="$2"; shift 2 ;;
    --patch) PATCH="$2"; shift 2 ;;
    --commits) COMMITS="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-test) SKIP_TEST=1; shift ;;
    --root) ROOT="$2"; shift 2 ;;
    --tests) TESTS_PATH="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$WEEK" && -n "$PR" && -n "$PRIORITY" && -n "$ACTION" && -n "$BASE_REF" ]] || { echo "ERROR: --week/--pr/--priority/--action/--baseline-ref required" >&2; exit 2; }
[[ -n "$PATCH" || -n "$COMMITS" ]] || { echo "ERROR: --patch or --commits required" >&2; exit 2; }
[[ -n "$PATCH" && -n "$COMMITS" ]] && { echo "ERROR: --patch and --commits are mutually exclusive" >&2; exit 2; }

BRANCH="adapt/${WEEK}/${PR}_${PRIORITY}"
WDIR="$ROOT/workdirs/$PR"
mkdir -p "$WDIR"

if [[ $DRY_RUN -eq 1 ]]; then
  cat > "$WDIR/plan.json" <<EOF
{"task": "T-$(printf %03d "$PR")", "pr": $PR, "branch": "$BRANCH", "action": "$ACTION",
 "priority": "$PRIORITY", "apply": {"patch": "$PATCH", "commits": "$COMMITS"}}
EOF
  echo "plan written: $WDIR/plan.json"; exit 0
fi

result() {  # status build tests_json
  cat > "$WDIR/result.json" <<EOF
{"task": "T-$(printf %03d "$PR")", "pr": $PR, "branch": "$BRANCH", "action": "$ACTION",
 "priority": "$PRIORITY", "status": "$1", "build": "$2", "tests": $3, "attempts": ${ATTEMPTS:-0}, "notes": ""}
EOF
  echo "result written: $WDIR/result.json"
}

ATTEMPTS=${ATTEMPTS:-0}
git checkout -b "$BRANCH" "$BASE_REF" 2>/dev/null || { echo "ERROR: branch/baseline failed" >&2; exit 1; }
if [[ -n "$PATCH" ]]; then
  git apply --check "$PATCH" 2>/dev/null || { result "failed" "apply" "{}"; exit 0; }
  git apply "$PATCH" || { result "failed" "apply" "{}"; exit 0; }
else
  git cherry-pick $COMMITS 2>/dev/null || { result "failed" "apply" "{}"; exit 0; }
fi

BUILD="skipped"; TESTS="{}"
if [[ $SKIP_BUILD -eq 0 ]]; then
  if bash "$(dirname "$0")/build.sh" --branch "$BRANCH" --workdir "$ROOT"; then
    BUILD="ok"
  else
    BUILD="failed"; result "failed" "$BUILD" "{}"; exit 0
  fi
fi
if [[ $SKIP_TEST -eq 0 ]]; then
  TESTS_JSON="$WDIR/tests.json"
  # Per-PR junit dir under --root: the run_tests.py default (".pta_adapt_agent/
  # logs") is CWD-relative and would leak the junit INSIDE the fork clone.
  python "$(dirname "$0")/run_tests.py" --tests "$TESTS_PATH" --json "$TESTS_JSON" --junit-dir "$WDIR/junit" --wait-cards || true
  TESTS="$(cat "$TESTS_JSON" 2>/dev/null || echo '{}')"
fi
result "done" "$BUILD" "$TESTS"
exit 0
