#!/usr/bin/env bash
# Per-PR work unit. Two handling modes:
#   adapt  (default):  branch → apply+commit → build → test → result.json
#   verify (--verify): stage tests uncommitted → test once → revert → result.json
#                      (no branch, no commit — verification-only handling)
set -uo pipefail

WEEK=""; PR=""; PRIORITY=""; ACTION=""; BASE_REF=""; PATCH=""; COMMITS=""
SKIP_BUILD=0; SKIP_TEST=0; VERIFY=0; ROOT=".pta_adapt_agent"; TESTS_PATH="test/distributed/..."; DRY_RUN=0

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
    --verify) VERIFY=1; shift ;;
    --root) ROOT="$2"; shift 2 ;;
    --tests) TESTS_PATH="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$WEEK" && -n "$PR" && -n "$PRIORITY" && -n "$ACTION" && -n "$BASE_REF" ]] || { echo "ERROR: --week/--pr/--priority/--action/--baseline-ref required" >&2; exit 2; }
[[ -n "$PATCH" || -n "$COMMITS" || $VERIFY -eq 1 ]] || { echo "ERROR: --patch, --commits or --verify required" >&2; exit 2; }
[[ -n "$PATCH" && -n "$COMMITS" ]] && { echo "ERROR: --patch and --commits are mutually exclusive" >&2; exit 2; }
[[ $VERIFY -eq 1 && -n "$COMMITS" ]] && { echo "ERROR: --verify and --commits are mutually exclusive" >&2; exit 2; }
[[ $VERIFY -eq 1 && $SKIP_BUILD -eq 1 ]] && { echo "ERROR: --verify never builds (--skip-build is invalid with it)" >&2; exit 2; }
[[ $VERIFY -eq 1 && $SKIP_TEST -eq 1 ]] && { echo "ERROR: --verify runs the tests (--skip-test is invalid with it)" >&2; exit 2; }

BRANCH="adapt/${WEEK}/${PR}_${PRIORITY}"
[[ $VERIFY -eq 1 ]] && BRANCH=""   # verify mode: no branch, no commit
WDIR="$ROOT/workdirs/$PR"
mkdir -p "$WDIR"

if [[ $DRY_RUN -eq 1 ]]; then
  VERIFY_JSON=false; [[ $VERIFY -eq 1 ]] && VERIFY_JSON=true
  cat > "$WDIR/plan.json" <<EOF
{"task": "T-$(printf %03d "$PR")", "pr": $PR, "branch": "$BRANCH", "action": "$ACTION",
 "priority": "$PRIORITY", "verify": $VERIFY_JSON, "apply": {"patch": "$PATCH", "commits": "$COMMITS"}}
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

if [[ $VERIFY -eq 1 ]]; then
  # Verify mode: NO branch, NO commit. The tracked tree must be clean so the
  # run starts exactly from the baseline ref; an optional test-only patch is
  # applied uncommitted, the tests run ONCE, then the patch is reverted.
  git diff --quiet && git diff --cached --quiet \
    || { echo "ERROR: verify mode requires a clean tree (no staged/unstaged tracked changes)" >&2; exit 1; }
  git checkout -q "$BASE_REF" 2>/dev/null || { echo "ERROR: branch/baseline failed" >&2; exit 1; }
  APPLIED=0
  if [[ -n "$PATCH" ]]; then
    git apply --check "$PATCH" 2>/dev/null || { result "failed" "apply" "{}"; exit 0; }
    git apply "$PATCH" || { result "failed" "apply" "{}"; exit 0; }
    APPLIED=1
  fi
  TESTS_JSON="$WDIR/tests.json"
  python "$(dirname "$0")/run_tests.py" --tests "$TESTS_PATH" --json "$TESTS_JSON" --junit-dir "$WDIR/junit" --wait-cards || true
  TESTS="$(cat "$TESTS_JSON" 2>/dev/null || echo '{}')"
  if [[ $APPLIED -eq 1 ]]; then
    if ! git apply -R "$PATCH" 2>/dev/null; then
      git checkout -- .
      echo "WARNING: reverse-apply failed; tracked files restored, patch-added files may remain" >&2
      git status --porcelain >&2
    fi
  fi
  result "done" "n/a" "$TESTS"
  exit 0
fi

git diff --quiet && git diff --cached --quiet \
  || { echo "ERROR: working tree has uncommitted tracked changes; commit or restore them before the work unit" >&2; exit 1; }
git checkout -b "$BRANCH" "$BASE_REF" 2>/dev/null || { echo "ERROR: branch/baseline failed" >&2; exit 1; }
if [[ -n "$PATCH" ]]; then
  git apply --check "$PATCH" 2>/dev/null || { result "failed" "apply" "{}"; exit 0; }
  git apply --index "$PATCH" || { result "failed" "apply" "{}"; exit 0; }
  # The branch must carry the change as a commit: the deliverable is reviewed
  # and pushed as a branch diff (`git diff <baseline.commit>..<branch>`).
  git commit -q -m "adapt(${WEEK}): PR #${PR} ${ACTION}

Co-Authored-By: Claude Code <noreply@anthropic.com>" \
    || { echo "ERROR: commit failed (check the clone's git user.name/user.email)" >&2; exit 1; }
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
