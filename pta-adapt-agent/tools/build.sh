#!/usr/bin/env bash
# Build pytorch fork + torch_npu; emit log + error summary.
# Usage: build.sh --branch NAME [--incremental] [--workdir DIR] [--dry-run] [--cmd "CMD"]
set -uo pipefail

# Extract up to 50 error lines from a build log (top-level so sourcing is safe).
extract_error_summary() {
  grep -nE "error|Error|FAILED" "$1" | head -50 || true
}

main() {
  local BRANCH="" INCREMENTAL=0 WORKDIR=".pta_adapt_agent" DRY_RUN=0
  local CMD="${PTA_BUILD_CMD:-}"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --branch) BRANCH="$2"; shift 2 ;;
      --incremental) INCREMENTAL=1; shift ;;
      --workdir) WORKDIR="$2"; shift 2 ;;
      --dry-run) DRY_RUN=1; shift ;;
      --cmd) CMD="$2"; shift 2 ;;
      *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
  done

  [[ -n "$BRANCH" ]] || { echo "ERROR: --branch required" >&2; exit 2; }

  if [[ $DRY_RUN -eq 1 ]]; then
    echo "plan: checkout branch=$BRANCH incremental=$INCREMENTAL"
    echo "plan: build cmd=${CMD:-<PTA_BUILD_CMD unset — see skills/baseline-and-build.md>}"
    echo "plan: log=$WORKDIR/logs/build_${BRANCH//\//_}.log"
    exit 0
  fi

  [[ -n "$CMD" ]] || { echo "ERROR: PTA_BUILD_CMD not set" >&2; exit 1; }

  mkdir -p "$WORKDIR/logs"
  local LOG="$WORKDIR/logs/build_${BRANCH//\//_}.log"

  echo "=== build start $(date) ===" > "$LOG"
  {
    echo "branch: $BRANCH"
    if [[ $INCREMENTAL -eq 0 ]]; then
      git checkout "$BRANCH" 2>&1 || { echo "git checkout failed" >&2; exit 1; }
    fi
    eval "$CMD"
  } >> "$LOG" 2>&1 || {
    echo "BUILD FAILED — error summary (first 50):"
    extract_error_summary "$LOG"
    exit 1
  }
  echo "=== build ok ===" >> "$LOG"
  echo "BUILD OK — log: $LOG"
  exit 0
}

# Only invoke when run as a script, so sourcing build.sh is safe.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
