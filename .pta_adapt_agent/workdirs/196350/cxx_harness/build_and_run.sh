#!/usr/bin/env bash
# Build the NPUStoreExchange harness against the pristine (old) and patched
# (new) headers and demonstrate the pytorch#196082 subgroup deadlock.
# Usage: ./build_and_run.sh
set -u

TORCH=/root/miniconda3/envs/torch214/lib/python3.11/site-packages/torch
HERE="$(cd "$(dirname "$0")" && pwd)"
OLD_DIR=/tmp/wu/196350/old
NEW_DIR=/tmp/wu/196350/new

build() {
  local variant="$1" incdir="$2"
  # torch 2.14 headers use C++20 concepts (requires-clauses in TensorBase.h)
  g++ -std=c++20 -O2 -pthread -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
    -I"$incdir" \
    "$HERE/test_npu_store_exchange.cpp" -o "$HERE/harness_$variant" \
    -L"$TORCH/lib" -ltorch_cpu -lc10 -ltorch -Wl,-rpath,"$TORCH/lib" \
    2>&1 | tee "$HERE/build_$variant.log"
  return "${PIPESTATUS[0]}"
}

echo "=== build old (pristine header) ==="
build old "$OLD_DIR" || { echo "BUILD old FAILED"; exit 2; }

echo "=== build new (patched header) ==="
build new "$NEW_DIR" || { echo "BUILD new FAILED"; exit 2; }

rc=0
for variant in old new; do
  for scenario in strict-subgroup overlap repeat; do
    echo "--- $variant / $scenario ---"
    # external timeout as a belt-and-braces net; FakeStore::wait also has an
    # internal 300s deadline but the run should never come close to either.
    timeout 60 "$HERE/harness_$variant" "$scenario"
    echo "exit=$? ($variant/$scenario)"
  done
done

# expected: old/strict-subgroup and old/overlap FAIL (key mismatch), all
# new/* PASS, old/repeat PASS.
exit 0
