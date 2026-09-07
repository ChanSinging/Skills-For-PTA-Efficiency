#!/usr/bin/env bash
# Machine-specific baseline build recipes, written during the first S3 pilot
# (week 2026-08-16, 2026-09-07).
#
# Machine reality (established by the human's provisioning, 2026-09-05..07):
# - There is NO pytorch fork build on this machine. Upstream torch is consumed
#   as the prebuilt aarch64 nightly wheel installed in conda env torch214
#   (torch 2.14.0.dev20260719+cpu). The fork vars are deliberately left empty:
#   an accidental fork build must fail loudly in tools/build.sh ("PTA_BUILD_CMD
#   not set"), never guess a recipe.
# - The PTA repo (/home/cxy/pta/master, gitcode.com/Ascend/pytorch clone) holds
#   torch_npu/ and is the work-unit repo for S4. The proven build recipe is
#   ci/build.sh --python=3.11 (python3.11 setup.py build bdist_wheel,
#   incremental — `make clean` is commented out upstream). With --torch unset
#   it validates only the python version and torch importability; it does NOT
#   check the requirements.txt pin (master pins torch==2.15.0.dev20260902
#   since 2026-09-04 while the baseline env carries 2.14.0.dev20260719 — the
#   2026-09-07 02:41Z baseline wheel built fine).
# - Builds and tests run inside conda env torch214: its bin/ is prepended to
#   PATH so python3.11/pip resolve there regardless of the caller's shell.
# - The wheel is installed with --no-deps so pip never touches the pinned
#   torch; ls -t picks the newest wheel (dist/ is untracked, work-unit builds
#   accumulate there across branch switches).
export PATH="/root/miniconda3/envs/torch214/bin:$PATH"
export PTA_TORCH_FORK_DIR=""
export PTA_TORCH_NPU_DIR="/home/cxy/pta/master"
export PTA_BUILD_CMD_TORCH_FORK=""
export PTA_BUILD_CMD_TORCH_NPU='bash ci/build.sh --python=3.11 && pip install --force-reinstall --no-deps "$(ls -t dist/torch_npu-*.whl | head -1)"'
