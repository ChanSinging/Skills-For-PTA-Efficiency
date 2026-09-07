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
# - Two Ascend/pytorch checkouts on this machine (human decision 2026-09-07):
#   /home/cxy/pta/master is the upstream mirror — the agent may READ it and
#   fetch baseline refs from it (git fetch /home/cxy/pta/master <ref>) but it
#   is never the push source and holds no agent branches going forward;
#   /home/cxy/pta/fork/pytorch_cxy (origin gitcode.com/chansinging/pytorch_cxy)
#   is the work-unit repo — S4 branches are created there, and it is the only
#   repo the human pushes from. The proven build recipe below is identical in
#   both checkouts (same source tree):
#   ci/build.sh --python=3.11 (python3.11 setup.py build bdist_wheel,
#   incremental — `make clean` is commented out upstream). With --torch unset
#   it validates only the python version and torch importability; it does NOT
#   check the requirements.txt pin (master pins torch==2.15.0.dev20260902
#   since 2026-09-04 while the baseline env carries 2.14.0.dev20260719 — the
#   2026-09-07 02:41Z baseline wheel built fine).
# - Builds and tests run inside conda env torch214: its bin/ is prepended to
#   PATH so python3.11/pip resolve there regardless of the caller's shell.
# - Shared host: another container's NPU job can hold the default HCCL
#   NPU-socket port (16666) on the device NICs; a second job's
#   hcclCommInitRootInfoConfig then dies with Communication_Error_Bind_IP_
#   Port(EI0020) "port 16666 have already been bound" (verified 2026-09-07,
#   2-rank job vs co-tenant 8-rank job). The error's own remedy: bind a
#   different port range. Verified working: 16667-16766 coexists and
#   all_reduce completes.
export HCCL_NPU_SOCKET_PORT_RANGE=16667-16766
# - The wheel is installed with --no-deps so pip never touches the pinned
#   torch; ls -t picks the newest wheel (dist/ is untracked, work-unit builds
#   accumulate there across branch switches).
export PATH="/root/miniconda3/envs/torch214/bin:$PATH"
export PTA_TORCH_FORK_DIR=""
export PTA_TORCH_NPU_DIR="/home/cxy/pta/fork/pytorch_cxy"
export PTA_BUILD_CMD_TORCH_FORK=""
export PTA_BUILD_CMD_TORCH_NPU='bash ci/build.sh --python=3.11 && pip install --force-reinstall --no-deps "$(ls -t dist/torch_npu-*.whl | head -1)"'
