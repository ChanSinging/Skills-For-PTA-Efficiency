---
name: path-to-module
description: Path prefix to module lookup table for PR change classification and topic routing
---

# Path-to-Module Lookup

Used by the PR change classification step (see `skills/validation-output-state.md` weekly report format) and by topic routing in `skills/topic-special-rules.md`.

## Module assignment by path prefix

| Path prefix | Module |
|-------------|--------|
| `torch/csrc/distributed/c10d/`, `torch/distributed/distributed_c10d.py` | c10d |
| `torch/distributed/checkpoint/`, `torch/distributed/_shard/` | DCP / _shard |
| `torch/distributed/tensor/` | DTensor / DeviceMesh |
| `torch/csrc/distributed/c10d/ProcessGroupNCCL*`, `torch/csrc/cuda/nccl.cpp` | NCCL |
| `torch/csrc/distributed/c10d/symm_mem/`, `torch/distributed/_symmetric_memory/` | symm_mem |
| `torch/distributed/elastic/` | Elastic / rendezvous |
| `torch/distributed/pipelining/`, `test/distributed/pipelining/` | pipelining |
| `torch/csrc/distributed/rpc/` | RPC |
| `torch/distributed/_tools/` | Distributed Tools |
| `torch/testing/_internal/`, `test/` | test infrastructure (module = subject under test) |

## Change-type classification by path prefix

| Path prefix | Change type |
|-------------|-------------|
| `torch/` (except `torch/testing/_internal`) | native code (production code) |
| `test/` or `torch/testing/_internal/` | test code (test files + test infrastructure) |
| both present | both |
| `docs/`, `.pyi`, or build files only (no logic, no tests) | interface-declaration/docs only |

Scope note: test-only, docs-only, and non-CUDA-backend-only PRs are scope-excluded by the watch skill's §3.0.1 and never reach this table. The `docs/... only` row is effectively reachable only through `.pyi` / build-file-only PRs; a `.py` docstring-only change classifies as native code by path.

## Note

Classification marks what the PR changed, NOT PTA relevance. CUDA/NCCL-specific implementation files marked "native code" (e.g. symm_mem `CUDASymmetricMemory*.cu`, ProcessGroupNCCL internals) are still observe-only for PTA — apply the four-question check in `skills/topic-special-rules.md` c10d section before deciding whether HCCL must follow.
