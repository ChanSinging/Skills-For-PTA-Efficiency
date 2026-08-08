# NPU_WORKAROUNDS_LOADED — if you don't see this line in the log, this file
# was NOT synced to the server or the import chain is broken.
import logging

import torch

_logger = logging.getLogger(__name__)
_logger.warning("[NPU_WORKAROUND] loaded, applying patches...")

try:
    import torch_npu

    _logger.warning("[NPU_WORKAROUND] torch_npu imported")
except Exception as _exc:
    _logger.warning("[NPU_WORKAROUND] torch_npu not available: %s", _exc)


# ============================================================================
# Patch 1: Force allow_unused=True on all torch.autograd.grad calls.
#
# Workaround for NPU autograd: unused parameters on Ascend NPU may not be
# properly detected, causing "does not appear to be used in the graph" errors.
# ============================================================================
_orig_grad = torch.autograd.grad


def _patched_grad(outputs, inputs, grad_outputs=None, **kwargs):
    kwargs["allow_unused"] = True
    return _orig_grad(outputs, inputs, grad_outputs, **kwargs)


torch.autograd.grad = _patched_grad
_logger.warning("[NPU_WORKAROUND] Patch 1 applied: autograd.grad allow_unused=True")


# ============================================================================
# Patch 2: HCCL P2P irecv buffer leak workaround.
#
# Root cause: HCCL's dist.irecv on Ascend NPU allocates a new internal tensor
# for every P2P receive operation instead of writing into the provided buffer.
# The C-level HCCL reference prevents Python GC from freeing these tensors,
# causing ~134 MB/step leak (PP=2, 4 microbatches → 16 ops/step).
#
# Fix strategy:
#   1. Replace PipelineStage recv buffers with dummy tensors after each step
#      (prevents clear_runtime_states from accumulating grad on stale buffers).
#   2. Resize leaked tensors' NPU storage to 0 — bypasses Python and C-level
#      reference counts by directly releasing the underlying allocation.
#   3. Call empty_cache() to release fragmented reserved memory back to OS.
#      Must be paired with PYTIORCH_NPU_ALLOC_CONF="expandable_segments:False".
#
# Leak target shapes are auto-detected from a 2-step GC diff (steps 2→3),
# so this works across any model size, seq_len, hidden_dim, or PP config.
# ============================================================================
try:
    from torch.distributed.pipelining.schedules import (
        _PipelineScheduleRuntime,
        _wait_batch_p2p,
    )

    _orig_step = _PipelineScheduleRuntime._step_microbatches
    _step_counter = 0

    # Auto-detected leak target shapes: list of (shape_tuple, dtype) tuples.
    # Populated from GC diff at step 3; used by resize from step 4 onward.
    _resize_targets = []
    _prev_gc_groups = None

    def _patched_step(self, *args, **kwargs):
        global _step_counter, _prev_gc_groups, _resize_targets
        _step_counter += 1

        try:
            return _orig_step(self, *args, **kwargs)
        finally:
            # --- 1) Wait on any unconsumed P2P recv ops ---
            for _work_list in self.fwd_recv_ops.values():
                _wait_batch_p2p(_work_list)
            for _work_list in self.bwd_recv_ops.values():
                _wait_batch_p2p(_work_list)
            self.fwd_recv_ops.clear()
            self.bwd_recv_ops.clear()
            self.unshard_ops.clear()

            # --- 2) Clear runtime states + replace recv buffers with dummy ---
            #    Do NOT set r.buffer = None: clear_runtime_states() requires
            #    r.buffer to be a tensor so it can do `r.buffer.grad = None`.
            _dummy = torch.empty(1, device="npu", dtype=torch.float32)
            for stage in self._stages:
                stage.clear_runtime_states()
                if hasattr(stage, "bwd_cache"):
                    stage.bwd_cache.clear()
                if hasattr(stage, "grad_recv_info"):
                    try:
                        for recv_tuple in stage.grad_recv_info.values():
                            for r in recv_tuple:
                                if (
                                    r.buffer is not None
                                    and type(r.buffer) is torch.Tensor
                                ):
                                    r.buffer = _dummy
                    except Exception:
                        pass
                    stage.grad_recv_info.clear()
                if hasattr(stage, "args_recv_info"):
                    try:
                        for recv_list in stage.args_recv_info:
                            if recv_list is None:
                                continue
                            for r in recv_list:
                                if (
                                    r is not None
                                    and r.buffer is not None
                                    and type(r.buffer) is torch.Tensor
                                ):
                                    r.buffer = _dummy
                            recv_list.clear()
                    except Exception:
                        pass

            # --- 3) Resize leaked NPU tensor storage + empty_cache ---
            #    .storage().resize_(0) releases the NPU allocation directly,
            #    bypassing both Python refcnt and C-level HCCL references.
            if _resize_targets:
                try:
                    torch.npu.synchronize()
                    _target_set = set(_resize_targets)
                    for obj in __import__("gc").get_objects():
                        if type(obj) is not torch.Tensor:
                            continue
                        if obj.device.type != "npu":
                            continue
                        if (tuple(obj.shape), obj.dtype) not in _target_set:
                            continue
                        try:
                            if obj.numel() * obj.element_size() < 1_048_576:
                                continue
                            obj.storage().resize_(0)
                        except Exception:
                            continue
                    torch.npu.empty_cache()
                except Exception:
                    pass

            # --- 4) Auto-detect leak shapes via 2-step GC diff (steps 2→3) ---
            if not _resize_targets and _step_counter in (2, 3):
                import gc as _gc
                import collections as _collections

                try:
                    torch.npu.synchronize()
                    _gc.collect()

                    # Scan all NPU tensors, group by (shape, dtype).
                    groups = _collections.defaultdict(lambda: [0, 0])
                    for obj in _gc.get_objects():
                        if type(obj) is torch.Tensor and obj.device.type == "npu":
                            try:
                                sz = obj.numel() * obj.element_size()
                            except Exception:
                                continue
                            key = (tuple(obj.shape), obj.dtype)
                            g = groups[key]
                            g[0] += 1
                            g[1] += sz
                    _gc_groups = [
                        (key, (cnt, sz)) for key, (cnt, sz) in groups.items()
                    ]

                    if _prev_gc_groups is not None:
                        # diff: find shapes whose tensor count is growing.
                        prev_map = dict(_prev_gc_groups)
                        _candidates = []
                        for key in set(prev_map.keys()) | set(
                            k for k, _ in _gc_groups
                        ):
                            shape, dtype = key
                            _elem = 1
                            for d in shape:
                                _elem *= d
                            if _elem * getattr(dtype, "itemsize", 2) < 1_048_576:
                                continue
                            prev_cnt = prev_map.get(key, (0, 0))[0]
                            cur_cnt = dict(_gc_groups).get(key, (0, 0))[0]
                            if cur_cnt - prev_cnt >= 4:
                                _candidates.append((cur_cnt - prev_cnt, key))

                        if _candidates:
                            _candidates.sort(key=lambda x: -x[0])
                            _resize_targets = [k for _, k in _candidates[:5]]
                            _target_strs = ", ".join(
                                f"{'x'.join(str(d) for d in s)} {dt}"
                                for s, dt in _resize_targets
                            )
                            _logger.warning(
                                "[NPU_WORKAROUND] detected %d leak shape(s): %s",
                                len(_resize_targets),
                                _target_strs,
                            )

                    _prev_gc_groups = _gc_groups
                except Exception:
                    pass

    _PipelineScheduleRuntime._step_microbatches = _patched_step
    _logger.warning("[NPU_WORKAROUND] Patch 2 applied: P2P recv buffer cleanup")

except Exception as _exc:
    _logger.warning(
        "[NPU_WORKAROUND] Patch 2 FAILED: %s: %s", type(_exc).__name__, _exc
    )

_logger.warning("[NPU_WORKAROUND] all patches applied")
