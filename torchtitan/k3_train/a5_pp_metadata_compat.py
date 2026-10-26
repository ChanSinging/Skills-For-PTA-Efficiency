"""NPU-only PP metadata P2P compatibility experiment, with stage progress logs.

Usage in the existing NPU configuration module, before Trainer/model construction:

    from a5_pp_metadata_compat import install
    install(use_batch=False, trace=True)

Every torchrun worker must execute this call. Keep a5_kda_reference_patch.py
installed. This module does not edit installed packages, replace KDA, disable
normal training batch P2P, add barriers, or change rank mappings/timeouts.

Source interfaces checked against PyTorch v2.14.0 PipelineStage._send_meta,
_recv_meta and _forward_metadata_inference:
https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/pipelining/stage.py

The experiment changes only NPU metadata object traffic from use_batch=True
to the normal send/recv object path. It cannot fix an upstream stage that
has failed or has not reached its send. Forward-inference logs distinguish
that case from a failure after both peers enter metadata P2P.

use_batch=True with trace=True provides a baseline using the batch path.
To switch settings or remove the patch, restart all workers. If this experiment
advances initialization, normal runtime P2P still needs separate validation.
Local verification covers Python 3.11 syntax and interface fixtures only;
no NPU/HCCL or full training execution has been performed here.
"""

from __future__ import annotations

import functools
import inspect
import os
import time
from datetime import datetime

_STATE_ATTR = "_a5_pp_metadata_compat_v1"


def _is_npu_stage(stage):
    device = stage.device
    kind = getattr(device, "type", None)
    return (kind if kind is not None else str(device).split(":", 1)[0]) == "npu"


def _emit(stage, event, *, peer=None, elapsed=None, error=None):
    timestamp = datetime.now().isoformat(timespec="milliseconds")
    fields = [
        "[a5-pp-meta]", timestamp,
        f"rank={os.environ.get('RANK', '?')}",
        f"stage={stage.stage_index}", event,
    ]
    if peer is not None:
        fields.append(f"peer_global={peer}")
    if elapsed is not None:
        fields.append(f"elapsed={elapsed:.3f}s")
    if error is not None:
        fields.append(f"error={type(error).__name__}")
    print(" ".join(fields), flush=True)


def _supports_keyword(function, name):
    signature = inspect.signature(function)
    parameter = signature.parameters.get(name)
    return (
        parameter is not None
        and parameter.kind != inspect.Parameter.POSITIONAL_ONLY
    ) or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _install_on(stage_class, dist, *, use_batch, trace):
    """Install on the real PipelineStage; also usable for interface-only checks."""
    if type(use_batch) is not bool or type(trace) is not bool:
        raise TypeError("use_batch and trace must be bool")
    existing = getattr(stage_class, _STATE_ATTR, None)
    if existing is not None:
        if existing["settings"] != (use_batch, trace):
            raise RuntimeError(
                "PP metadata hook is already installed with other settings; "
                "restart all workers to switch the experiment."
            )
        return False

    required = (
        "_send_meta", "_recv_meta", "_resolve_peer_global_rank",
        "_forward_metadata_inference",
    )
    missing = [name for name in required if not callable(getattr(stage_class, name, None))]
    if missing:
        raise RuntimeError(f"PipelineStage interface differs: missing {missing}")
    for name in ("send_object_list", "recv_object_list"):
        function = getattr(dist, name, None)
        if not callable(function) or not _supports_keyword(function, "use_batch"):
            raise RuntimeError(f"torch.distributed.{name} lacks use_batch support")

    old_send = stage_class._send_meta
    old_recv = stage_class._recv_meta
    old_infer = stage_class._forward_metadata_inference
    # Fail before changing methods if their positional contracts have changed.
    inspect.signature(old_send).bind(None, None, 0)
    inspect.signature(old_recv).bind(None, 0)

    @functools.wraps(old_send)
    def send_meta(self, meta, dst_stage):
        if not _is_npu_stage(self):
            return old_send(self, meta, dst_stage)
        peer = self._resolve_peer_global_rank(dst_stage)
        started = time.perf_counter()
        if trace:
            _emit(self, "send.begin", peer=peer)
        try:
            dist.send_object_list(
                [meta], dst=peer, group=self.group,
                device=self.device, use_batch=use_batch,
            )
        except Exception as exc:
            if trace:
                _emit(self, "send.error", peer=peer,
                      elapsed=time.perf_counter() - started, error=exc)
            raise
        if trace:
            _emit(self, "send.done", peer=peer,
                  elapsed=time.perf_counter() - started)

    @functools.wraps(old_recv)
    def recv_meta(self, src_stage):
        if not _is_npu_stage(self):
            return old_recv(self, src_stage)
        peer = self._resolve_peer_global_rank(src_stage)
        objects = [None]
        started = time.perf_counter()
        if trace:
            _emit(self, "recv.begin", peer=peer)
        try:
            dist.recv_object_list(
                objects, src=peer, group=self.group,
                device=self.device, use_batch=use_batch,
            )
        except Exception as exc:
            if trace:
                _emit(self, "recv.error", peer=peer,
                      elapsed=time.perf_counter() - started, error=exc)
            raise
        if trace:
            _emit(self, "recv.done", peer=peer,
                  elapsed=time.perf_counter() - started)
        return objects[0]

    @functools.wraps(old_infer)
    def infer(self, *args, **kwargs):
        if not trace or not _is_npu_stage(self):
            return old_infer(self, *args, **kwargs)
        started = time.perf_counter()
        _emit(self, "infer.begin")
        try:
            result = old_infer(self, *args, **kwargs)
        except Exception as exc:
            _emit(self, "infer.error", elapsed=time.perf_counter() - started,
                  error=exc)
            raise
        _emit(self, "infer.done", elapsed=time.perf_counter() - started)
        return result

    # Kimi K3 AttnResPipelineStage inherits these metadata methods. Its own
    # _compute_outputs remains untouched and still runs the actual stage.
    stage_class._send_meta = send_meta
    stage_class._recv_meta = recv_meta
    stage_class._forward_metadata_inference = infer
    setattr(stage_class, _STATE_ATTR, {
        "settings": (use_batch, trace),
        "originals": (old_send, old_recv, old_infer),
    })
    return True


def install(*, use_batch=False, trace=True):
    """Activate before PP construction, independently in every worker.

    Call after the existing torch_npu/NPU initialization and compatibility
    imports, before constructing the Trainer. Repeating the same call is safe.
    The module does not register the NPU backend; the existing setup owns it.
    """
    import torch.distributed as dist
    from torch.distributed.pipelining import PipelineStage

    added = _install_on(PipelineStage, dist, use_batch=use_batch, trace=trace)
    if added:
        print(
            f"[a5-pp-meta] installed rank={os.environ.get('RANK', '?')} "
            f"NPU metadata use_batch={use_batch}; trace={trace}; "
            "normal training P2P unchanged",
            flush=True,
        )
    return added


if __name__ == "__main__":
    print(__doc__)
