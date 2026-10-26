#!/usr/bin/env python3
# BSD 3-Clause License
#
# (c) Meta Platforms, Inc. and affiliates.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,this list
# of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this
# list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors may
# be used to endorse or promote products derived from this software without specific
# prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
# SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
# DAMAGE.

"""A5 K3 KDA hybrid patch v2. Run with the Python used by torchrun.

  python3 a5_kda_hybrid_patch.py --check
  python3 a5_kda_hybrid_patch.py --self-test-conv --device npu:0 --diagnose-device-conv
  python3 a5_kda_hybrid_patch.py --self-test --backend native --device npu:0
  python3 a5_kda_hybrid_patch.py --apply
  python3 a5_kda_hybrid_patch.py --probe
  python3 a5_kda_hybrid_patch.py --self-test --backend fused --device npu:0
  python3 a5_kda_hybrid_patch.py --benchmark --backend native --tokens 128,2048
  python3 a5_kda_hybrid_patch.py --restore

Works directly over the existing a5_kda_reference_patch.py installation.
Only attention/kda.py and attention/kda_npu_hybrid.py are written. The five
existing K3/torch/torch_npu PP/FSDP/compiler compatibility files are snapshotted
and checked unchanged. Existing reference helpers and all their backups stay.
Restore returns kda.py to its exact pre-hybrid contents (usually reference).
Stop old workers before applying. No packages are installed by this script.
Before --restore, remove the configure import/call from the NPU config; restart
workers after restoring. Existing reference and compatibility backups remain.

v2 changes validation only; the installed runtime is byte-identical to v1.
Short-conv output and all gradients are checked against independent CPU FP64
conv1d + SiLU, using the exact input values sent to the tested device. This
avoids NPU conv1d/HF32 affecting the accuracy oracle. Original tolerances stay.
Failures show dtype/case/history, max absolute error, relative L2 error and
the first mismatch. --self-test-conv tests only short-conv; it never creates
or changes a fused validation record. --diagnose-device-conv additionally
reports a device conv1d comparison without changing any precision settings.

In the existing NPU config, immediately before returning config, add:
  from torchtitan.models.common.attention.kda_npu_hybrid import configure
  return configure(config)
This checks CP=1, disables activation remat/checkpoint, and removes only the
gated_rmsnorm local compile region, following PR #12's observed workaround.
It preserves PP/FSDP settings and FlexAttention/Inductor configuration.

Runtime settings (all optional):
  A5_KDA_BACKEND=auto|native|fused|reference    default auto
  A5_KDA_CHUNK_SIZE=8|16|32|64                default 32
  A5_KDA_SOLVER=matmul|triangular             default matmul
  A5_KDA_FUSED_MIN_TOKENS=256                 threshold, not an autotuned optimum
  A5_KDA_VALIDATION_FILE=/absolute/path/.a5_kda_fused_verified.json

Native uses ordinary PyTorch FP32 block algebra with differentiable state;
reference is the slow token recurrence used only as an oracle/fallback option.
Fused requires fla_npu's PR #12 ctypes forward AND backward, BF16, K=V=128,
CP=1, matching heads, and a passed fused self-test record for the environment.
Auto uses native without that record. Actual kernel failures propagate; they
are never caught and retried on a potentially damaged NPU context.
Rerun the fused self-test after replacing CANN/custom-op binaries, even if a
package keeps the same version string. A validation record is not a universal
precision guarantee for every input shape or model distribution.

The fused adapter keeps L2 normalization and beta sigmoid in ordinary autograd,
raw bounded-gate gradients in AscendC, and converts BSND/BNSD at ABI boundaries.
Packed empty documents and capacity tails are supported. Each valid document
is independently padded to full 64-token kernel chunks and unpacked afterward.
Persistent/recurrent initial states and CP>1 are outside this training patch.

Only CPU PyTorch algebra/gradients, a mock fused ABI and source/restore fixtures
were tested during development. Real AscendC correctness, torch 2.14 ABI,
remat interactions, PP training and speedup require the A5 tests above.
Do not infer NPU kernel validation from the CPU tests or an import-only probe.

Source: https://gitcode.com/Ascend/torchtitan-ascend/pull/12/diffs
PR head reviewed: 5fd58439bdad23e505bb2a65def97e3306c9cc96
Kernel API: https://github.com/flashserve/flash-linear-attention-npu
Equations/oracle: https://github.com/meta-pytorch/attention-gym
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

VERSION = 2
MARKER = "A5_KDA_HYBRID_DISPATCH_V1"
BACKUP_SUFFIX = ".before_a5_kda_hybrid"
RUNTIME_SOURCE = '# BSD 3-Clause License\n#\n# (c) Meta Platforms, Inc. and affiliates.\n#\n# Redistribution and use in source and binary forms, with or without modification,\n# are permitted provided that the following conditions are met:\n#\n# 1. Redistributions of source code must retain the above copyright notice,this list\n# of conditions and the following disclaimer.\n#\n# 2. Redistributions in binary form must reproduce the above copyright notice, this\n# list of conditions and the following disclaimer in the documentation\n# and/or other materials provided with the distribution.\n#\n# 3. Neither the name of the copyright holder nor the names of its contributors may\n# be used to endorse or promote products derived from this software without specific\n# prior written permission.\n#\n# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY\n# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES\n# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT\n# SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,\n# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED\n# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR\n# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN\n# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN\n# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH\n# DAMAGE.\n\n"""K3 CP=1 KDA: ordinary PyTorch chunks + validated fla_npu AscendC kernels.\n\nThe block equations implement the same gated delta recurrence as Attention Gym.\nThe fused ABI/layout adapter follows Ascend torchtitan-ascend PR #12, head\n5fd58439bdad23e505bb2a65def97e3306c9cc96 (2026-10-19).\nNo FLA Triton kernels, optimizer changes or distributed patches are installed.\n"""\nfrom __future__ import annotations\n\nimport hashlib\nimport importlib\nimport importlib.metadata\nimport inspect\nimport json\nimport math\nimport os\nfrom pathlib import Path\nimport weakref\n\nimport torch\nimport torch.nn.functional as F\n\nABI = "A5_KDA_HYBRID_V1"\n_offset_cache = {}\n_messages = set()\n_VERIFYING = False\n_fused_api = None\n_validation_cache = {}\n\n\ndef _notice(key, message):\n    if key not in _messages:\n        _messages.add(key)\n        print(f"[a5-kda-hybrid rank={os.getenv(\'RANK\', \'0\')}] {message}", flush=True)\n\n\ndef _bounds(x, cu_seqlens):\n    if cu_seqlens is None:\n        return None\n    if x.shape[0] != 1:\n        raise ValueError("Packed KDA requires B=1")\n    if torch.is_tensor(cu_seqlens):\n        if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):\n            raise ValueError("cu_seqlens must be a one-dimensional integer tensor")\n        key = id(cu_seqlens)\n        try:\n            version = cu_seqlens._version\n        except RuntimeError:\n            version = None  # Inference tensors have no mutation counter.\n        cached = _offset_cache.get(key)\n        if version is not None and cached and cached[0]() is cu_seqlens and cached[1] == version:\n            offsets = cached[2]\n        else:\n            offsets = tuple(cu_seqlens.detach().cpu().tolist())\n            if len(_offset_cache) >= 64:\n                _offset_cache.clear()\n            _offset_cache[key] = (weakref.ref(cu_seqlens), version, offsets)\n    else:\n        offsets = tuple(cu_seqlens)\n    if (len(offsets) < 2 or any(type(v) is not int for v in offsets)\n            or offsets[0] != 0 or offsets[-1] > x.shape[1]\n            or any(a > b for a, b in zip(offsets, offsets[1:]))):\n        raise ValueError("Invalid packed offsets: expected 0 <= ... <= active_T <= capacity")\n    return offsets\n\n\ndef _validate(q, k, v, raw_gate, raw_beta, A_log, dt_bias, lower_bound):\n    if q.ndim != 4 or q.shape != k.shape or raw_gate.shape != q.shape:\n        raise ValueError("q/k/raw_gate must share [B,T,H,K]")\n    if v.shape[:-1] != q.shape[:-1] or raw_beta.shape != q.shape[:-1]:\n        raise ValueError("v and beta must share q\'s [B,T,H] prefix")\n    if q.shape[-1] != v.shape[-1] or min(q.shape) < 1:\n        raise ValueError("KDA requires nonempty dimensions and K=V")\n    if A_log.shape != (q.shape[2],) or dt_bias.numel() != q.shape[2] * q.shape[-1]:\n        raise ValueError("A_log must be [H] and dt_bias must contain H*K values")\n    tensors = (q, k, v, raw_gate, raw_beta, A_log, dt_bias)\n    if any(t.device != q.device or not t.is_floating_point() for t in tensors):\n        raise ValueError("KDA tensors must be floating point on the same device")\n    if any(t.dtype != q.dtype for t in (k, v)):\n        raise ValueError("q/k/v dtypes must match")\n    if not isinstance(lower_bound, (float, int)) or not -5 <= lower_bound < 0:\n        raise ValueError("This adapter supports bounded KDA gates in [-5,0)")\n\n\ndef _normalize(x):\n    work = x.double() if x.dtype == torch.float64 else x.float()\n    return (work * torch.rsqrt(work.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)\n\n\n@torch.compiler.disable\ndef prepare_inputs(q, k, raw_gate, raw_beta, A_log, dt_bias, *, lower_bound):\n    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32\n    with torch.autocast(device_type=q.device.type, enabled=False):\n        gate = float(lower_bound) * torch.sigmoid(\n            A_log.to(dtype).exp().view(1, 1, -1, 1)\n            * (raw_gate.to(dtype) + dt_bias.to(dtype).reshape(q.shape[2], q.shape[-1]))\n        )\n        return _normalize(q), _normalize(k), gate, raw_beta.to(dtype).sigmoid()\n\n\ndef _zeros_output(q, k, v, gate, beta):\n    # Retain zero gradients for all inputs, including an entirely empty pack.\n    link = sum(t[..., :0].sum() for t in (q, k, v, gate, beta))\n    return torch.zeros_like(v) + link.to(v.dtype)\n\n\ndef _left_solve(lower, rhs, solver):\n    size = lower.shape[-1]\n    eye = torch.eye(size, dtype=lower.dtype, device=lower.device)\n    if solver == "triangular":\n        return torch.linalg.solve_triangular(eye + lower, rhs, upper=False, unitriangular=True)\n    if solver != "matmul":\n        raise ValueError("A5_KDA_SOLVER must be matmul or triangular")\n    # L is strictly triangular: L**size=0. The finite product\n    # (I-L)(I+L**2)(I+L**4)... equals (I+L)^-1, with log2(size) steps.\n    power = -lower\n    inverse = eye + power\n    degree = 2\n    while degree < size:\n        power = power @ power\n        inverse = inverse @ (eye + power)\n        degree *= 2\n    return inverse @ rhs\n\n\ndef _native_sequence(q, k, v, gate, beta, chunk_size, solver, recurrent=False):\n    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32\n    q, k, v, gate, beta = (t.to(dtype).transpose(1, 2) for t in (q, k, v, gate, beta))\n    state = q.new_zeros(q.shape[0], q.shape[1], q.shape[-1], v.shape[-1])\n    scale = q.shape[-1] ** -0.5\n    outputs = []\n    if recurrent:\n        for pos in range(q.shape[2]):\n            state = state * gate[:, :, pos].exp().unsqueeze(-1)\n            delta = beta[:, :, pos].unsqueeze(-1) * (\n                v[:, :, pos] - (k[:, :, pos].unsqueeze(-2) @ state).squeeze(-2)\n            )\n            state = state + k[:, :, pos].unsqueeze(-1) * delta.unsqueeze(-2)\n            outputs.append(((q[:, :, pos] * scale).unsqueeze(-2) @ state).squeeze(-2).unsqueeze(2))\n    else:\n        for begin in range(0, q.shape[2], chunk_size):\n            qc, kc, vc, bc = (t[:, :, begin:begin + chunk_size] for t in (q, k, v, beta))\n            cumulative = gate[:, :, begin:begin + chunk_size].cumsum(2)\n            length = qc.shape[2]\n            upper = torch.ones(length, length, dtype=torch.bool, device=q.device).triu(1)\n            difference = cumulative.unsqueeze(3) - cumulative.unsqueeze(2)\n            relative = difference.masked_fill(upper.unsqueeze(-1), 0).exp()\n            # Stable pairwise decays are formed only within a small block;\n            # no division by an underflowed cumulative gate is performed.\n            kk = (kc.unsqueeze(3) * kc.unsqueeze(2) * relative).sum(-1)\n            qk = ((qc * scale).unsqueeze(3) * kc.unsqueeze(2) * relative).sum(-1).tril()\n            lower = (bc.unsqueeze(-1) * kk).tril(-1)\n            decay = cumulative.exp()\n            rhs = bc.unsqueeze(-1) * (vc - (kc * decay) @ state)\n            delta = _left_solve(lower, rhs, solver)\n            outputs.append((qc * scale * decay) @ state + qk @ delta)\n            last = cumulative[:, :, -1]\n            transported_k = kc * (last.unsqueeze(2) - cumulative).exp()\n            state = state * last.exp().unsqueeze(-1) + transported_k.transpose(-1, -2) @ delta\n    return torch.cat(outputs, dim=2).transpose(1, 2)\n\n\ndef _native(q, k, v, gate, beta, offsets, *, recurrent=False):\n    chunk_size = int(os.getenv("A5_KDA_CHUNK_SIZE", "32"))\n    if chunk_size not in (8, 16, 32, 64):\n        raise ValueError("A5_KDA_CHUNK_SIZE must be 8, 16, 32 or 64")\n    solver = os.getenv("A5_KDA_SOLVER", "matmul")\n    if offsets is None:\n        return _native_sequence(q, k, v, gate, beta, chunk_size, solver, recurrent).to(q.dtype)\n    pieces = []\n    for start, end in zip(offsets, offsets[1:]):\n        if end > start:\n            inputs = (t[:, start:end] for t in (q, k, v, gate, beta))\n            pieces.append(_native_sequence(*inputs, chunk_size, solver, recurrent))\n    if not pieces:\n        return _zeros_output(q, k, v, gate, beta)\n    result = torch.cat(pieces, dim=1).to(q.dtype)\n    tail = v.new_zeros(v.shape[0], v.shape[1] - offsets[-1], v.shape[2], v.shape[3])\n    return torch.cat((result, tail), dim=1)\n\n\ndef fused_api():\n    global _fused_api\n    if _fused_api is not None:\n        return _fused_api\n    try:\n        api = importlib.import_module("fla_npu.ops.ascendc._aclnn_ctypes")\n    except ImportError as exc:\n        raise RuntimeError("fla_npu AscendC KDA dependency is unavailable; use backend=native. "\n                           "Installing triton-ascend alone does not provide these kernels.") from exc\n    needed = {\n        "npu_chunk_kda_fwd": {"q", "k", "v", "g", "beta", "scale", "layout", "cu_seqlens",\n                               "safe_gate", "lower_bound", "use_gate_in_kernel", "A_log", "dt_bias", "disable_recompute"},\n        "npu_chunk_kda_bwd": {"q", "k", "v", "beta", "gk", "Aqk", "Akk", "w", "qg", "kg",\n                               "v_new", "h", "d_o", "scale", "raw_g", "A_log", "dt_bias", "cu_seqlens"},\n    }\n    for name, required in needed.items():\n        function = getattr(api, name, None)\n        if not callable(function) or not required.issubset(inspect.signature(function).parameters):\n            raise RuntimeError(f"Unsupported fla_npu ABI for {name}; expected the PR #12 ctypes contract")\n    _fused_api = api\n    return api\n\n\ndef fingerprint(heads):\n    versions = {}\n    for name in ("torch", "torch-npu", "flash-linear-attention-npu-a5", "flash-linear-attention-npu"):\n        try:\n            versions[name] = importlib.metadata.version(name)\n        except importlib.metadata.PackageNotFoundError:\n            versions[name] = None\n    api = fused_api()\n    module_path = Path(inspect.getfile(api))\n    cann = {}\n    for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH"):\n        roots = os.getenv(name, "").split(":")\n        for value in filter(None, roots):\n            root = Path(value).resolve()\n            cann[f"{name}:{value}"] = str(root)\n            for relative in ("version.info", "version.cfg", "ascend_install.info", "opp/version.info"):\n                info = root / relative\n                if info.is_file():\n                    cann[str(info)] = hashlib.sha256(info.read_bytes()).hexdigest()\n    return {"abi": ABI, "runtime_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),\n            "versions": versions, "ctypes_sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),\n            "device": torch.npu.get_device_name(), "heads": heads, "dtype": "bfloat16", "cann": cann}\n\n\ndef validation_path():\n    return Path(os.getenv("A5_KDA_VALIDATION_FILE", ".a5_kda_fused_verified.json")).resolve()\n\n\ndef _verified(heads):\n    if _VERIFYING:\n        return True\n    path = validation_path()\n    if not path.is_file():\n        return False\n    status = path.stat()\n    key = (str(path), status.st_mtime_ns, status.st_size, heads)\n    if key in _validation_cache:\n        return _validation_cache[key]\n    record = json.loads(path.read_text())\n    result = record.get("fingerprint") == fingerprint(heads) and record.get("forward_and_backward_passed") is True\n    _validation_cache.clear()\n    _validation_cache[key] = result\n    return result\n\n\nclass _FusedKDA(torch.autograd.Function):\n    @staticmethod\n    def forward(ctx, q, k, v, raw_gate, beta, A_log, dt_bias, offsets, lower_bound):\n        values = fused_api().npu_chunk_kda_fwd(\n            q.contiguous(), k.contiguous(), v.contiguous(), raw_gate.contiguous(), beta.contiguous(),\n            scale=q.shape[-1] ** -0.5, chunk_size=64, layout="BSND", initial_state=None,\n            output_final_state=False, cu_seqlens=list(offsets) if offsets is not None else None,\n            chunk_indices=None, safe_gate=True, lower_bound=float(lower_bound),\n            use_gate_in_kernel=True, A_log=A_log.contiguous(), dt_bias=dt_bias.reshape(-1).contiguous(),\n            disable_recompute=True,\n        )\n        if not isinstance(values, (tuple, list)) or len(values) != 12:\n            raise RuntimeError("Unexpected AscendC KDA forward result; expected 12 outputs")\n        out, _, gk, aqk, akk, w, _u, qg, kg, v_new, h, _initial = values\n        ctx.save_for_backward(q, k, v, raw_gate, beta, A_log, dt_bias, gk, aqk, akk, w, qg, kg, v_new, h)\n        ctx.offsets, ctx.lower_bound = offsets, float(lower_bound)\n        return out.to(q.dtype)\n\n    @staticmethod\n    def backward(ctx, grad_output):\n        q, k, v, raw_gate, beta, A_log, dt_bias, gk, aqk, akk, w, qg, kg, v_new, h = ctx.saved_tensors\n        packed = ctx.offsets is not None\n        def token(x):\n            value = x.transpose(1, 2).contiguous()\n            return value[0] if packed else value\n        def saved(x):\n            return x[0].contiguous() if packed else x.contiguous()\n        values = fused_api().npu_chunk_kda_bwd(\n            token(q), token(k), token(v), token(beta), saved(gk), saved(aqk), saved(akk), saved(w),\n            saved(qg), saved(kg), saved(v_new), saved(h), token(grad_output), q.shape[-1] ** -0.5,\n            raw_g=token(raw_gate), A_log=A_log.contiguous(), dt_bias=dt_bias.reshape(q.shape[2], q.shape[-1]).contiguous(),\n            chunk_size=64, safe_gate=True, lower_bound=ctx.lower_bound, use_gate_in_kernel=True,\n            cu_seqlens=list(ctx.offsets) if packed else None,\n        )\n        if not isinstance(values, (tuple, list)) or len(values) != 8:\n            raise RuntimeError("Unexpected AscendC KDA backward result; expected 8 outputs")\n        dq, dk, dv, db, dg, _dh0, dA, dbias = values\n        if any(t is None for t in (dq, dk, dv, db, dg, dA, dbias)):\n            raise RuntimeError("AscendC KDA did not return every required training gradient")\n        def restore(x, like):\n            if packed:\n                x = x.unsqueeze(0)\n            x = x.transpose(1, 2).contiguous()\n            if x.shape != like.shape:\n                raise RuntimeError(f"AscendC gradient shape {tuple(x.shape)} != {tuple(like.shape)}")\n            return x.to(like.dtype)\n        return (restore(dq, q), restore(dk, k), restore(dv, v), restore(dg, raw_gate),\n                restore(db, beta), dA.reshape_as(A_log).to(A_log.dtype),\n                dbias.reshape_as(dt_bias).to(dt_bias.dtype), None, None)\n\n\ntry:\n    import spmd_types as _spmd\nexcept ImportError:\n    pass\nelse:\n    _spmd.register_local_autograd_function(_FusedKDA)\n\n\ndef _padded_fused(q, k, v, raw_gate, beta, A_log, dt_bias, offsets, lower_bound):\n    # Pad each document independently. Kernel chunks are always full, valid\n    # tokens remain causal, and ordinary autograd maps padded gradients back.\n    spans = [(0, q.shape[1])] if offsets is None else list(zip(offsets, offsets[1:]))\n    pieces = [[] for _ in range(5)]\n    lengths, padded_offsets = [], [0]\n    for start, end in spans:\n        if start == end:\n            continue\n        length = end - start\n        padded = ((length + 63) // 64) * 64\n        lengths.append(length)\n        padded_offsets.append(padded_offsets[-1] + padded)\n        for target, value in zip(pieces, (q, k, v, raw_gate, beta)):\n            part = value[:, start:end]\n            zeros = value.new_zeros((value.shape[0], padded - length, *value.shape[2:]))\n            target.append(torch.cat((part, zeros), dim=1).contiguous())\n    if not lengths:\n        return _zeros_output(q, k, v, raw_gate, beta) + (A_log.sum() + dt_bias.sum()).to(q.dtype) * 0\n    args = [torch.cat(parts, dim=1) for parts in pieces]\n    out = _FusedKDA.apply(*args, A_log, dt_bias, tuple(padded_offsets) if offsets is not None else None, lower_bound)\n    result = torch.cat([out[:, begin:begin + length] for begin, length in zip(padded_offsets, lengths)], dim=1)\n    if offsets is not None:\n        tail = v.new_zeros(v.shape[0], v.shape[1] - offsets[-1], v.shape[2], v.shape[3])\n        result = torch.cat((result, tail), dim=1)\n    return result\n\n\n@torch.compiler.disable\ndef kernel(q, k, v, raw_gate, raw_beta, A_log, dt_bias, *, lower_bound, cu_seqlens=None, backend=None):\n    _validate(q, k, v, raw_gate, raw_beta, A_log, dt_bias, lower_bound)\n    offsets = _bounds(q, cu_seqlens)\n    mode = backend or os.getenv("A5_KDA_BACKEND", "auto")\n    if mode not in {"auto", "native", "fused", "reference"}:\n        raise ValueError("A5_KDA_BACKEND must be auto, native, fused or reference")\n    active = q.shape[1] if offsets is None else offsets[-1]\n    reason = "explicit backend"\n    if mode in {"auto", "fused"}:\n        eligible = q.device.type == "npu" and q.dtype == torch.bfloat16 and q.shape[-1] == 128\n        threshold = int(os.getenv("A5_KDA_FUSED_MIN_TOKENS", "256"))\n        if threshold < 1:\n            raise ValueError("A5_KDA_FUSED_MIN_TOKENS must be positive")\n        validated = False\n        if eligible and (active >= threshold or mode == "fused"):\n            try:\n                validated = _verified(q.shape[2])\n            except (RuntimeError, OSError, ValueError) as exc:\n                if mode == "fused":\n                    raise\n                reason = str(exc).splitlines()[0]\n        else:\n            reason = "native shape/device or below fused token threshold"\n        if mode == "fused" and not (eligible and validated):\n            raise RuntimeError("Fused mode requires NPU BF16 K=V=128 and a matching passed --self-test --backend fused record")\n        mode = "fused" if eligible and validated else "native"\n        if not validated and reason == "explicit backend":\n            reason = "no matching fused validation record; using ordinary PyTorch chunks"\n    _notice((mode, q.shape[1], q.shape[2], q.dtype), f"backend={mode}, capacity={q.shape[1]}, active={active}, heads={q.shape[2]}, reason={reason}")\n    with torch.autocast(device_type=q.device.type, enabled=False):\n        if mode == "fused":\n            # Keep normalization/sigmoid outside the custom Function: ordinary\n            # autograd provides their exact chain rules for the original leaves.\n            return _padded_fused(_normalize(q), _normalize(k), v, raw_gate.float(), raw_beta.float().sigmoid(),\n                                 A_log.float(), dt_bias.float(), offsets, lower_bound).contiguous()\n        qn, kn, gate, beta = prepare_inputs(q, k, raw_gate, raw_beta, A_log, dt_bias, lower_bound=lower_bound)\n        return _native(qn, kn, v, gate, beta, offsets, recurrent=mode == "reference").contiguous()\n\n\n@torch.compiler.disable\ndef short_conv(x, weight, initial_state=None, *, cu_seqlens=None):\n    if x.ndim != 3 or weight.ndim != 2 or x.shape[-1] != weight.shape[0] or weight.shape[1] < 1:\n        raise ValueError("short_conv expects [B,T,C] and [C,W], W>=1")\n    offsets = _bounds(x, cu_seqlens)\n    if initial_state is not None:\n        sequences = x.shape[0] if offsets is None else len(offsets) - 1\n        if initial_state.shape != (sequences, weight.shape[1] - 1, x.shape[-1]):\n            raise ValueError("Convolution initial_state must be [documents,W-1,C]")\n        # Retain the general history path; training\'s usual no-history path\n        # below vectorizes over all documents and loops over W, not T.\n        spans = [(b, 0, x.shape[1]) for b in range(x.shape[0])] if offsets is None else [(0, s, e) for s, e in zip(offsets, offsets[1:])]\n        pieces = []\n        for doc, (batch, start, end) in enumerate(spans):\n            if start == end:\n                continue\n            part = torch.cat((initial_state[doc:doc + 1].float(), x[batch:batch + 1, start:end].float()), 1)\n            result = sum(part[:, tap:tap + end - start] * weight[:, tap].float() for tap in range(weight.shape[1]))\n            pieces.append(F.silu(result).to(x.dtype))\n        if offsets is None:\n            return torch.cat(pieces, 0)\n        if not pieces:\n            return x * 0 + (weight.sum() + initial_state.sum()).to(x.dtype) * 0\n        return torch.cat((*pieces, x[:, offsets[-1]:] * 0), 1)\n    active = x.shape[1] if offsets is None else offsets[-1]\n    starts = [0] * x.shape[1]\n    if offsets is not None:\n        for start, end in zip(offsets, offsets[1:]):\n            starts[start:end] = [start] * (end - start)\n    starts = torch.tensor(starts, device=x.device, dtype=torch.long)\n    positions = torch.arange(x.shape[1], device=x.device)\n    with torch.autocast(device_type=x.device.type, enabled=False):\n        xf, wf = x.float(), weight.float()\n        result = xf * 0 + wf.sum() * 0\n        for back in range(weight.shape[1]):\n            source = positions - back\n            valid = (source >= starts) & (positions < active)\n            gathered = xf.index_select(1, source.clamp_min(0))\n            result = result + torch.where(valid[None, :, None], gathered, 0) * wf[:, weight.shape[1] - 1 - back]\n        return F.silu(result).to(x.dtype)\n\n\ndef configure(config):\n    """Apply only the PR\'s measured recomputation workaround to a config.\n\n    Call immediately before returning the existing NPU config. PP/FSDP,\n    FlexAttention and the installed API compatibility patches stay intact.\n    """\n    parallelism = config.parallelism\n    if getattr(parallelism, "context_parallel_degree", 1) != 1:\n        raise ValueError("KDA hybrid v1 supports context_parallel_degree=1")\n    for field in ("activation_remat", "activation_checkpoint"):\n        if hasattr(config, field):\n            setattr(config, field, None)\n    regions = getattr(config.model, "local_compile_regions", None)\n    if regions is not None:\n        config.model.local_compile_regions = [r for r in regions if r != "gated_rmsnorm"]\n    _notice("configured", "KDA hybrid config: CP=1, activation remat disabled, gated_rmsnorm region eager")\n    return config\n'
VALIDATION_SOURCE = '# BSD 3-Clause License\n#\n# (c) Meta Platforms, Inc. and affiliates.\n#\n# Redistribution and use in source and binary forms, with or without modification,\n# are permitted provided that the following conditions are met:\n#\n# 1. Redistributions of source code must retain the above copyright notice,this list\n# of conditions and the following disclaimer.\n#\n# 2. Redistributions in binary form must reproduce the above copyright notice, this\n# list of conditions and the following disclaimer in the documentation\n# and/or other materials provided with the distribution.\n#\n# 3. Neither the name of the copyright holder nor the names of its contributors may\n# be used to endorse or promote products derived from this software without specific\n# prior written permission.\n#\n# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY\n# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES\n# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT\n# SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,\n# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED\n# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR\n# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN\n# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN\n# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH\n# DAMAGE.\n\n"""Real torch forward/gradient tests and synchronized microbenchmarks."""\nimport json\nimport math\nimport os\nfrom pathlib import Path\nimport statistics\nimport time\n\n\ndef _sync(torch, device):\n    if device.type == "npu":\n        torch.npu.synchronize(device)\n    elif device.type == "cuda":\n        torch.cuda.synchronize(device)\n\n\ndef _inputs(torch, batch, tokens, heads, dim, dtype, device):\n    # Reproduce QKV slices with nonzero offsets and noncontiguous strides.\n    mixed = torch.randn(batch, tokens, 3, heads, dim, device=device, dtype=dtype)\n    qkv = [mixed[:, :, i].detach().requires_grad_() for i in range(3)]\n    return qkv + [torch.randn_like(qkv[0]).requires_grad_(),\n                  torch.randn(batch, tokens, heads, device=device, dtype=dtype).requires_grad_(),\n                  torch.zeros(heads, device=device, requires_grad=True),\n                  (torch.randn(heads, dim, device=device) * 0.1).requires_grad_()]\n\n\ndef _copy_leaves(values):\n    return [v.detach().clone().requires_grad_() for v in values]\n\n\ndef _compare(torch, actual, expected, label, dtype):\n    # Compare detached values on CPU in FP64. In particular, do not use an\n    # NPU convolution or a reduced-precision device norm as the accuracy oracle.\n    a = actual.detach().to(device="cpu", dtype=torch.float64)\n    e = expected.detach().to(device="cpu", dtype=torch.float64)\n    if a.shape != e.shape:\n        raise AssertionError(f"{label}: shape mismatch: actual={tuple(a.shape)}, expected={tuple(e.shape)}")\n    for name, value in (("actual", a), ("expected", e)):\n        if not torch.isfinite(value).all().item():\n            raise AssertionError(f"{label}: non-finite {name} values")\n    tolerance = {"rtol": 0.04, "atol": 0.003} if dtype == torch.bfloat16 else {"rtol": 5e-4, "atol": 5e-5}\n    difference = (a - e).abs()\n    norm = e.norm().item()\n    relative = difference.norm().item() / max(norm, 1e-12)\n    mismatch = difference > tolerance["atol"] + tolerance["rtol"] * e.abs()\n    stats = (f"max_abs={difference.max().item() if difference.numel() else 0:.9g}, "\n             f"relative_l2={relative:.9g}, mismatched={mismatch.sum().item()}/{a.numel()}, "\n             f"rtol={tolerance[\'rtol\']}, atol={tolerance[\'atol\']}")\n    if mismatch.any().item():\n        index = tuple(mismatch.nonzero()[0].tolist())\n        stats += f", first_mismatch={index}, actual={a[index].item():.17g}, expected={e[index].item():.17g}"\n    try:\n        # A constant msg=label in v1 hid the useful default assert_close report.\n        torch.testing.assert_close(a, e, **tolerance)\n    except AssertionError as exc:\n        raise AssertionError(f"{label}\\n{stats}\\n{exc}") from None\n    if norm > 1e-5 and relative > (0.04 if dtype == torch.bfloat16 else 5e-4):\n        raise AssertionError(f"{label}: relative L2 error exceeds tolerance\\n{stats}")\n    return relative\n\n\ndef _cpu_fp64_short_conv_oracle(torch, x, weight, history, offsets):\n    """Independent depthwise cross-correlation, document resets, then SiLU.\n\n    Leaves contain exactly the values sent to the tested device, promoted to\n    CPU FP64. No training runtime function or NPU conv1d enters this graph.\n    Keeping the oracle in FP64 also gives independent input/weight/history\n    gradients without HF32 convolution settings affecting the result.\n    """\n    leaves = [x, weight] + ([] if history is None else [history])\n    if any(t.device.type != "cpu" or t.dtype != torch.float64 for t in leaves):\n        raise ValueError("Short-conv oracle requires CPU FP64 leaves")\n    batch, tokens, channels = x.shape\n    width = weight.shape[1]\n    spans = ([(b, 0, tokens) for b in range(batch)] if offsets is None\n             else [(0, start, end) for start, end in zip(offsets, offsets[1:])])\n    pieces = []\n    for doc, (b, start, end) in enumerate(spans):\n        if start == end:\n            continue\n        part = x[b:b + 1, start:end].transpose(1, 2)\n        padded = (torch.nn.functional.pad(part, (width - 1, 0)) if history is None\n                  else torch.cat((history[doc:doc + 1].transpose(1, 2), part), 2))\n        convolved = torch.nn.functional.conv1d(padded, weight[:, None], groups=channels)\n        pieces.append(torch.nn.functional.silu(convolved.transpose(1, 2)))\n    # Even a pack of only empty documents must have defined zero gradients.\n    link = weight.reshape(-1)[:0].sum()\n    if history is not None:\n        link = link + history.reshape(-1)[:0].sum()\n    if not pieces:\n        return x * 0 + link\n    if offsets is None:\n        return torch.cat(pieces, 0) + link\n    return torch.cat((*pieces, x[:, offsets[-1]:] * 0), 1) + link\n\n\ndef run_short_conv_tests(module, *, device_name, diagnose_device_conv=False):\n    torch = module.torch\n    if device_name.startswith("npu"):\n        import torch_npu  # noqa: F401\n    device = torch.device(device_name)\n    if device.type == "npu":\n        torch.npu.set_device(device)\n        conv_settings = getattr(getattr(torch, "npu", None), "conv", None)\n        print(f"Short-conv diagnostics: torch.npu.conv.allow_hf32={getattr(conv_settings, \'allow_hf32\', \'unavailable\')} (unchanged)", flush=True)\n    if device.type == "cpu":\n        torch.set_num_threads(1)\n    # A local CPU generator makes standalone and full self-tests exercise the\n    # same values, independently of the preceding KDA cases and the NPU RNG.\n    generator = torch.Generator(device="cpu").manual_seed(1701)\n    cases = [("dense", 1, 17, 4, None), ("dense-batch", 2, 17, 4, None),\n             ("packed-empty-tail", 1, 17, 4, [0, 5, 5, 13]),\n             ("packed-all-empty", 1, 17, 4, [0, 0, 0]),\n             ("dense-width1", 2, 9, 1, None),\n             ("packed-width1", 1, 17, 1, [0, 1, 1, 13])]\n    channels = 6\n    maximum_error = 0.0\n    print("Short-conv oracle: independent CPU FP64 conv1d + SiLU; original tolerances retained.", flush=True)\n    for dtype in (torch.float32, torch.bfloat16):\n        for label, batch, tokens, width, offsets in cases:\n            # Include the noncontiguous channel/weight views seen in training.\n            xb = torch.randn(batch, tokens, channels * 2, generator=generator, dtype=dtype).to(device)\n            wb = torch.randn(channels, width * 2, generator=generator, dtype=dtype).to(device)\n            x = xb[..., 1::2].detach().requires_grad_()\n            weight = wb[:, 1::2].detach().requires_grad_()\n            documents = batch if offsets is None else len(offsets) - 1\n            initial = torch.randn(documents, width - 1, channels, generator=generator, dtype=dtype).to(device).requires_grad_()\n            cu = torch.tensor(offsets, dtype=torch.int32, device=device) if offsets is not None else None\n            for history in (None, initial):\n                name = f"short-conv {dtype} {label} {\'zero-history\' if history is None else \'initial-state\'}"\n                print(f"CHECK {name}", flush=True)\n                leaves = [x, weight] + ([] if history is None else [history])\n                gold = [v.detach().to(device="cpu", dtype=torch.float64).clone().requires_grad_() for v in leaves]\n                expected = _cpu_fp64_short_conv_oracle(torch, gold[0], gold[1], None if history is None else gold[2], offsets)\n                actual = module.short_conv(x, weight, history, cu_seqlens=cu)\n                _sync(torch, device)\n                maximum_error = max(maximum_error, _compare(torch, actual, expected, f"{name} output", dtype))\n                dy = torch.randn(actual.shape, generator=generator, dtype=dtype).to(device)\n                ga = torch.autograd.grad(actual, leaves, grad_outputs=dy)\n                ge = torch.autograd.grad(expected, gold, grad_outputs=dy.detach().to(device="cpu", dtype=torch.float64))\n                _sync(torch, device)\n                for grad_name, a, e in zip(("x", "weight", "initial_state"), ga, ge):\n                    maximum_error = max(maximum_error, _compare(torch, a, e, f"{name} gradient {grad_name}", dtype))\n                if offsets is not None and offsets[-1] < tokens:\n                    assert torch.count_nonzero(actual[:, offsets[-1]:]).item() == 0, f"{name}: output tail is not zero"\n                    assert torch.count_nonzero(ga[0][:, offsets[-1]:]).item() == 0, f"{name}: input-gradient tail is not zero"\n                print(f"PASS {name}: output + all {len(leaves)} gradients vs CPU FP64", flush=True)\n                if diagnose_device_conv and dtype == torch.float32 and label == "dense" and history is None:\n                    # Reproduce v1\'s device oracle for diagnosis only. The\n                    # independent CPU FP64 checks above remain mandatory.\n                    padded = torch.nn.functional.pad(x.detach().transpose(1, 2), (width - 1, 0))\n                    legacy = torch.nn.functional.silu(torch.nn.functional.conv1d(padded, weight.detach()[:, None], groups=channels).transpose(1, 2))\n                    _sync(torch, device)\n                    delta = legacy.detach().to(device="cpu", dtype=torch.float64) - expected.detach()\n                    close = torch.allclose(legacy.detach().to(device="cpu", dtype=torch.float64), expected.detach(), rtol=5e-4, atol=5e-5)\n                    print(f"DIAGNOSTIC device conv1d vs CPU FP64: max_abs={delta.abs().max().item():.9g}, "\n                          f"relative_l2={delta.norm().item() / max(expected.detach().norm().item(), 1e-12):.9g}, "\n                          f"passes_original_elementwise_tolerance={close}; device conv1d is not the oracle", flush=True)\n    print(f"PASS all short-conv checks; maximum relative L2 error={maximum_error:.9g}", flush=True)\n    return maximum_error\n\n\ndef run_tests(module, *, device_name, backend, heads=4, dim=128, write_record=True, diagnose_device_conv=False):\n    torch = module.torch\n    if device_name.startswith("npu"):\n        import torch_npu  # noqa: F401\n    device = torch.device(device_name)\n    if device.type == "npu":\n        torch.npu.set_device(device)\n    if backend == "fused" and (device.type != "npu" or dim != 128):\n        raise ValueError("Real fused self-test requires --device npu:N --dim 128")\n    if backend not in {"native", "fused"}:\n        raise ValueError("Self-test --backend must be native or fused")\n    if backend == "fused" and write_record:\n        record_path = module.validation_path()\n        if record_path.exists():\n            prior = json.loads(record_path.read_text())\n            if prior.get("fingerprint", {}).get("abi") != module.ABI:\n                raise ValueError(f"Refusing to overwrite an unrelated validation file: {record_path}")\n            # A failed or interrupted retest must not leave an earlier success\n            # authorizing fused execution in the next training process.\n            record_path.unlink()\n    torch.manual_seed(17)\n    if device.type == "cpu":\n        torch.set_num_threads(1)\n    cases = [("dense-short", 1, 7, None), ("dense-cross-chunk", 2, 65, None),\n             ("packed-full", 1, 128, [0, 64, 128]),\n             ("packed-empty-tail", 1, 97, [0, 32, 32, 65]),\n             ("packed-single-token-tail", 1, 129, [0, 64, 129]),\n             ("dense-256", 1, 256, None),\n             ("packed-512", 1, 512, [0, 128, 256, 512]),\n             ("all-empty", 1, 17, [0, 0, 0])]\n    dtypes = (torch.bfloat16,) if backend == "fused" else (torch.float32, torch.bfloat16)\n    maximum_error = 0.0\n    module._VERIFYING = True\n    try:\n        for dtype in dtypes:\n            for label, batch, tokens, offsets in cases:\n                leaves = _inputs(torch, batch, tokens, heads, dim, dtype, device)\n                expected_leaves = _copy_leaves(leaves)\n                cu = torch.tensor(offsets, dtype=torch.int32, device=device) if offsets is not None else None\n                expected = module.kernel(*expected_leaves, lower_bound=-5.0, cu_seqlens=cu, backend="reference")\n                actual = module.kernel(*leaves, lower_bound=-5.0, cu_seqlens=cu, backend=backend)\n                assert actual.is_contiguous(), "KDA output must use a contiguous caller layout"\n                _sync(torch, device)\n                maximum_error = max(maximum_error, _compare(torch, actual, expected, f"{label} output", dtype))\n                dy = torch.randn_like(actual)\n                actual_grads = torch.autograd.grad((actual * dy).sum(), leaves)\n                expected_grads = torch.autograd.grad((expected * dy).sum(), expected_leaves)\n                _sync(torch, device)\n                for name, grad, expected_grad in zip(("q", "k", "v", "raw_gate", "raw_beta", "A_log", "dt_bias"), actual_grads, expected_grads):\n                    maximum_error = max(maximum_error, _compare(torch, grad, expected_grad, f"{label} gradient {name}", dtype))\n                if offsets is not None and offsets[-1] < tokens:\n                    assert torch.count_nonzero(actual[:, offsets[-1]:]).item() == 0\n                    for grad in actual_grads[:5]:\n                        assert torch.count_nonzero(grad[:, offsets[-1]:]).item() == 0\n                print(f"PASS {backend} {dtype} {label}: output + all 7 gradients", flush=True)\n\n        maximum_error = max(maximum_error, run_short_conv_tests(module, device_name=device_name,\n                                                               diagnose_device_conv=diagnose_device_conv))\n        _sync(torch, device)\n    finally:\n        module._VERIFYING = False\n    print(f"PASS all {backend} checks; maximum relative L2 error={maximum_error:.6g}", flush=True)\n    if backend == "fused" and write_record:\n        record = {"fingerprint": module.fingerprint(heads), "forward_and_backward_passed": True,\n                  "maximum_relative_l2_error": maximum_error, "cases": [case[0] for case in cases],\n                  "timestamp": time.time()}\n        path = module.validation_path()\n        path.parent.mkdir(parents=True, exist_ok=True)\n        temporary = path.with_suffix(path.suffix + ".tmp")\n        temporary.write_text(json.dumps(record, indent=2) + "\\n")\n        temporary.replace(path)\n        print(f"Validated fused record: {path}", flush=True)\n    return maximum_error\n\n\ndef benchmark(module, *, device_name, backend, tokens, heads, dim, iterations):\n    torch = module.torch\n    if device_name.startswith("npu"):\n        import torch_npu  # noqa: F401\n    device = torch.device(device_name)\n    if device.type == "npu":\n        torch.npu.set_device(device)\n    if device.type == "cpu":\n        torch.set_num_threads(1)\n    dtype = torch.bfloat16\n    for capacity in tokens:\n        # Fixed logical document length makes microbatch-capacity comparisons meaningful.\n        offsets = list(range(0, capacity, 128)) + [capacity]\n        cu = torch.tensor(offsets, dtype=torch.int32, device=device)\n        leaves = _inputs(torch, 1, capacity, heads, dim, dtype, device)\n        def step():\n            output = module.kernel(*leaves, lower_bound=-5.0, cu_seqlens=cu, backend=backend)\n            output.float().square().mean().backward()\n            for tensor in leaves:\n                tensor.grad = None\n        step()\n        _sync(torch, device)\n        times = []\n        for _ in range(iterations):\n            _sync(torch, device)\n            begin = time.perf_counter()\n            step()\n            _sync(torch, device)\n            times.append(time.perf_counter() - begin)\n        seconds = statistics.median(times)\n        print(json.dumps({"backend": backend, "tokens": capacity, "logical_document_length": 128,\n                          "heads": heads, "dim": dim, "median_forward_backward_ms": seconds * 1000,\n                          "microseconds_per_token": seconds * 1e6 / capacity,\n                          "standalone_tokens_per_second": capacity / seconds}), flush=True)\n'


def _one(values, label):
    result = list(values)
    if len(result) != 1:
        raise ValueError(f"{label}: expected one match, found {len(result)}; no files changed")
    return result[0]


def _method(tree, owner, name, required):
    cls = _one((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner), owner)
    method = _one((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name), owner + "." + name)
    arguments = {a.arg for a in method.args.args + method.args.kwonlyargs}
    if not set(required).issubset(arguments):
        raise ValueError(f"Unrecognized {owner}.{name} signature; inspect the local source")
    return method


def patch_source(source):
    if MARKER in source:
        return source
    if "_a5_hybrid_kernel" in source:
        raise ValueError("A different KDA hybrid dispatch already exists")
    tree = ast.parse(source)
    forward = _method(tree, "KDAKernel", "forward", (
        "q_1THK", "k_1THK", "v_1THV", "raw_gate_1THK", "raw_beta_1TH", "A_log_H", "dt_bias_HK", "cu_seqlens"))
    convolution = _method(tree, "InnerKDA", "short_convolution", ("qkv_1TC", "conv_weight_C1W", "initial_state", "cu_seqlens", "routing"))
    stages = _method(tree, "InnerKDA", "run_stages", ("query_TC", "routing"))
    prefixes = (
        (forward, '''        if q_1THK.device.type == "npu":
            return _a5_hybrid_kernel(
                q_1THK, k_1THK, v_1THV, raw_gate_1THK, raw_beta_1TH,
                A_log_H, dt_bias_HK, lower_bound=self.lower_bound,
                cu_seqlens=cu_seqlens,
            )
'''),
        (convolution, '''        if qkv_1TC.device.type == "npu":
            if routing is not None:
                raise NotImplementedError("KDA hybrid requires context_parallel_degree=1")
            return _a5_hybrid_short_conv(
                qkv_1TC, conv_weight_C1W[:, 0], initial_state,
                cu_seqlens=cu_seqlens,
            )
'''),
        (stages, '''        if query_TC.device.type == "npu" and routing is not None:
            raise NotImplementedError("KDA hybrid requires context_parallel_degree=1")
'''),
    )
    lines = source.splitlines(keepends=True)
    edits = []
    for method, prefix in prefixes:
        body = method.body
        index = 1 if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str) else 0
        if index >= len(body):
            raise ValueError("Empty KDA method body is not supported")
        edits.append((body[index].lineno - 1, prefix))
    futures = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    if futures:
        import_offset = max(n.end_lineno for n in futures)
    else:
        first = tree.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            import_offset = first.end_lineno
        else:
            import_offset = first.lineno - 1
    edits.append((import_offset, f'''\n# {MARKER}
from .kda_npu_hybrid import (
    kernel as _a5_hybrid_kernel,
    short_conv as _a5_hybrid_short_conv,
)
'''))
    for offset, value in sorted(edits, reverse=True):
        lines.insert(offset, value)
    result = "".join(lines)
    ast.parse(result)
    return result


def _locations(repo, site_packages):
    def package_file(distribution, relative):
        if site_packages is not None:
            return site_packages.resolve() / relative
        return Path(metadata.distribution(distribution).locate_file(relative)).resolve()
    return {
        "kimi": repo.resolve() / "torchtitan/models/kimi_k3/pipeline_parallel/stage.py",
        "select": package_file("torch-npu", "torch_npu/_inductor/select_algorithm.py"),
        "fsdp": package_file("torch", "torch/distributed/fsdp/_fully_shard/_fully_shard.py"),
        "stage": package_file("torch", "torch/distributed/pipelining/stage.py"),
        "schedules": package_file("torch", "torch/distributed/pipelining/schedules.py"),
        "kda": repo.resolve() / "torchtitan/models/common/attention/kda.py",
        "helper": repo.resolve() / "torchtitan/models/common/attention/kda_npu_hybrid.py",
    }


def _protected(paths):
    return {paths[key]: paths[key].read_bytes() for key in ("kimi", "select", "fsdp", "stage", "schedules")}


def _assert_protected(snapshot):
    for path, data in snapshot.items():
        if path.read_bytes() != data:
            raise ValueError(f"Protected compatibility file changed concurrently: {path}")


def _atomic_write(path, data):
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as output:
            output.write(data)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def install(args):
    paths = _locations(args.repo, args.site_packages)
    protected = _protected(paths)
    path, helper = paths["kda"], paths["helper"]
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    source = path.read_text()
    original = backup.read_text() if backup.exists() else source
    if MARKER in source:
        if not backup.exists() or patch_source(original) != source:
            raise ValueError("KDA file/backup changed after hybrid install; preserve and reconcile edits first")
        if helper.exists() and helper.read_text() != RUNTIME_SOURCE:
            raise ValueError("Hybrid runtime changed after install; refusing to overwrite edits")
    else:
        if backup.exists() and original != source:
            raise ValueError(f"Existing hybrid backup differs: {backup}")
        if helper.exists() and helper.read_text() != RUNTIME_SOURCE:
            raise ValueError(f"An unrelated helper already exists: {helper}")
    if args.restore:
        if MARKER not in source:
            print("No installed hybrid dispatch needs restoring.")
            return
        desired = {path: original.encode(), helper: None}
    else:
        desired = {path: patch_source(original).encode(), helper: RUNTIME_SOURCE.encode()}
    changes = {p: data for p, data in desired.items() if (p.read_bytes() if p.exists() else None) != data}
    if not args.apply and not args.restore:
        for changed, data in changes.items():
            before = changed.read_text() if changed.exists() else ""
            if changed == helper:
                print(f"Would add {helper} ({len(data)} bytes); native + validated fused runtime")
            else:
                print("".join(difflib.unified_diff(before.splitlines(True), data.decode().splitlines(True),
                                                  fromfile=str(changed), tofile=str(changed) + " (hybrid)")), end="")
        _assert_protected(protected)
        print("CHECK ONLY; all five existing compatibility files unchanged.")
        return
    if not changes:
        print("Already installed/restored; all five existing compatibility files unchanged.")
        return
    if not args.restore and not backup.exists():
        shutil.copy2(path, backup)
    previous = {p: p.read_bytes() if p.exists() else None for p in changes}
    try:
        for changed, data in changes.items():
            if data is None:
                changed.unlink()
            else:
                _atomic_write(changed, data)
        _assert_protected(protected)
    except BaseException:
        for changed, data in previous.items():
            if data is None:
                changed.unlink(missing_ok=True)
            else:
                _atomic_write(changed, data)
        raise
    print("Restored exact pre-hybrid KDA; original backups retained." if args.restore else "Installed hybrid KDA; original reference/API/compiler patches retained.")
    print("Verified unchanged: kimi, select, fsdp, stage, schedules.")
    if not args.restore:
        print("Add configure(config) to the existing NPU config; restart workers. Use --self-test and --benchmark on A5.")


def _runtime(directory):
    path = Path(directory) / "kda_npu_hybrid.py"
    path.write_text(RUNTIME_SOURCE)
    spec = importlib.util.spec_from_file_location("a5_kda_hybrid_validation_runtime", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def probe(module):
    import torch
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    print("torch:", torch.__version__)
    for name in ("torch-npu", "triton-ascend", "flash-linear-attention-npu-a5", "flash-linear-attention-npu"):
        try:
            print(name + ":", metadata.version(name))
        except metadata.PackageNotFoundError:
            print(name + ": NOT INSTALLED")
    try:
        module.fused_api()
    except Exception as exc:
        print("Fused import/ABI probe: unavailable:", type(exc).__name__, str(exc).splitlines()[0])
        print("Native PyTorch chunk backend is available; kernel/gradient tests still required.")
    else:
        print("Fused import/ABI probe: available. This does not execute or validate a kernel.")
    print("Fused validation file:", module.validation_path())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"a5_kda_hybrid_patch v{VERSION}")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("check", "apply", "restore", "probe", "self-test", "self-test-conv", "benchmark"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--backend", choices=("native", "fused", "reference", "auto"), default="native")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--tokens", default="128,512,2048")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--diagnose-device-conv", action="store_true",
                        help="In convolution tests, also diagnose device conv1d against CPU FP64; no precision flags are changed")
    args = parser.parse_args()
    if args.diagnose_device_conv and not (args.self_test or args.self_test_conv):
        parser.error("--diagnose-device-conv requires --self-test or --self-test-conv")
    if args.heads < 1 or args.dim < 1 or args.iterations < 1:
        raise ValueError("heads, dim and iterations must be positive")
    print(f"a5_kda_hybrid_patch v{VERSION}", flush=True)
    if args.probe or args.self_test or args.self_test_conv or args.benchmark:
        if args.device.startswith("npu") or args.probe:
            try:
                import torch_npu  # noqa: F401
            except ImportError:
                if not args.probe:
                    raise
        with tempfile.TemporaryDirectory(prefix="a5_kda_hybrid_validation_") as directory:
            module = _runtime(directory)
            if args.probe:
                probe(module)
                return
            namespace = {}
            exec(compile(VALIDATION_SOURCE, "a5_kda_validation_support", "exec"), namespace)
            if args.self_test_conv:
                namespace["run_short_conv_tests"](module, device_name=args.device,
                                                  diagnose_device_conv=args.diagnose_device_conv)
            elif args.self_test:
                namespace["run_tests"](module, device_name=args.device, backend=args.backend, heads=args.heads, dim=args.dim,
                                       diagnose_device_conv=args.diagnose_device_conv)
            else:
                tokens = [int(t) for t in args.tokens.split(",")]
                if any(t < 1 for t in tokens):
                    raise ValueError("Benchmark token capacities must be positive")
                namespace["benchmark"](module, device_name=args.device, backend=args.backend, tokens=tokens,
                                       heads=args.heads, dim=args.dim, iterations=args.iterations)
        return
    install(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, metadata.PackageNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
