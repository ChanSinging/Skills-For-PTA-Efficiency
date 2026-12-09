#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate NCCL group semantics when PP P2P and an unrelated AllReduce are
mixed inside the same coalescing window.

Background
----------
NCCL group calls are thread-local and are *not* isolated per communicator:
every NCCL call issued by the same thread between ncclGroupStart() and
ncclGroupEnd() joins that thread's group, no matter which communicator or
device it targets.  There is no torch_npu TaskQueue-style per-device consumer
thread, so Start/End cannot accidentally end up on different threads.

This script checks both facts:

  p2p_only          group = PP ring send/recv only                 expect PASS
  ar_only           group = AllReduce only                          expect PASS
  mixed_consistent  group = PP ring + AllReduce, every rank
                    includes both in the same order, same
                    communicator                                     expect PASS
  cross_comm        same thread: PP group window opened on one
                    communicator, then an AllReduce issued on a
                    DIFFERENT communicator inside that window        expect PASS
                    (no hang: NCCL's group state is thread-local,
                    not per-communicator.  The script also reports
                    whether NCCL deferred the AllReduce until the
                    window closed or ran it early, e.g. when
                    NCCL_LAUNCH_ORDER_IMPLICIT=1)
  mixed_partial     only even ranks include the AllReduce           expect TIMEOUT
                    (the odd ranks never join the collective)
  cross_thread      thread A opens the PP group; thread B issues
                    an AllReduce on another communicator while A's
                    group is still open                             expect PASS
                    Passing proves NCCL group state is thread-local:
                    B's AllReduce is not captured by A's group.  If
                    it were process-global, B would block until A's
                    groupEnd, while A waits for B -> deadlock.

Usage
-----
  # one case (this process spawns world_size workers)
  python nccl_group_mixing_test.py --case mixed_consistent --world-size 2

  # all cases, each in an isolated subprocess with a timeout
  python nccl_group_mixing_test.py --all --world-size 2

Notes
-----
- Requires >= 2 GPUs and a working NCCL build.
- mixed_partial is supposed to hang; the parent kills it after --timeout.
- Run on an idle machine; unrelated NCCL jobs can interfere with timing.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

try:
    from torch.distributed.distributed_c10d import _coalescing_manager
except ImportError:  # pragma: no cover - only for very old torch versions
    _coalescing_manager = None

CASES = (
    "p2p_only",
    "ar_only",
    "mixed_consistent",
    "cross_comm",
    "mixed_partial",
    "cross_thread",
)

EXPECTED = {
    "p2p_only": "PASS",
    "ar_only": "PASS",
    "mixed_consistent": "PASS",
    "cross_comm": "PASS",
    "mixed_partial": "TIMEOUT",
    "cross_thread": "PASS",
}


# ---------------------------------------------------------------------------
# worker side
# ---------------------------------------------------------------------------

def _make_groups(world, case):
    """Create the communicator(s) used by a case.

    The mixed_* cases deliberately use ONE ProcessGroup / ONE NCCL
    communicator: that is the direct "PP P2P + AllReduce in the same group"
    test, and ProcessGroupNCCL supports mixing P2P and collective ops in one
    coalescing window as long as the communicator and device are the same.

    cross_comm and cross_thread use two different ProcessGroups (two NCCL
    communicators).  cross_comm keeps both on the calling thread and proves
    that NCCL's group window is not isolated per communicator.  cross_thread
    moves the AllReduce to another thread and proves that the window is
    thread-local.
    """
    group = dist.new_group(ranks=list(range(world)))
    if case in ("cross_comm", "cross_thread"):
        ar_group = dist.new_group(ranks=list(range(world)))
    else:
        ar_group = group
    return group, ar_group


def _issue_p2p(rank, world, send, recv, p2p_group):
    dist.isend(send, dst=(rank + 1) % world, group=p2p_group)
    dist.irecv(recv, src=(rank - 1) % world, group=p2p_group)


def _check_p2p(rank, world, recv):
    expected = ((rank - 1) % world) + 1
    assert torch.all(recv == float(expected)), (
        f"rank {rank}: recv {recv[0].item()} != {expected}")


def _check_ar(rank, world, ar):
    expected = world * (world + 1) / 2.0
    assert torch.all(ar == expected), (
        f"rank {rank}: allreduce {ar[0].item()} != {expected}")


def _wait_cm(cm):
    works = getattr(cm, "works", None) or []
    for work in works:
        if work is not None:
            work.wait()


def _run_case(case, rank, world, device):
    group, ar_group = _make_groups(world, case)
    peer_send = torch.full((1024,), float(rank + 1), device=device)
    recv = torch.full((1024,), -1.0, device=device)
    ar = torch.full((1024,), float(rank + 1), device=device)

    if case == "p2p_only":
        with _coalescing_manager(group=group, device=device,
                                 async_ops=True) as cm:
            _issue_p2p(rank, world, peer_send, recv, group)
        _wait_cm(cm)
        dist.barrier()
        torch.cuda.synchronize()
        _check_p2p(rank, world, recv)
        return

    if case == "ar_only":
        with _coalescing_manager(group=group, device=device,
                                 async_ops=True) as cm:
            dist.all_reduce(ar, group=ar_group)
        _wait_cm(cm)
        dist.barrier()
        torch.cuda.synchronize()
        _check_ar(rank, world, ar)
        return

    if case == "mixed_consistent":
        # Every rank puts the same P2P + AllReduce sequence into one group.
        # Both operations use the same communicator, which is exactly the
        # "PP and AllReduce mixed in one NCCL group" scenario.
        with _coalescing_manager(group=group, device=device,
                                 async_ops=True) as cm:
            _issue_p2p(rank, world, peer_send, recv, group)
            dist.all_reduce(ar, group=ar_group)
        _wait_cm(cm)
        dist.barrier()
        torch.cuda.synchronize()
        _check_p2p(rank, world, recv)
        _check_ar(rank, world, ar)
        return

    if case == "cross_comm":
        # Same thread: open the group on one communicator, then issue the
        # AllReduce on another communicator inside the window.  NCCL's group
        # state is thread-local, not communicator-local, so the AllReduce
        # joins the same group.  All ranks issue the same operations, so this
        # must complete; we also report whether NCCL deferred the AllReduce
        # until groupEnd (the usual behavior) or ran it early (possible when
        # NCCL_LAUNCH_ORDER_IMPLICIT=1 on NCCL >= 2.26).
        expected_ar = world * (world + 1) / 2.0
        with _coalescing_manager(group=group, device=device,
                                 async_ops=True) as cm:
            _issue_p2p(rank, world, peer_send, recv, group)
            dist.all_reduce(ar, group=ar_group)
            torch.cuda.synchronize(device)
            ran_inside = bool(torch.all(ar == expected_ar).item())
        _wait_cm(cm)
        dist.barrier()
        torch.cuda.synchronize(device)
        _check_p2p(rank, world, recv)
        _check_ar(rank, world, ar)
        if ran_inside:
            print(f"[rank {rank}] note: AllReduce on the other communicator "
                  f"ran before groupEnd (implicit launch ordering?)",
                  flush=True)
        else:
            print(f"[rank {rank}] note: AllReduce on the other communicator "
                  f"was deferred until groupEnd (captured by the "
                  f"thread-level NCCL group)", flush=True)
        return

    if case == "mixed_partial":
        # Only even ranks put the AllReduce into the group.  The collective
        # needs every member of the communicator, so it must hang (parent
        # timeout).  The P2P ring still involves every rank.
        with _coalescing_manager(group=group, device=device,
                                 async_ops=True) as cm:
            _issue_p2p(rank, world, peer_send, recv, group)
            if rank % 2 == 0:
                dist.all_reduce(ar, group=ar_group)
        _wait_cm(cm)
        dist.barrier()  # odd ranks block here; even ranks block in allreduce
        torch.cuda.synchronize()
        return

    if case == "cross_thread":
        import threading

        group_open = threading.Event()
        ar_done = threading.Event()

        # Separate CUDA streams so the two host threads do not serialize on
        # the same user stream; the question is about NCCL group state, not
        # stream ordering.
        stream_p2p = torch.cuda.Stream(device=device)
        stream_ar = torch.cuda.Stream(device=device)
        torch.cuda.synchronize(device)
        thread_errors = []

        def _capture(fn):
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001 - relay to main thread
                thread_errors.append(exc)
                raise

        def thread_p2p():
            torch.cuda.set_device(rank)
            with torch.cuda.stream(stream_p2p):
                with _coalescing_manager(group=group, device=device,
                                         async_ops=True) as cm:
                    _issue_p2p(rank, world, peer_send, recv, group)
                    # A's NCCL group is open at this point.
                    group_open.set()
                    # If B's allreduce were captured by A's group, it would
                    # not be launched until this context exits; A would wait
                    # here forever.
                    if not ar_done.wait(timeout=20):
                        raise TimeoutError(
                            "AllReduce was captured by thread A's group")
                _wait_cm(cm)

        def thread_ar():
            torch.cuda.set_device(rank)
            with torch.cuda.stream(stream_ar):
                if not group_open.wait(timeout=20):
                    raise TimeoutError("P2P group never opened")
                # Different communicator (ar_group).  NCCL group state is
                # thread-local, so this must not be captured by A's group.
                work = dist.all_reduce(ar, group=ar_group, async_op=True)
                work.wait()
                # A premature work event (which can happen if the collective
                # was deferred by a group) must not be mistaken for success:
                # verify the value before telling thread A to close its group.
                torch.cuda.synchronize(device)
                _check_ar(rank, world, ar)
                ar_done.set()

        t_p2p = threading.Thread(target=_capture, args=(thread_p2p,),
                                 daemon=True)
        t_ar = threading.Thread(target=_capture, args=(thread_ar,),
                                daemon=True)
        t_p2p.start()
        t_ar.start()
        t_p2p.join(timeout=30)
        t_ar.join(timeout=30)
        if t_p2p.is_alive() or t_ar.is_alive():
            raise TimeoutError("cross_thread case hung")
        if thread_errors:
            # Never let a thread-side timeout be masked by the other thread
            # completing after this thread left the group.
            raise thread_errors[0]
        dist.barrier()
        torch.cuda.synchronize()
        _check_p2p(rank, world, recv)
        _check_ar(rank, world, ar)
        return

    raise ValueError(f"unknown case: {case}")


def _worker(rank, world, case, pg_timeout):
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=world,
            timeout=timedelta(seconds=pg_timeout),
        )
        device = torch.device("cuda", rank)
        _run_case(case, rank, world, device)
        print(f"[rank {rank}] {case}: PASS", flush=True)
    except Exception as exc:  # noqa: BLE001 - report and re-raise
        print(f"[rank {rank}] {case}: FAIL: {type(exc).__name__}: {exc}",
              flush=True)
        traceback.print_exc()
        raise
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# parent side
# ---------------------------------------------------------------------------

def _run_one_subprocess(case, world, timeout, pg_timeout):
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--case", case,
        "--world-size", str(world),
        "--child",
        "--pg-timeout", str(pg_timeout),
    ]
    kwargs = {}
    if os.name == "posix":
        kwargs["start_new_session"] = True

    started = time.time()
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        rc = proc.wait(timeout=timeout)
        result = "PASS" if rc == 0 else f"FAIL(rc={rc})"
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        proc.wait()
        result = "TIMEOUT"
    return result, time.time() - started


def _parent_all(world, timeout, pg_timeout):
    print(f"world_size={world}  timeout={timeout}s  pg_timeout={pg_timeout}s")
    try:
        print("NCCL version: "
              + ".".join(str(part) for part in torch.cuda.nccl.version()))
    except Exception:
        pass
    print("NCCL_LAUNCH_ORDER_IMPLICIT="
          + os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT", "<unset>"))
    print(f"{'case':20s} {'expected':10s} {'result':14s} {'time':>8s}  note")
    print("-" * 78)
    failed = 0
    for case in CASES:
        result, elapsed = _run_one_subprocess(case, world, timeout, pg_timeout)
        expected = EXPECTED[case]
        if expected == "TIMEOUT":
            ok = result == "TIMEOUT"
            note = "hang as expected" if ok else "UNEXPECTED: did not hang"
        else:
            ok = result == "PASS"
            note = "" if ok else "UNEXPECTED"
        if not ok:
            failed += 1
        print(f"{case:20s} {expected:10s} {result:14s} {elapsed:7.1f}s  {note}")
    print("-" * 78)
    print("ALL EXPECTATIONS MATCHED" if failed == 0
          else f"{failed} case(s) did not behave as expected")
    return 0 if failed == 0 else 1


def _child_main(args):
    if _coalescing_manager is None:
        raise SystemExit(
            "torch.distributed.distributed_c10d._coalescing_manager is not "
            "available in this torch build")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if not dist.is_nccl_available():
        raise SystemExit("NCCL backend is not available")
    if args.world_size < 2 or args.world_size % 2 != 0:
        raise SystemExit("--world-size must be an even number >= 2")
    if args.world_size > torch.cuda.device_count():
        raise SystemExit(
            f"--world-size {args.world_size} exceeds visible GPU count "
            f"{torch.cuda.device_count()}")
    mp.spawn(
        _worker,
        args=(args.world_size, args.case, args.pg_timeout),
        nprocs=args.world_size,
        join=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="NCCL group mixing validation (PP P2P + AllReduce)")
    parser.add_argument("--case", choices=CASES,
                        help="run one case in this process")
    parser.add_argument("--all", action="store_true",
                        help="run every case in its own subprocess")
    parser.add_argument("--world-size", type=int, default=2,
                        help="number of GPU processes (even, >= 2)")
    parser.add_argument("--timeout", type=int, default=60,
                        help="per-case subprocess timeout for --all")
    parser.add_argument("--pg-timeout", type=int, default=300,
                        help="torch.distributed process-group timeout; kept "
                             "large so the parent timeout sees a real hang")
    parser.add_argument("--child", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    os.environ.setdefault("NCCL_DEBUG", "WARN")

    if args.all:
        return _parent_all(args.world_size, args.timeout, args.pg_timeout)
    if args.case:
        _child_main(args)
        return 0
    parser.error("use --case <name> or --all")


if __name__ == "__main__":
    sys.exit(main())
