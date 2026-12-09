#!/usr/bin/env python3
"""
GPU / NCCL 复现脚本：验证“单线程 Group 混入 AllReduce 会死锁” vs “多线程隔离在 GPU 上不死锁”

支持 2 卡或 4 卡 GPU（自动适配拓扑）：
  - 2 卡模式：TP=[0,1], PP=[0,1]（两个独立 NCCL 通信域）
  - 4 卡模式：TP=[0,1],[2,3], PP=[0,2],[1,3]（完整复刻 PP+TP 拓扑）

用法示例：
  # 1) 单线程重排死锁（预期：GPU/NCCL 必现卡死，约 20s 超时退出）
  torchrun --nproc_per_node=2 repro_gpu_nccl_group_mix.py --mode single_reorder

  # 2) 单线程延迟提交 + 同步等待死锁（预期：GPU/NCCL 必现卡死）
  torchrun --nproc_per_node=2 repro_gpu_nccl_group_mix.py --mode single_sync

  # 3) 多线程对照组（预期：GPU/NCCL 100% 通过！证明 GPU 靠 OS thread_local 天然隔离；
  #    同理在 PTA NPU TQ=1 下因单卡唯一 acl_thread 会聚成单线程，该模式才会死锁）
  torchrun --nproc_per_node=2 repro_gpu_nccl_group_mix.py --mode multi_thread

  # 4 卡完整 PP+TP 拓扑：
  torchrun --nproc_per_node=4 repro_gpu_nccl_group_mix.py --mode single_reorder
  torchrun --nproc_per_node=4 repro_gpu_nccl_group_mix.py --mode multi_thread
"""

import argparse
import datetime
import os
import threading
import time
import torch
import torch.distributed as dist


def setup_groups(rank: int, world_size: int):
    if world_size == 2:
        tp_group = dist.new_group(ranks=[0, 1])
        pp_group = dist.new_group(ranks=[0, 1])
        pp_peer = 1 if rank == 0 else 0
        tp_ranks = [0, 1]
    elif world_size >= 4:
        # TP: [0,1], [2,3];  PP: [0,2], [1,3]
        tp01 = dist.new_group(ranks=[0, 1])
        tp23 = dist.new_group(ranks=[2, 3])
        pp02 = dist.new_group(ranks=[0, 2])
        pp13 = dist.new_group(ranks=[1, 3])
        tp_group = tp01 if rank in (0, 1) else tp23
        pp_group = pp02 if rank in (0, 2) else pp13
        pp_peer = {0: 2, 2: 0, 1: 3, 3: 1}[rank]
        tp_ranks = [0, 1] if rank in (0, 1) else [2, 3]
    else:
        raise RuntimeError(f"Need at least 2 GPUs, got world_size={world_size}")
    return tp_group, pp_group, pp_peer, tp_ranks


def warmup_comms(rank: int, device: torch.device, tp_group, pp_group):
    """提前建好 TP 和 PP 两个 NCCL 通信域，排除冷建域干扰。"""
    t = torch.ones(16, device=device)
    dist.all_reduce(t, group=tp_group)
    dist.all_reduce(t, group=pp_group)
    torch.cuda.synchronize(device)
    dist.barrier()
    if rank == 0:
        print("[Warmup] TP & PP NCCL communicators initialized.", flush=True)


def run_single_thread_reorder(rank: int, world_size: int, device: torch.device, tp_group, pp_group, pp_peer: int):
    """
    场景 1：单线程下，rank 0 打开 pp_group 的 _coalescing_manager (ncclGroupStart)，
    在同一个 OS 线程里混入 tp_group 的 AllReduce(小包 4KB) + AllReduce(大包 64MB)。

    机理：
      - rank 0：ncclGroupDepth==1，S(4KB) 和 L(64MB) 被缓存进 tp_comm 的 group 任务队列；
                退出时 ncclGroupEnd() 内部 ncclTaskCollSorter 按消息大小降序出队（L -> S）！
      - rank 1：未开 Group，按程序顺序独立提交 S(4KB) -> L(64MB)！
      - 结果：rank 0 发 L->S，rank 1 发 S->L，同 TP 域序列失配 -> GPU/NCCL 死锁！
    """
    small_t = torch.ones(1024, dtype=torch.float32, device=device)               # 4 KB
    large_t = torch.ones(16 * 1024 * 1024, dtype=torch.float32, device=device)   # 64 MB
    pp_buf = torch.ones(1024, dtype=torch.float32, device=device)

    dist.barrier()
    if rank == 0:
        print("\n=== [Mode: single_reorder] 单线程 Group 混入小包+大包 AllReduce（预期：卡死） ===", flush=True)

    if rank == 0:
        print("[rank 0] Enter _coalescing_manager(pp_group) -> ncclGroupStart()", flush=True)
        with dist._coalescing_manager(group=pp_group, device=device, async_ops=True) as cm:
            # 4 卡模式下在 PP 域放真实 P2P；2 卡模式下即使只开空 Group 也会触发 ncclGroupStart/End
            if world_size >= 4:
                dist.isend(pp_buf, dst=pp_peer, group=pp_group)
            # 同一 OS 线程内混入 TP 域的小包 + 大包 AllReduce（会被吞进当前线程的 NCCL Group！）
            print("[rank 0] Inside Group: enqueue TP all_reduce(S=4KB) then TP all_reduce(L=64MB)", flush=True)
            w_s = dist.all_reduce(small_t, group=tp_group, async_op=True)
            w_l = dist.all_reduce(large_t, group=tp_group, async_op=True)
        print("[rank 0] Exited _coalescing_manager -> ncclGroupEnd() submitted (reordered L -> S)", flush=True)
        cm.wait()
        w_s.wait()
        w_l.wait()
    elif rank == 1:
        # 对端 rank 1 不开 Group，按正常程序序先发小包 S，再发大包 L
        print("[rank 1] Outside Group: launch TP all_reduce(S=4KB) then TP all_reduce(L=64MB)", flush=True)
        w_s = dist.all_reduce(small_t, group=tp_group, async_op=True)
        w_l = dist.all_reduce(large_t, group=tp_group, async_op=True)
        w_s.wait()
        w_l.wait()
    elif world_size >= 4 and rank == 2:
        # 4 卡模式下配对 rank 0 的 PP isend，以及 rank 3 的 TP all_reduce
        with dist._coalescing_manager(group=pp_group, device=device, async_ops=True) as cm:
            dist.irecv(pp_buf, src=pp_peer, group=pp_group)
        cm.wait()
        dist.all_reduce(small_t, group=tp_group)
        dist.all_reduce(large_t, group=tp_group)
    elif world_size >= 4 and rank == 3:
        dist.all_reduce(small_t, group=tp_group)
        dist.all_reduce(large_t, group=tp_group)

    torch.cuda.synchronize(device)
    print(f"[rank {rank}] single_reorder finished (if no deadlock, check NCCL version/size).", flush=True)


def run_single_thread_sync_wait(rank: int, device: torch.device, tp_group, pp_group):
    """
    场景 2：单线程下，rank 0 打开 Group 后，在退出 ncclGroupEnd() 之前以为 TP AllReduce 已完成。
    机理：
      - rank 0 在 ncclGroupDepth==1 下调 dist.all_reduce(t, group=tp_group, async_op=False)：
        1) ncclAllReduce 只挂进本线程 TLS 队列，根本未发射到 GPU Stream；
        2) ProcessGroupNCCL 在空流上 record 的 EndEvent 立刻“假完成”，t[0].item() 读出旧值 1.0！
        3) 随后 rank 0 依赖对端 rank 1 完成该 all_reduce（用 gloo barrier 模拟宿主依赖），
           而 rank 1 正卡在 GPU 上等 rank 0 发射 all_reduce -> 100% 死锁！
    """
    gloo_tp = dist.new_group(ranks=[0, 1], backend="gloo")
    t = torch.ones(1024, dtype=torch.float32, device=device)
    dist.barrier()
    if rank == 0:
        print("\n=== [Mode: single_sync] 单线程 Group 内延迟提交 + 假完成死锁（预期：100% 卡死） ===", flush=True)
        with dist._coalescing_manager(group=pp_group, device=device, async_ops=True):
            print("[rank 0] Inside Group: calling sync TP all_reduce()...", flush=True)
            dist.all_reduce(t, group=tp_group, async_op=False)
            val = t[0].item()
            print(
                f"[rank 0] Inside Group after sync all_reduce(): t[0]={val} "
                f"(expected 2.0; 1.0 proves kernel was NOT launched yet!)",
                flush=True,
            )
            print("[rank 0] Waiting for rank 1 on gloo barrier before ncclGroupEnd() -> DEADLOCK!", flush=True)
            dist.barrier(group=gloo_tp)
    elif rank == 1:
        print("[rank 1] Outside Group: calling sync TP all_reduce() + cuda.synchronize()...", flush=True)
        dist.all_reduce(t, group=tp_group, async_op=False)
        torch.cuda.synchronize(device)  # 卡在这里，永远等不到 rank 0 发射 all_reduce
        dist.barrier(group=gloo_tp)

    torch.cuda.synchronize(device)
    print(f"[rank {rank}] single_sync finished.", flush=True)


def run_multi_thread_control(rank: int, world_size: int, device: torch.device, tp_group, pp_group, pp_peer: int):
    """
    场景 3（对照组）：多线程并发（字节真实业务模式）！
      - 后台线程：打开 pp_group 的 _coalescing_manager (ncclGroupDepth=1)，并用 Event 故意保住窗口；
      - 主线程：在后台线程明确处于 ncclGroupStart~End 窗口内时，发 TP all_reduce(S=4KB) + all_reduce(L=64MB)。
    结果：
      - GPU / NCCL：主线程与后台线程分属两个 OS 线程，TLS ncclGroupDepth 物理隔离，100% 通过！
      - 对比 PTA NPU (TQ=1)：两个线程都被 TaskQueue 压进同一个 acl_thread(0)，退化成场景 1 而死锁！
    """
    small_t = torch.ones(1024, dtype=torch.float32, device=device)
    large_t = torch.ones(16 * 1024 * 1024, dtype=torch.float32, device=device)
    pp_buf = torch.ones(1024, dtype=torch.float32, device=device)

    dist.barrier()
    if rank == 0:
        print("\n=== [Mode: multi_thread] 多线程并发对照组（预期：GPU/NCCL 100% 通过） ===", flush=True)

    if rank == 0:
        in_group_evt = threading.Event()
        tp_done_evt = threading.Event()

        def bg_pp_worker():
            torch.cuda.set_device(device)
            with dist._coalescing_manager(group=pp_group, device=device, async_ops=True) as cm:
                if world_size >= 4:
                    dist.isend(pp_buf, dst=pp_peer, group=pp_group)
                print("[rank 0 bg-thread] Holding ncclGroupStart() open...", flush=True)
                in_group_evt.set()
                # 故意等主线程把 TP 的 S 和 L 都发完，确保 100% 重叠在 Group 窗口内！
                tp_done_evt.wait(timeout=15.0)
            cm.wait()
            print("[rank 0 bg-thread] Exited ncclGroupEnd() cleanly.", flush=True)

        th = threading.Thread(target=bg_pp_worker)
        th.start()
        in_group_evt.wait(timeout=10.0)

        print("[rank 0 main-thread] Launching TP all_reduce(S=4KB) & (L=64MB) while bg-thread holds Group!", flush=True)
        w_s = dist.all_reduce(small_t, group=tp_group, async_op=True)
        w_l = dist.all_reduce(large_t, group=tp_group, async_op=True)
        w_s.wait()
        w_l.wait()
        torch.cuda.synchronize(device)
        tp_done_evt.set()
        th.join()
        assert small_t[0].item() == 2.0 and large_t[0].item() == 2.0
    elif rank == 1:
        w_s = dist.all_reduce(small_t, group=tp_group, async_op=True)
        w_l = dist.all_reduce(large_t, group=tp_group, async_op=True)
        w_s.wait()
        w_l.wait()
        torch.cuda.synchronize(device)
        assert small_t[0].item() == 2.0 and large_t[0].item() == 2.0
    elif world_size >= 4 and rank == 2:
        with dist._coalescing_manager(group=pp_group, device=device, async_ops=True) as cm:
            dist.irecv(pp_buf, src=pp_peer, group=pp_group)
        cm.wait()
        dist.all_reduce(small_t, group=tp_group)
        dist.all_reduce(large_t, group=tp_group)
    elif world_size >= 4 and rank == 3:
        dist.all_reduce(small_t, group=tp_group)
        dist.all_reduce(large_t, group=tp_group)

    dist.barrier()
    if rank == 0:
        print("[PASS] multi_thread_control passed! GPU/NCCL OS-level TLS isolated main & bg threads.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["single_reorder", "single_sync", "multi_thread"],
        default="single_reorder",
    )
    parser.add_argument("--timeout", type=int, default=20, help="NCCL watchdog timeout in seconds")
    args = parser.parse_args()

    # 开启 NCCL watchdog 异步错误处理，死锁时按 --timeout 快速退出而不是无限挂住
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(seconds=args.timeout),
        device_id=device,
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    tp_group, pp_group, pp_peer, _ = setup_groups(rank, world_size)
    warmup_comms(rank, device, tp_group, pp_group)

    t0 = time.time()
    if args.mode == "single_reorder":
        run_single_thread_reorder(rank, world_size, device, tp_group, pp_group, pp_peer)
    elif args.mode == "single_sync":
        run_single_thread_sync_wait(rank, device, tp_group, pp_group)
    elif args.mode == "multi_thread":
        run_multi_thread_control(rank, world_size, device, tp_group, pp_group, pp_peer)

    if rank == 0:
        print(f"[Done] mode={args.mode} elapsed={time.time() - t0:.2f}s", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
