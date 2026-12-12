import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

import common as cm

WARMUP = 10
MEASURED = 50


def sync_manual(model, world):
    t0 = time.perf_counter()
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world
    return time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sync", choices=["none", "manual", "ddp", "ddp_nosync"], required=True)
    parser.add_argument("--b", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cm.setup_threads()
    rank, world = cm.env_rank_world()
    if args.sync != "none":
        dist.init_process_group(backend="gloo")
    train = cm.load_split(cm.DATA, "train", n=cm.N_TRAIN)
    model = cm.build_model()
    if args.sync == "manual":
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        net = model
    elif args.sync in ("ddp", "ddp_nosync"):
        net = DDP(model)
    else:
        net = model
    opt = torch.optim.SGD(net.parameters(), lr=cm.LR0, momentum=cm.MOMENTUM)
    loss_fn = nn.CrossEntropyLoss()
    batches = cm.endless_batches(train, args.b, rank, world)

    step_times = []
    sync_times = []
    for i in range(WARMUP + MEASURED):
        x, y = next(batches)
        t0 = time.perf_counter()
        opt.zero_grad()
        loss = loss_fn(net(x), y)
        if args.sync == "ddp_nosync":
            with net.no_sync():
                loss.backward()
        else:
            loss.backward()
        if args.sync == "manual":
            ts = sync_manual(net, world)
        opt.step()
        dt = time.perf_counter() - t0
        if i >= WARMUP:
            step_times.append(dt)
            if args.sync == "manual":
                sync_times.append(ts)

    if rank == 0:
        total = sum(step_times)
        result = {
            "sync": args.sync, "world": world, "b": args.b, "B": args.b * world,
            "t_step_ms": statistics.median(step_times) * 1000,
            "t_total_s": total,
            "X": MEASURED * args.b * world / total,
            "n_th": cm.N_TH,
        }
        if sync_times:
            result["t_sync_ms"] = statistics.median(sync_times) * 1000
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result))
    if args.sync != "none":
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
