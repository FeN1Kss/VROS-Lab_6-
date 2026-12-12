import json
import os

import torch
import torch.distributed as dist
from torch import nn

import common as cm
from bench import sync_manual


def main():
    cm.setup_threads()
    rank, world = cm.env_rank_world()
    dist.init_process_group(backend="gloo")
    train = cm.load_split(cm.DATA, "train", n=cm.N_TRAIN)
    model = cm.build_model()
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    init_state = {k: v.clone() for k, v in model.state_dict().items()}
    loss_fn = nn.CrossEntropyLoss()

    x_all, y_all = train.tensors[0][:cm.B], train.tensors[1][:cm.B]
    model.zero_grad()
    loss_fn(model(x_all), y_all).backward()
    g = [p.grad.clone() for p in model.parameters()]

    model.zero_grad()
    xr, yr = x_all[rank::world], y_all[rank::world]
    loss_fn(model(xr), yr).backward()
    sync_manual(model, world)
    gbar = [p.grad.clone() for p in model.parameters()]

    per_tensor = [float((a - b).abs().max() / a.abs().max()) for a, b in zip(g, gbar)]
    global_ratio = float(max((a - b).abs().max() for a, b in zip(g, gbar)) / max(a.abs().max() for a in g))

    model.load_state_dict(init_state)
    opt = torch.optim.SGD(model.parameters(), lr=cm.LR0, momentum=cm.MOMENTUM)
    batches = cm.endless_batches(train, cm.B // world, rank, world)
    for _ in range(50):
        x, y = next(batches)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        sync_manual(model, world)
        opt.step()

    total = torch.zeros(1, dtype=torch.float64)
    for p in model.parameters():
        total += p.detach().double().sum()
    gathered = [torch.zeros(1, dtype=torch.float64) for _ in range(world)]
    dist.all_gather(gathered, total)
    sums = [float(t) for t in gathered]

    if rank == 0:
        result = {
            "world": world,
            "max_ratio_per_tensor": max(per_tensor),
            "ratio_per_tensor": per_tensor,
            "max_ratio_global": global_ratio,
            "weight_sums": sums,
            "weight_sum_diff": max(sums) - min(sums),
        }
        with open(os.path.join(cm.RESULTS, "equiv.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
