import argparse
import datetime
import json
import os
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

import common as cm


GROUP_TIMEOUT_S = int(os.environ.get("GROUP_TIMEOUT_S", "30"))


def log_line(f, **kw):
    f.write(json.dumps(kw) + "\n")
    f.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=int, required=True)
    parser.add_argument("--lr", type=float, default=cm.LR0)
    parser.add_argument("--epochs", type=int, default=cm.N_EP)
    parser.add_argument("--ckpt-interval", type=int, default=0)
    parser.add_argument("--fail-step", type=int, default=0)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()

    cm.setup_threads()
    rank, world = cm.env_rank_world()
    distributed = "WORLD_SIZE" in os.environ
    if distributed:
        timeout = datetime.timedelta(seconds=GROUP_TIMEOUT_S)
        restart = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
        if restart:
            port = int(os.environ["MASTER_PORT"]) + restart
            dist.init_process_group(backend="gloo", init_method=f"tcp://{os.environ['MASTER_ADDR']}:{port}", rank=rank, world_size=world, timeout=timeout)
        else:
            dist.init_process_group(backend="gloo", timeout=timeout)

    train = cm.load_split(cm.DATA, "train", n=cm.N_TRAIN)
    test = cm.load_split(cm.DATA, "test")
    model = cm.build_model()

    ckpt_path = os.path.join(cm.CKPT_DIR, args.tag + ".pt")
    marker = os.path.join(cm.CKPT_DIR, args.tag + ".fail")
    start_epoch, skip, step = 0, 0, 0
    state = None
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model"])
        start_epoch, skip, step = state["epoch"], state["step_in_epoch"], state["step"]
    net = DDP(model) if distributed else model
    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=cm.MOMENTUM)
    if state is not None:
        opt.load_state_dict(state["opt"])
    loss_fn = nn.CrossEntropyLoss()
    sampler, loader = cm.make_loader(train, args.b, rank, world)

    log = open(os.path.join(cm.RESULTS, args.tag + "_log.jsonl"), "a", encoding="utf-8") if rank == 0 else None
    attempt = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
    if rank == 0:
        log_line(log, event="start", attempt=attempt, resumed_step=step, t=time.time())

    steps_per_epoch = len(loader)
    last_epoch_losses = []
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        for i, (x, y) in enumerate(loader):
            if epoch == start_epoch and i < skip:
                continue
            if args.fail_step and rank == world - 1 and step + 1 == args.fail_step and not os.path.exists(marker):
                with open(marker, "w") as f:
                    f.write(str(time.time()))
                os._exit(1)
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            step += 1
            gl = loss.detach().clone()
            if distributed:
                dist.all_reduce(gl)
                gl /= world
            if rank == 0:
                log_line(log, event="step", step=step, epoch=epoch, loss=float(gl), t=time.time(), attempt=attempt)
            if args.ckpt_interval and step % args.ckpt_interval == 0:
                if rank == 0:
                    snapshot = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "step_in_epoch": i + 1, "step": step}
                    torch.save(snapshot, ckpt_path + ".tmp")
                    os.replace(ckpt_path + ".tmp", ckpt_path)
                    log_line(log, event="ckpt", step=step, t=time.time(), attempt=attempt)
                dist.barrier()
        skip = 0

    if distributed:
        dist.barrier()
    if rank == 0:
        losses = [json.loads(l) for l in open(os.path.join(cm.RESULTS, args.tag + "_log.jsonl"), encoding="utf-8")]
        steps = {}
        for rec in losses:
            if rec["event"] == "step":
                steps[rec["step"]] = rec
        ordered = [steps[s] for s in sorted(steps)]
        last_epoch = args.epochs - 1
        last_losses = [r["loss"] for r in ordered if r["epoch"] == last_epoch]
        acc, auc = cm.evaluate(model, test)
        result = {
            "tag": args.tag, "world": world, "b": args.b, "B": args.b * world, "lr": args.lr, "epochs": args.epochs,
            "steps_per_epoch": steps_per_epoch, "total_steps": step, "acc": acc, "auc": auc,
            "max_loss_last_epoch": max(last_losses), "final_loss": ordered[-1]["loss"],
            "diverged": bool(any(r["loss"] != r["loss"] or r["loss"] > 1e3 for r in ordered)),
            "loss_by_step": {str(r["step"]): r["loss"] for r in ordered},
            "n_th": cm.N_TH,
        }
        with open(os.path.join(cm.RESULTS, args.tag + ".json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print(json.dumps({k: v for k, v in result.items() if k != "loss_by_step"}))
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
