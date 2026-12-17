"""Fine-tune the dequantized Focus plans on one or more GPUs using DDP."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import default_collate

from benchmark_candidates import ASSETS
from .data import Mixtures
from .model import Focus


class Extractor(nn.Module):
    def __init__(self, model, tail):
        super().__init__()
        self.net = model
        self.tail = tail

    def forward(self, x, e, voice):
        bank = self.net.sample(e, grad_tail=self.tail)
        # Keep the whole waveform inside the autograd graph, including the final OLA.
        return self.net.extract(x, voice, bank)


def objective(y, target, warmup):
    y, t = y[:, warmup*256:], target[:, warmup*256:]
    energy = t.square().mean(-1)
    active = energy > 1e-8
    eps = 1e-8
    relative_l1 = (y-t).abs().mean(-1) / (energy + eps).sqrt()
    window = torch.hann_window(512, device=y.device)
    spectrum = lambda z: torch.stft(z, 512, 128, window=window, center=False,
                                   return_complex=True).abs()
    yp, tp = spectrum(y), spectrum(t)
    spectral = (yp-tp).abs().mean((1, 2)) / (tp.mean((1, 2)) + eps)
    return torch.where(active, relative_l1 + .5*spectral, 10*y.square().mean(-1)).mean()


def batch(data, step, size, seed, rank, world, device):
    # Deterministic global sample order across continuation from a checkpoint.
    rows = []
    for j in range(size):
        i = step*size*world + rank*size + j
        epoch, offset = divmod(i, len(data))
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed+epoch))
        rows.append(data[int(order[offset]), seed+i])
    return [v.to(device) for v in default_collate(rows)]


def main(a):
    rank, world = (int(os.getenv(k, v)) for k, v in (("RANK", 0), ("WORLD_SIZE", 1)))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    if world > 1:
        if a.backend == "nccl":
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
    train = Mixtures(a.train, a.hops, a.absent)
    valid = Mixtures(a.valid, a.hops)
    ids = lambda d: {r[k] for r in d.rows for k in ("speaker", "other")}
    if ids(train) & ids(valid):
        raise ValueError("Speaker overlap across splits")
    net = Focus(a.model).to(device)
    model = Extractor(net, a.grad_tail)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0., foreach=True)
    start = 0
    config = dict(seed=a.seed, hops=a.hops, warmup=a.warmup, batch=a.batch,
                  grad_tail=a.grad_tail, world_size=world, absent=a.absent, lr=a.lr,
                  backend=a.backend)
    if a.resume:
        saved = torch.load(a.resume, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume with matching options")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["step"]
    if start >= a.steps:
        raise ValueError("--steps is the total desired number of optimizer steps")
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[device.index],
                                       find_unused_parameters=a.grad_tail == 0)
    a.out.mkdir(exist_ok=True, parents=True)
    log = a.out / "metrics.jsonl"

    def mean_value(s):
        s = s.detach().clone()
        if world > 1:
            dist.all_reduce(s)
        return float(s / world)

    def record(**row):
        if rank == 0:
            print(json.dumps(row), flush=True)
            with log.open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)

    @torch.no_grad()
    def validate(step):
        model.eval()
        losses = []
        for j in range(a.valid_batches):
            x, t, e, v = batch(valid, j, a.batch, a.seed+100000, rank, world, device)
            losses.append(objective(model(x, e, v), t, a.warmup))
        record(step=step, val_loss=mean_value(torch.stack(losses).mean()))
        model.train()

    record(config=config, start=start, gpu=torch.cuda.get_device_name(device))
    validate(start)
    for step in range(start, a.steps):
        before = time.monotonic()
        x, t, e, v = batch(train, step, a.batch, a.seed, rank, world, device)
        opt.zero_grad(set_to_none=True)
        loss = objective(model(x, e, v), t, a.warmup)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), a.clip, error_if_nonfinite=True)
        grad = {k: float(getattr(net, k).grad.norm()) if getattr(net, k).grad is not None else None
                for k in ("w602", "w434", "w586")}
        prev = net.w586.detach().clone()
        opt.step()
        diff = float((net.w586.detach()-prev).abs().max())
        # Report replica agreement on the updated parameter.
        deviation = 0.
        if world > 1:
            replica = net.w586.detach().clone()
            dist.broadcast(replica, src=0)
            gap = (replica-net.w586.detach()).abs().max()
            dist.all_reduce(gap, op=dist.ReduceOp.MAX)
            deviation = float(gap)
        record(step=step+1, loss=mean_value(loss), grad_norm=float(norm), grad_after_clip=grad,
               updated_max_abs=diff, replica_max_abs=deviation,
               grad_tensors=sum(p.grad is not None for p in net.parameters()),
               peak_mib=round(torch.cuda.max_memory_allocated(device)/2**20, 1),
               seconds=round(time.monotonic()-before, 3))
        if (step+1) % a.save_every == 0 or step+1 == a.steps:
            validate(step+1)
            if rank == 0:
                temp = a.out / "state.tmp"
                torch.save(dict(config=config, model=net.state_dict(), optimizer=opt.state_dict(),
                                step=step+1), temp)
                temp.replace(a.out / f"step_{step+1}.pt")
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ASSETS/"focus1.pt")
    p.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    p.add_argument("--train", type=Path, default=ASSETS/"focus_data/train.jsonl")
    p.add_argument("--valid", type=Path, default=ASSETS/"focus_data/valid.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--hops", type=int, default=32)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--valid-batches", type=int, default=1)
    p.add_argument("--grad-tail", type=int, default=8, help="Registration hops with gradients, 185 for all")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--clip", type=float, default=5.)
    p.add_argument("--absent", type=float, default=.2)
    a = p.parse_args()
    if (min(a.batch, a.steps, a.save_every, a.valid_batches) < 1 or a.warmup < 0 or
            a.hops-a.warmup < 2 or not 0 <= a.grad_tail <= 185 or not 0 <= a.absent <= 1):
        p.error("Invalid batch, steps, warmup, hops, grad-tail or absent fraction")
    main(a)
