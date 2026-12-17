"""Paired evaluation on the six unordered, speaker-disjoint validation mixtures."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_candidates import ASSETS, ROOT, level_db, read, sisdr
from .model import Focus


@torch.no_grad()
def measure(path, valid):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = [json.loads(s) for s in valid.read_text().splitlines()]
    root = valid.parent
    enroll, prints, target, distractor = [], [], [], []
    for r in rows:
        enroll.append(read(root/r["enroll"]))
        prints.append(np.load(root/r["voice"], allow_pickle=False))
        a, b = (read(root/r[k]).astype("f4") for k in ("target", "interferer"))
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        gain = 0.85 / np.abs(a+b).max()
        target.append(a * gain)
        distractor.append(b * gain)
    t, d = np.stack(target), np.stack(distractor)
    e, v, x = [torch.as_tensor(np.stack(z), device="cuda", dtype=torch.float32)
               for z in (enroll, prints, np.concatenate([t+d, d, t]))]
    n = len(rows)
    net = Focus(ASSETS / "focus1.pt").cuda().eval()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    report = dict(step=saved["step"], directions=n)
    for label in ("converted", "tuned"):
        if label == "tuned":
            net.load_state_dict(saved["model"])
        kv = net.sample(e)
        batch = {k: b.repeat(3, 1, 1) if b.ndim == 3 else b.repeat(3, 1, 1, 1)
                 for k, b in kv.items()}
        y, absent, solo = net.extract(x, v.reshape(n, 192).repeat(3, 1), batch).chunk(3, dim=0)
        scores = []
        for i, r in enumerate(rows):
            scores.append(dict(speaker=r["speaker"], other=r["other"],
                               si_sdri=sisdr(y[i].cpu().numpy(), t[i])-sisdr(t[i]+d[i], t[i]),
                               absent_db=level_db(absent[i].cpu().numpy(), d[i]),
                               solo_db=level_db(solo[i].cpu().numpy(), t[i])))
        report[label] = dict(mean_si_sdri=np.mean([s["si_sdri"] for s in scores]),
                             median_si_sdri=np.median([s["si_sdri"] for s in scores]),
                             leaks=sum(s["absent_db"] is not None and s["absent_db"] > -10 for s in scores),
                             trials=scores)
        print(label, report[label]["mean_si_sdri"], report[label]["median_si_sdri"],
              report[label]["leaks"], flush=True)
    dest = ROOT / "results" / f"focus_holdout_{saved['step']}.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--valid", type=Path, default=ASSETS/"focus_data/valid.jsonl")
    args = parser.parse_args()
    measure(args.checkpoint, args.valid)
