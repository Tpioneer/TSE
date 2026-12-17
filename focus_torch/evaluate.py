"""Score a fine-tuning checkpoint on the original, excluded 1272/1462 fixture."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from benchmark_candidates import ASSETS, ROOT, level_db, read, sisdr
from .model import Focus
from .verify import embed, sdk


@torch.no_grad()
def evaluate(path, device):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = Focus(ASSETS / "focus1.pt")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    changed = [k for k, p in base.named_parameters() if not torch.equal(p, saved["model"][k])]
    base.load_state_dict(saved["model"])
    model = base.to(device).eval()
    x, e, t, d = [read(ROOT / f"examples/{k}.wav") for k in
                  ("mixture", "enroll", "target", "interferer")]
    v = torch.as_tensor(embed(sdk(), e).embedding, device=device, dtype=torch.float32)[None]
    bank = model.sample(torch.from_numpy(e)[None].to(device))
    signals = torch.from_numpy(np.stack([x, d, t])).to(device)
    y, absent, solo = model.extract(signals, v.expand(3, -1),
                                  {k: b.expand(3, *b.shape[1:]) for k, b in bank.items()}).cpu().numpy()
    result = dict(step=saved["step"], changed_parameters=len(changed), si_sdr_db=sisdr(y, t),
                  absent_db=level_db(absent, d), solo_db=level_db(solo, t))
    dest = ROOT / "results" / f"focus_finetune_{saved['step']}"
    sf.write(dest.with_suffix(".wav"), y, 16000, subtype="FLOAT")
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate(args.path, args.device)
