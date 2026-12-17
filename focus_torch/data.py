"""Make a small deterministic, speaker-disjoint smoke dataset from OpenSLR 31."""
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from benchmark_candidates import ASSETS, read
from .verify import embed, sdk


def prepare():
    root = ASSETS / "focus_data"
    root.mkdir(exist_ok=True)
    items = {}
    with tarfile.open(ASSETS / "dev-clean-2.tar.gz") as tar:
        for entry in tar:
            if not entry.name.endswith(".flac"):
                continue
            who = Path(entry.name).stem.split("-")[0]
            if who in ("1272", "1462"):
                continue
            x = read(io.BytesIO(tar.extractfile(entry).read()))
            if len(x) >= 51200:
                items.setdefault(who, {})[entry.name] = x[:80000]
    models = sdk()
    names = sorted(items)
    assert len(names) == 24
    files = {}
    for who in names:
        clips = items[who]
        a = next(k for k in sorted(clips) if len(clips[k]) == 80000)
        b = next(k for k in sorted(clips) if k != a)
        e, y = clips[a], clips[b][:51200]
        for suffix, arr in (("enroll", e), ("target", y)):
            sf.write(root / f"{who}_{suffix}.wav", arr, 16000, subtype="FLOAT")
        np.save(root / f"{who}.npy", embed(models, e).embedding)
        files[who] = dict(enroll=a, target=b)
    (root / "source.json").write_text(json.dumps(files, indent=2))
    for split, ids in (("train", names[:20]), ("valid", names[20:])):
        with (root / f"{split}.jsonl").open("w") as out:
            for a in ids:
                for b in ids:
                    if a == b:
                        continue
                    record = dict(speaker=a, other=b, target=f"{a}_target.wav",
                                  interferer=f"{b}_target.wav", enroll=f"{a}_enroll.wav",
                                  voice=f"{a}.npy")
                    print(json.dumps(record), file=out)
    print("20 train / 4 validation speakers; original regression pair excluded")


class Mixtures(Dataset):
    """Paths relative to JSONL. Target and enrollment must be separate utterances."""
    def __init__(self, path, hops, absent=0.0):
        self.root = path.parent
        self.rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        self.hops = hops
        self.absent = absent

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        idx, seed = index
        r = self.rows[idx]
        rng = np.random.default_rng(seed)
        n = self.hops * 256

        def crop(key):
            x = read(self.root / r[key])
            if len(x) < n:
                raise ValueError("Audio too short")
            i = rng.integers(len(x)-n+1)
            return x[i:i+n]

        if r["speaker"] == r["other"] or r["target"] == r["enroll"]:
            raise ValueError("Invalid speaker pairing")
        t, d = crop("target"), crop("interferer")
        t = t / max(np.linalg.norm(t), 1e-6)
        d = d / max(np.linalg.norm(d), 1e-6) * 10**(rng.uniform(-5, 5)/20)
        if rng.random() < self.absent:
            t = np.zeros_like(t)
        scale = .8 / max(np.max(np.abs(t+d)), 1e-6)
        e = read(self.root / r["enroll"])[:80000]
        if len(e) < 80000:
            e = np.pad(e, (0, 80000-len(e)))
        v = np.load(self.root / r["voice"], allow_pickle=False).reshape(192)
        return tuple(torch.as_tensor(x, dtype=torch.float32) for x in
                     ((t+d)*scale, t*scale, e, v))


if __name__ == "__main__":
    prepare()
