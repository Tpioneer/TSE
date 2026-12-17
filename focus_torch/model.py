"""Trainable Focus 1. Frozen Timbre enrollment is supplied as a 192-D tensor."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from .alk import DIGEST, read_focus
from .graph import Graph


def convert(path, dst):
    q = read_focus(path)
    weights = q.pop("weights")
    trainable = set()
    gru = {}
    for plan in q["plans"].values():
        for kind, a in plan["ops"]:
            if kind == "gru":
                for j, rows in zip(a[12:16], [a[5], a[11], 0, 0]):
                    gru[j] = rows
            elif kind in ("linear", "conv"):
                start = 7 if kind == "linear" else 24
                wid, bias, act, slope, scale, shift = a[start:start+6]
                trainable.update([wid, bias, scale, shift])
                if act == 5:
                    trainable.add(slope)
            elif kind == "norm":
                trainable.update(a[6:8])
    for idx, rows in gru.items():
        # ONNX uses z,r,n in columns. Torch expects r,z,n in rows.
        v = weights[idx]
        if rows:
            v = v.view(rows, -1).T
        z, r, n = v.chunk(3, dim=0)
        weights[idx] = torch.cat([r, z, n], dim=0).contiguous()
    q["trainable"] = sorted((trainable | gru.keys()) - {-1})
    q["state_dict"] = {f"w{i}": w for i, w in enumerate(weights)}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(q, dst)


def prepare_sample(e):
    """Select up to 3 s of active 20 ms frames and form the reflected boundary."""
    frames = e.double().unfold(-1, 320, 320)
    power = frames.square().mean(-1)
    out = []
    for chunks, p in zip(frames, power):
        speech = chunks[p > p.max() * 10**(-3.5)][:150].flatten()
        if speech.numel() < 16000:
            raise ValueError("split requires at least one second of active enrollment")
        wave = speech.repeat((47999 // speech.numel()) + 1)[:48000]
        wave = (wave * (0.05 / (speech.square().mean().sqrt()+1e-9))).float()
        out.append(F.pad(wave[None], (256, 256), mode="reflect")[0, :189*256])
    return torch.stack(out).reshape(len(out), 189, 256)


class Focus(nn.Module):
    def __init__(self, path):
        super().__init__()
        q = torch.load(path, weights_only=True, map_location="cpu")
        if q["sha256"] != DIGEST:
            raise ValueError("Wrong model revision")
        self.graphs = {k: Graph(p) for k, p in q["plans"].items()}
        self.names = list(q["state_dict"])
        for i, (name, value) in enumerate(q["state_dict"].items()):
            if i in q["trainable"]:
                self.register_parameter(name, nn.Parameter(value))
            else:
                self.register_buffer(name, value)

    def weights(self):
        return [getattr(self, name) for name in self.names]

    def sample(self, wave, *, grad_tail=None):
        x = prepare_sample(wave)
        g = self.graphs["sample"]
        state = F.pad(x[:, 0], (0, g.state_size-256))
        keys, values = [], []
        w = self.weights()
        enabled = torch.is_grad_enabled()
        for i in range(1, 186):
            with torch.set_grad_enabled(enabled and (grad_tail is None or i > 185-grad_tail)):
                result, state = g(w, state, audio=x[:, i])
            if (i-1) % 4 == 0:
                keys.append(result["key"])
                values.append(result["value"])
        # Last key is at frame 185. The final 3 unused updates cannot affect it.
        return dict(keys=torch.stack(keys, -1), values=torch.stack(values, -2).reshape(
            x.size(0), 47, 132, 16).transpose(1, 2).contiguous())

    def forward(self, frames, voice, bank=None, state=None):
        """[B,T,256] in, same shape out (one hop late), plus explicit recurrent state."""
        g = self.graphs["main" if bank is None else "split"]
        outkey = "audio_out" if bank is None else "user_out"
        w = self.weights()
        out = []
        for frame in frames.unbind(1):
            y, state = g(w, state, audio=frame, print=voice, **(bank or {}))
            out.append(y[outkey])
        return torch.stack(out, 1), state

    def extract(self, x, voice, bank=None, block=16):
        padded = F.pad(x, (0, -x.size(1) % 256 + 256)).reshape(x.size(0), -1, 256)
        pieces, state = [], None
        for frames in padded.split(block, 1):
            y, state = self(frames, voice, bank, state)
            pieces.append(y)
        return torch.cat(pieces, 1).flatten(1)[:, 256:256+x.size(1)]
