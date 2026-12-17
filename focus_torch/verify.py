"""Convert official Focus 1 and compare every native hop with Alkove 0.6.1."""
import argparse
import hashlib
import json
import time

import numpy as np
import torch

from benchmark_candidates import ASSETS, ROOT, delta, read, run, sisdr, suffix_probes
from .model import Focus, convert


def sdk(fetch=False):
    import alkove
    if alkove.__version__ != "0.6.1":
        raise ValueError("Use alkove==0.6.1")
    return alkove.Models.load(["focus"], cache=ASSETS / "alkove_sdk", download=fetch)


def embed(models, e):
    import alkove
    return alkove.Timbre(models).embed(e)


def compare(y, ref, target):
    diff = y.astype(float)-ref
    result = delta(y, ref)
    result.update(snr_db=float(20*np.log10(np.linalg.norm(ref)/max(np.linalg.norm(diff), 1e-20))),
                  si_sdr_db=sisdr(y, target), reference_db=sisdr(ref, target),
                  worst_index=int(np.argmax(abs(diff))))
    return result


@torch.no_grad()
def verify(args):
    import alkove
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = sdk(args.fetch)
    model_file = (ASSETS / "alkove_sdk" / alkove.MANIFEST["models"]["focus"]["sha256"]
                  / "alkove-focus-1.alk")
    checkpoint = ASSETS / "focus1.pt"
    convert(model_file, checkpoint)
    model = Focus(checkpoint).to(args.device).eval()
    x, e, target = [read(ROOT / f"examples/{k}.wav") for k in ("mixture", "enroll", "target")]
    voice = embed(models, e)
    digest = hashlib.sha256(x.tobytes()).hexdigest()
    assert digest == json.loads((ROOT / "results/candidates_20261212.json").read_text())["mixture_pcm_sha256"]
    report = dict(device=args.device, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
                  sha256=digest, samples=len(x), parameters=sum(p.numel() for p in model.parameters()))
    def tensor(a):
        return torch.as_tensor(a, device=args.device, dtype=torch.float32)[None]

    for mode in ["main", "split"]:
        is_main = mode == "main"
        c = alkove.Chain(models, voiceprint=voice if is_main else e, gate=False, cue=False,
                         low_power=is_main, normalize=False)
        ref = run(256, lambda hop: c.step(hop)[0], x)[0]
        before = time.monotonic()
        bank = None if is_main else model.sample(tensor(e))
        embedding = tensor(voice.embedding)
        y = model.extract(tensor(x), embedding, bank, block=252)[0].cpu().numpy()
        score = compare(y, ref, target)
        score["elapsed_seconds"] = time.monotonic()-before
        def new_stream(_):
            state = None

            def step(hop):
                nonlocal state
                out, state = model(tensor(hop)[:, None], embedding, bank, state)
                return out[0, 0].cpu().numpy()
            return step

        fifo = run(256, new_stream(e), x)[0]
        score["vs_8ms"] = delta(fifo, y)
        assert np.array_equal(fifo, y)
        if not is_main:
            score["suffix"] = suffix_probes(256, new_stream, x, e, fifo)
        assert score["max_abs"] < 1e-5 and score["rms"] < 1e-6, score
        if not is_main and (ROOT / "results/screen_focus.wav").exists():
            score["sdk_vs_archive"] = delta(ref, read(ROOT / "results/screen_focus.wav"))
        report[mode] = score
        print(mode, score, flush=True)
        if args.wav:
            import soundfile as sf
            sf.write(ROOT / f"results/torch_{mode}_{args.device}.wav", y, 16000, subtype="FLOAT")
    path = ROOT / f"results/focus_torch_{args.device}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--wav", action="store_true")
    parser.add_argument("--fetch", action="store_true", help="Allow missing official models to download")
    verify(parser.parse_args())
