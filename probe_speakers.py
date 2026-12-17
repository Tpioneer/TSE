"""Small, deterministic quality check on other Mini LibriSpeech readers."""
import argparse
import io
import json
import tarfile
from pathlib import Path

from benchmark_candidates import ASSETS, ROOT, SR, factory, level_db, read, run, sisdr
import numpy as np

N = 51200  # 3.2 s, divisible by 128, 160 and 256


def readers():
    clips = {}
    with tarfile.open(ASSETS / "dev-clean-2.tar.gz") as archive:
        for item in archive:
            if not item.name.endswith(".flac"):
                continue
            who = Path(item.name).stem.split("-")[0]
            if who in ("1272", "1462"):
                continue
            audio = read(io.BytesIO(archive.extractfile(item).read()))
            if len(audio) >= N:
                clips.setdefault(who, {})[item.name] = audio[:5 * SR].copy()
    result = []
    for who in sorted(clips):
        files = clips[who]
        enroll = next(k for k in sorted(files) if len(files[k]) == 5 * SR)
        speech = next(k for k in sorted(files) if k != enroll)
        result.append((enroll, speech, files[enroll], files[speech][:N]))
    assert len(result) == 24
    return result


def build(name):
    if name == "bsrnn":
        import torch
        from benchmark import reference
        from tse_model import load_model
        torch.set_num_threads(4)
        model = load_model()

        @torch.inference_mode()
        def predict(x, enroll):
            return reference(model, torch.from_numpy(x), torch.from_numpy(enroll)).numpy()
    else:
        hop, start, _ = factory(name, False)

        def predict(x, enroll):
            return run(hop, start(enroll), x)[0]
    return predict


def evaluate(predict, a, b):
    enroll, speech, e, t = a
    t, other = t / np.linalg.norm(t), b[-1] / np.linalg.norm(b[-1])
    gain = 0.85 / np.max(np.abs(t + other))
    target, other = t * gain, other * gain
    x = target + other
    mix, solo, absent = [predict(audio, e) for audio in (x, target, other)]
    assert all(y.shape == x.shape and np.isfinite(y).all() for y in (mix, solo, absent))
    score = sisdr(mix, target) if np.ptp(mix) else None
    orig = sisdr(x, target)
    return dict(enroll=enroll, target=speech, interferer=b[1], input_db=orig,
                si_sdr_db=score, improvement_db=None if score is None else score - orig,
                solo_db=level_db(solo, target), absent_db=level_db(absent, other))


def summarize(rows):
    summary = {}
    for field in ("si_sdr_db", "improvement_db", "solo_db", "absent_db"):
        values = [r[field] for r in rows if r[field] is not None]
        summary[field] = dict(median=float(np.median(values)) if values else None,
                              muted=len(rows) - len(values))
        if field == "improvement_db":
            summary[field]["mean"] = float(np.mean(values)) if values else None
    summary["nonpositive_or_muted"] = sum((r["improvement_db"] or 0) <= 0 for r in rows)
    summary["absent_louder_than_minus_10"] = sum(
        r["absent_db"] is not None and r["absent_db"] > -10 for r in rows)
    summary["solo_below_minus_6"] = sum(
        r["solo_db"] is None or r["solo_db"] < -6 for r in rows)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bsrnn", action="store_true", help="Also run the official FP32 model")
    args = p.parse_args()
    pool = readers()
    report = dict(samples=N, sr=SR, sir_db=0)
    names = ["focus", "int8", "agent"] + (["bsrnn"] if args.bsrnn else [])
    for name in names:
        predict = build(name)
        rows = []
        for i in range(0, len(pool), 2):
            a, b = pool[i:i + 2]
            rows.extend([evaluate(predict, a, b), evaluate(predict, b, a)])
            print(name, len(rows), flush=True)
        summary = summarize(rows)
        print(name, summary, flush=True)
        report[name] = dict(summary=summary, trials=rows)
    (ROOT / "results/speaker_probe_20261212.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
