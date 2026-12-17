"""Screen Scicom 10M and Alkove Focus 1 on the original 8 ms TSE fixture.

Run prepare_audio.py first. See research/增量调研_20261212.md for dependencies.
All model files are local after --fetch. No waveform leaves the machine.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import shutil
import tarfile
import time
import urllib.request

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SC = ASSETS / "scicom10m"
REVISION = "b5d2c532a322c4a3a851b9fbe1db4854cf201d3d"
URL = f"https://huggingface.co/Scicom-intl/voice-isolator-cpu/resolve/{REVISION}/"
FILES = {
    "onnx_stream.py": "7006fc06cf3a0a376d59fcfd2ab6ebba8aeae3539541982184c2f15896dce481",
    "config.json": "456f996c3a44ea46e23b1885384956022d4c12edf19a8b765eef18c5790dfa9b",
    "enroll.onnx": "7ef5dffece521ceae4a4f75576f4f59b67d66b271299565c0fceae63e61b960b",
    "step.onnx": "aec7ba434fde5d9e45dbab35c9d15c1f192030701880e2bbe7bca592b21aab86",
    "int8/config.json": "e07db8fee1d4f909d85fbe156db97f09b5e9b05b16246e6ff2e59906270a93d4",
    "int8/step.onnx": "125b1bab05eb0d19cf1e5b271c0fc6e13708e81693534778256266d2356c07dd",
    "agent-10m/int8/config.json": "0bfbd62ccc4f744d635db90ff0c48df9c25e86b988705678991274e15ced6a05",
    "agent-10m/int8/enroll.onnx": "9c7d8e5af26b16a129bf1165a235cb426308bf27dd3f93b600481ee43bb79b9f",
    "agent-10m/int8/step.onnx": "e7560952f72dc4582f584034c1fc9aba060a689217a3f7353dfe6179d6cddb10",
}
SR, BLOCK = 16000, 128
clock = time.perf_counter


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


def scicom(fetch):
    for name, digest in FILES.items():
        path = SC / name
        if fetch and not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            part = path.with_suffix(".part")
            prefix = "voice_isolator/" if name.endswith(".py") else "10m/"
            src = name if name.startswith("agent-10m/") else prefix + name
            with urllib.request.urlopen(URL + src, timeout=90) as resp, part.open("wb") as out:
                shutil.copyfileobj(resp, out)
            check(part, digest)
            part.replace(path)
        check(path, digest)
    # 10m and its INT8 variant use the same FP32 enrollment network.
    enc = SC / "int8/enroll.onnx"
    if fetch and not enc.is_file():
        shutil.copyfile(SC / "enroll.onnx", enc)
    check(enc, FILES["enroll.onnx"])
    spec = importlib.util.spec_from_file_location("onnx_stream", SC / "onnx_stream.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def factory(name, fetch):
    if name == "focus":
        import alkove
        if alkove.__version__ != "0.6.1":
            raise ValueError("Use alkove==0.6.1 for the pinned model releases")
        models = alkove.Models.load(["focus"], cache=ASSETS / "alkove_sdk", download=fetch)

        def start(clip):
            s = alkove.Chain(models, voiceprint=clip, gate=False, cue=False,
                             normalize=False, low_power=False)
            assert s.delay == s.HOP == 256
            return lambda hop: s.step(hop)[0]

        return 256, start, {k: alkove.MANIFEST["models"][k] for k in ("focus", "timbre")}

    import onnxruntime as ort
    mod = scicom(fetch)
    directory = {"fp32": SC, "int8": SC / "int8", "agent": SC / "agent-10m/int8"}[name]
    mod.load_model(str(directory), 1)

    def start(clip):
        s = mod.OnnxStream(directory, live_enroll=False, max_frames=1, gate="auto")
        assert s.delay == s.hop == 160
        s.set_enrollment(clip)
        return s.push

    cfg = json.loads((directory / "config.json").read_text())
    return 160, start, dict(revision=REVISION, ort=ort.__version__, threads=1,
                            params=cfg["params"], gate=cfg.get("serve", {}).get("gate"))


class Stream8:
    """Adapt a one-hop-late model to one 128-sample output per callback after warmup."""
    def __init__(self, hop, step):
        self.hop, self.step = hop, step
        self.inbuf = np.empty(0, np.float32)
        self.outbuf = np.empty(0, np.float32)
        self.frames = self.blocks = 0
        self.closed = False

    def _step(self, samples):
        y = self.step(samples)
        if y.shape != (self.hop,):
            raise ValueError("Unexpected output hop")
        if self.frames:  # trim exactly one leading native hop
            self.outbuf = np.concatenate((self.outbuf, y))
        self.frames += 1

    def push(self, x):
        if self.closed or x.shape != (BLOCK,):
            raise ValueError("Expected an open stream and 128 samples")
        self.blocks += 1
        self.inbuf = np.concatenate((self.inbuf, x))
        if len(self.inbuf) >= self.hop:
            self._step(self.inbuf[:self.hop])
            self.inbuf = self.inbuf[self.hop:]
        if self.blocks < 4:
            return np.empty(0, np.float32)
        if len(self.outbuf) < BLOCK:
            raise RuntimeError("Output underflow")
        y, self.outbuf = self.outbuf[:BLOCK], self.outbuf[BLOCK:]
        return y

    def flush(self, tail):
        if self.closed or not 0 <= len(tail) < BLOCK:
            raise ValueError("Only one flush, with a final partial block")
        self.closed = True
        pending = min(3, self.blocks) * BLOCK + len(tail)
        x = np.concatenate((self.inbuf, tail))
        x = np.pad(x, (0, (-len(x)) % self.hop + self.hop))
        for hop in x.reshape(-1, self.hop):
            self._step(hop)
        if len(self.outbuf) < pending:
            raise RuntimeError("Truncated tail")
        return self.outbuf[:pending]


def run(hop, step, x, paced=False):
    start = clock()
    s = Stream8(hop, step)
    end = len(x) // BLOCK * BLOCK
    parts, costs, late = [], [], []
    first = None
    for i in range(0, end, BLOCK):
        due = start + (i + BLOCK) / SR
        if paced and due > clock():
            time.sleep(max(0, due - clock()))
        before = clock()
        part = s.push(x[i:i + BLOCK])
        after = clock()
        if len(part):
            if first is None:
                assert i + BLOCK == 512
                first = (after - start) * 1000
            parts.append(part)
            costs.append(1000 * (after - before))
            late.append(1000 * (after - due))
    parts.append(s.flush(x[end:]))
    y = np.concatenate(parts)
    rtf = (clock() - start) * SR / len(x) if len(x) else None
    assert y.shape == x.shape and np.isfinite(y).all()
    return y, rtf, first, costs, late


def native(hop, step, x):
    # Independent reference schedule, no adapter FIFO, one real model step per native hop.
    padded = np.pad(x, (0, (-len(x)) % hop + hop))
    y = np.concatenate([step(h) for h in padded.reshape(-1, hop)])
    return y[hop:hop + len(x)]


def read(path):
    x, rate = sf.read(path, dtype="float32")
    assert rate == SR and x.ndim == 1
    return x


def sisdr(y, ref):
    y, ref = y.astype(np.float64), ref.astype(np.float64)
    y -= y.mean()
    ref -= ref.mean()
    proj = (ref @ y) / (ref @ ref) * ref
    return float(10 * np.log10((proj @ proj) / np.sum((proj - y) ** 2)))


def delta(y, ref):
    d = y.astype(np.float64) - ref
    return dict(max_abs=float(np.max(np.abs(d))), rms=float(np.sqrt(np.mean(d ** 2))))


def compare_precision(y, ref, change_db):
    p = ref.astype(np.float64)
    ratio = np.linalg.norm(p) / np.linalg.norm(y - p)
    return dict(**delta(y, ref), delta_si_sdr_db=change_db,
                snr_db=float(20 * np.log10(ratio)))


def stats(ms):
    return dict(n=len(ms), p50=float(np.percentile(ms, 50)), p95=float(np.percentile(ms, 95)),
                p99=float(np.percentile(ms, 99)), maximum=max(ms), over_8ms=sum(t > 8 for t in ms))


def suffix_probes(hop, open_stream, x, e, y):
    probes = []
    rng = np.random.default_rng(20261212)
    for cut in (5333, 8000, 10683, 12127, 17333, 19040):
        z = x[:16000 if cut < 16000 else 22400].copy()
        z[cut:] = rng.normal(0, .18, len(z) - cut)
        d = np.abs(run(hop, open_stream(e), z)[0] - y[:len(z)])
        protected = (cut // hop - 1) * hop
        changed = np.flatnonzero(d > 1e-7)
        assert len(changed) and np.max(d[:protected]) == 0
        probes.append(dict(cut=cut, protected=protected, max_abs=float(d[:protected].max()),
                           first_changed=int(changed[0])))
    return probes


def screen(name, x, e, target, other, e2, args):
    start = clock()
    hop, open_stream, info = factory(name, args.fetch)
    setup_ms = (clock() - start) * 1000
    run(hop, open_stream(e), x[:4096])
    rates, times, first, ready, service, late, misses = [], [], [], [], [], [], []
    for _ in range(args.trials):
        t0 = clock()
        step = open_stream(e)
        ready.append(1000 * (clock() - t0))
        y, rate, _, costs, _ = run(hop, step, x)
        rates.append(rate)
        times.extend(costs)
        paced, _, first_ms, paced_costs, end_lags = run(hop, open_stream(e), x, paced=True)
        assert np.array_equal(paced, y)
        first.append(first_ms)
        service.extend(paced_costs)
        late.extend(end_lags)
        misses.append(sum(cost > 8 for cost in paced_costs))
        print(name, "RTF", round(rate, 3), "first ms", round(first[-1], 2), flush=True)
    ref = native(hop, open_stream(e), x)
    assert np.array_equal(ref, y)
    probes = suffix_probes(hop, open_stream, x, e, y)
    switched = run(hop, open_stream(e2), x)[0]
    absent = run(hop, open_stream(e), other)[0]
    report = dict(model=info, native_hop=hop, future_bound_samples=2 * hop - 1,
                  load_ms=setup_ms, prepare_stream_including_enroll_ms=ready, rtf_trials=rates,
                  rtf_median=float(np.median(rates)), callback_ms=stats(times),
                  paced_first_ms=first, first_median_ms=float(np.median(first)),
                  paced_callback_ms=stats(service), paced_over_8ms_trials=misses,
                  paced_finish_after_arrival_ms=stats(late),
                  vs_native=delta(y, ref), target_si_sdr_db=sisdr(y, target),
                  common_64000_si_sdr_db=sisdr(y[:64000], target[:64000]),
                  target_si_sdri_db=sisdr(y, target) - sisdr(x, target),
                  other_si_sdr_db=sisdr(y, other), swap_target_si_sdr_db=sisdr(switched, other),
                  swap_nontarget_si_sdr_db=sisdr(switched, target),
                  absent_output_vs_input_db=level_db(absent, other),
                  suffix_probes=probes)
    print(name, "SI-SDR", report["target_si_sdr_db"], "swapped", report["swap_target_si_sdr_db"],
          "absence dB", report["absent_output_vs_input_db"], flush=True)
    if args.wav:
        sf.write(ROOT / f"results/screen_{name}.wav", y, SR, subtype="FLOAT")
    return report, y


def level_db(output, source):
    # Keep complete muting distinct from a finite measured attenuation.
    ratio = np.linalg.norm(output) / np.linalg.norm(source)
    return float(20 * np.log10(ratio)) if ratio else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", help="Fetch pinned dependencies if missing")
    p.add_argument("--wav", action="store_true", help="Save local float WAV files")
    p.add_argument("--trials", type=int, default=3)
    args = p.parse_args()
    if args.trials <= 0:
        p.error("Trials must be positive")
    x, e, target, other = [read(ROOT / f"examples/{n}.wav")
                           for n in ("mixture", "enroll", "target", "interferer")]
    path = "LibriSpeech/dev-clean-2/1462/170142/1462-170142-0001.flac"
    with tarfile.open(ASSETS / "dev-clean-2.tar.gz") as tar:
        e2 = read(io.BytesIO(tar.extractfile(path).read()))[:5 * SR]
    report = dict(python=platform.python_version(), processor=platform.processor(), numpy=np.__version__,
                  rate=SR, samples=len(x), mixture_pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                  input_si_sdr_db=sisdr(x, target), swap_enroll=path, first_input_samples=512)
    signals = {}
    for name in ("focus", "fp32", "int8", "agent"):
        report[name], signals[name] = screen(name, x, e, target, other, e2, args)
    report["int8_vs_fp32"] = compare_precision(
        signals["int8"], signals["fp32"],
        report["int8"]["target_si_sdr_db"] - report["fp32"]["target_si_sdr_db"])
    (ROOT / "results/candidates_20261212.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
