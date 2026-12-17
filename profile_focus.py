"""Measure Focus 1 with fixed enrollment, native calls and a paced 8 ms FIFO."""
import argparse
import hashlib
import json
import platform
import statistics
import time

from benchmark_candidates import ASSETS, ROOT, SR, Stream8, delta, read, run, sisdr, stats
import numpy as np
import alkove

TICK = time.perf_counter_ns
CACHE = ASSETS / "alkove_sdk"


def timed(fn, *args, **kw):
    start = TICK()
    val = fn(*args, **kw)
    return val, (TICK() - start) / 1e6


def setup(models, e, light):
    # Split Chain(voiceprint=pcm) exactly as implemented in SDK 0.6.1.
    voice, embed = timed(lambda: alkove.Timbre(models).embed(e))
    chain, create = timed(alkove.Chain, models, voiceprint=voice, gate=False,
                          cue=False, normalize=False, low_power=light)
    sample = 0.
    if not light:
        _, sample = timed(chain._c.set_sample, alkove._samples(e))
    return chain, dict(timbre_ms=embed, chain_ms=create, sample_ms=sample,
                       total_ms=embed + create + sample)


def trial(chain, x, paced):
    core, sdk, wrapper, fifo, idle, finish, first = [], [], [], [], [], [], None
    sleeping = 0

    def step(h):
        nonlocal sleeping
        t0 = TICK()
        pcm = alkove._samples(h)
        t1 = TICK()
        out, events, _, turned = chain._c.step(pcm)
        t2 = TICK()
        y, _ = alkove._audio(out), alkove._events(events) + turned
        t3 = TICK()
        core.append((t2 - t1) / 1e6)
        sdk.append((t3 - t0) / 1e6)
        wrapper.append(sdk[-1] - core[-1])
        sleeping += int(chain.sleeping)
        return y

    s = Stream8(256, step)
    start = TICK()
    parts = []
    end = len(x) // 128 * 128
    for i in range(0, end, 128):
        due = start + (i + 128) * 62500
        if paced and due > TICK():
            time.sleep(max(0., (due - TICK()) / 1e9))
        before = TICK()
        part = s.push(x[i:i + 128])
        stop = TICK()
        ms = (stop - before) / 1e6
        if i % 256:
            fifo.append(ms - sdk[-1])
        else:
            idle.append(ms)
        if len(part):
            if first is None:
                assert i == 384
                first = (stop - start) / 1e6
            finish.append((stop - due) / 1e6)
            parts.append(part)
    normal = len(core)
    tail, flush = timed(s.flush, x[end:])
    y = np.concatenate(parts + [tail])
    assert len(y) == len(x) and np.isfinite(y).all()
    return y, dict(native=core[:normal], sdk=sdk[:normal], wrapper=wrapper[:normal],
                   active_overhead=fifo, fifo_only=idle, finish=finish,
                   active=[a + b for a, b in zip(sdk, fifo)], first=first,
                   flush_ms=flush, sleeping=sleeping)


def report(trials):
    metrics = {}
    for key in ("native", "wrapper", "active_overhead", "fifo_only", "active", "finish"):
        values = [t[key] for t in trials]
        flat = sum(values, [])
        metrics[key] = dict(**stats(flat), mean=statistics.mean(flat),
                            over_16ms=sum(t > 16 for t in flat),
                            per_run_mean=list(map(statistics.mean, values)))
    for key in ("first", "flush_ms", "sleeping"):
        metrics[key] = [t[key] for t in trials]
    metrics["native_fraction"] = sum(sum(t["native"]) for t in trials) / sum(
        sum(t["active"]) + sum(t["fifo_only"]) for t in trials)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--prepare-native", action="store_true", help="Local input files for Rust profiler")
    args = p.parse_args()
    assert alkove.__version__ == "0.6.1" and args.trials > 0
    x, e, target, other = [read(ROOT / f"examples/{k}.wav") for k in
                           ("mixture", "enroll", "target", "interferer")]
    baseline = json.loads((ROOT / "results/candidates_20261212.json").read_text())
    assert hashlib.sha256(x.tobytes()).hexdigest() == baseline["mixture_pcm_sha256"]
    models, load_ms = timed(alkove.Models.load, ["focus"], cache=CACHE, download=False)
    assert all(alkove.MANIFEST["models"][k] == v for k, v in baseline["focus"]["model"].items())
    results = dict(sdk=alkove.__version__, python=platform.python_version(),
                   processor=platform.processor(), cached_load_ms=load_ms,
                   sha256=baseline["mixture_pcm_sha256"], samples=len(x))
    if args.prepare_native:
        folder = ASSETS / "focus_inputs"
        folder.mkdir(exist_ok=True)
        emb = alkove.Timbre(models).embed(e).embedding
        for key, a in (("enroll", e), ("mixture", x), ("print", emb)):
            np.asarray(a, dtype="<f4").tofile(folder / f"{key}.bin")
    for light in (False, True):
        key = "main_print_only" if light else "split"
        warm, _ = setup(models, e, light)
        run(256, lambda h: warm.step(h)[0], x[:4096])
        ready, paced, rates, cpu, first, costs, lags = [], [], [], [], [], [], []
        for _ in range(args.trials):
            chain, prep = setup(models, e, light)
            ready.append(prep)
            before = time.process_time()
            y, rate, *_ = run(256, lambda h: chain.step(h)[0], x)
            cpu.append((time.process_time() - before) * SR / len(x))
            rates.append(rate)
            direct = alkove.Chain(models, voiceprint=alkove.Timbre(models).embed(e) if light else e,
                                  gate=False, cue=False, normalize=False, low_power=light)
            ref, _, t, service, lag = run(256, lambda h: direct.step(h)[0], x, paced=True)
            first.append(t)
            costs.extend(service)
            lags.extend(lag)
            probe, _ = setup(models, e, light)
            z, detail = trial(probe, x, True)
            assert np.array_equal(y, ref) and np.array_equal(y, z)
            paced.append(detail)
            print(key, "RTF", round(rate, 3), "first", round(t, 2), flush=True)
        single, _ = setup(models, e, light)
        absent = run(256, lambda h: single.step(h)[0], other)[0]
        results[key] = dict(setup=ready, rtf=rates, process_cpu_seconds_per_second=cpu,
                            first_ms=first, callback_ms=stats(costs), finish_ms=stats(lags),
                            profiled_ms=report(paced), max_abs_vs_public=delta(y, ref)["max_abs"],
                            si_sdr_db=sisdr(y, target),
                            absent_db=float(20 * np.log10(np.linalg.norm(absent) / np.linalg.norm(other))))
        if not light:
            assert abs(sisdr(y, target) - baseline["focus"]["target_si_sdr_db"]) < 1e-5
            full = y
        else:
            results["main_vs_split"] = delta(y, full)
    (ROOT / "results/focus_sdk.json").write_text(json.dumps(results, indent=2, allow_nan=False)
                                                 + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
