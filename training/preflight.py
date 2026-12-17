"""Local TSE student training environment smoke test. No downloads or model weights."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile


def check_data(root):
    import soundfile as sf
    info = {}
    for split in ("train-100", "dev", "test"):
        parent = root / "wav16k/min" / split
        files = sorted((parent / "mix_clean").glob("*.wav"))
        if not files:
            raise ValueError(f"{split}: expected nonempty {parent}/mix_clean")
        for mix in files[:8]:
            audio = [sf.info(parent / sub / mix.name) for sub in ("mix_clean", "s1", "s2")]
            if not all(a.samplerate == 16000 and a.channels == 1
                       and a.frames == audio[0].frames > 0 for a in audio):
                raise ValueError(f"bad rate, channels or alignment: {mix.name}")
        info[split] = dict(mixtures=len(files), headers_checked=min(len(files), 8))
    return info


def main():
    import torch
    from torch import nn
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--work-dir", type=Path, default=Path.cwd())
    p.add_argument("--libri2mix", type=Path, help="Optional directory containing wav16k/min")
    args = p.parse_args()
    d = torch.device(args.device)
    report = dict(system=platform.system(), python=platform.python_version(), torch=torch.__version__,
                  cuda_build=torch.version.cuda, cpu_count=os.cpu_count(), device=str(d),
                  disk_free_gib=round(shutil.disk_usage(args.work_dir).free / (2**30), 1),
                  gpu_count=torch.cuda.device_count(), data="skipped", status="running")
    if d.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable. Check GPU allocation, driver and PyTorch build.")
        report.update(gpu=torch.cuda.get_device_name(0),
                      gpu_free_gib=round(torch.cuda.mem_get_info()[0] / (2**30), 1),
                      bf16_supported=torch.cuda.is_bf16_supported())
    else:
        torch.set_num_threads(2)
    torch.manual_seed(42)
    model = nn.GRU(64, 48, batch_first=True).to(d)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    signal = torch.randn(2, 48000, device=d)
    features = torch.stft(signal, n_fft=512, hop_length=128, window=torch.hann_window(
        512, device=d), center=False, return_complex=True).abs()[:, :64].transpose(1, 2)
    before = model.weight_ih_l0.detach().clone()
    for _ in range(2):
        opt.zero_grad()
        y, _ = model(features)
        loss = y.square().mean()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss) and not torch.equal(before, model.weight_ih_l0)
    with tempfile.TemporaryFile(dir=args.work_dir) as f:
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict()), f)
        f.flush()
        f.seek(0)
        saved = torch.load(f, map_location=d, weights_only=True)
        clone = nn.GRU(64, 48, batch_first=True).to(d)
        clone.load_state_dict(saved["model"])
        torch.optim.AdamW(clone.parameters()).load_state_dict(saved["optimizer"])
        assert torch.equal(model.weight_ih_l0, clone.weight_ih_l0)
    if args.libri2mix:
        report["data"] = check_data(args.libri2mix)
    report.update(status="passed", test="STFT + GRU + AdamW + checkpoint")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
