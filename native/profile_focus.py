"""Build an isolated profiling copy of alkove-core and aggregate Rust timings."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
BUILD = ASSETS / "focus_build"
VERSION = "0.6.1"
CHECKSUM = "16c5343b88ba6f534b7bdcc93d5d5b32d7e5394ef39e694d38bad9c10b185abd"
FOCUS = "25028c1f9faf765ccab4076716b5e8a8e756cd7662babd2bc078951982df5ce4"


def build():
    archive = ASSETS / "alkove-src.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == CHECKSUM
    with ZipFile(archive) as z:
        for path in z.namelist():
            rel = path.removeprefix("alkove-0.6.1/")
            if rel.startswith(("crates/engine/", "crates/core/")) and not rel.endswith("/"):
                out = BUILD / rel
                out.parent.mkdir(exist_ok=True, parents=True)
                out.write_bytes(z.read(path))
    with (BUILD / "crates/core/src/focus.rs").open("a", encoding="utf8") as f:
        f.write("""
impl Focus {
    pub fn profile_session(&mut self, split: bool) -> &mut Session {
        if split { &mut self.told.as_mut().unwrap().split } else { &mut self.net }
    }
}
""")
    shutil.copyfile(ROOT / "native/focus_profile.rs", BUILD / "focus_profile.rs")
    (BUILD / "Cargo.toml").write_text("""
[workspace]
members = ["crates/engine", "crates/core"]
resolver = "2"
[workspace.package]
version = "0.6.1"
edition = "2021"
rust-version = "1.88"
license = "Apache-2.0"
repository = "https://github.com/alkove-ai/alkove"
[package]
name = "focus-profile"
version = "0.1.0"
edition = "2021"
[[bin]]
name = "focus-profile"
path = "focus_profile.rs"
[dependencies]
alkove-core = { path = "crates/core" }
alkove-engine = { path = "crates/engine" }
[profile.release]
opt-level = 3
lto = true
codegen-units = 1
[profile.release.package.alkove-core]
opt-level = "s"
""", encoding="utf8")
    subprocess.run(["cargo", "build", "--release", "--offline"], check=True, cwd=BUILD)


def main():
    build()
    model = ASSETS / "alkove_sdk" / FOCUS / "alkove-focus-1.alk"
    assert hashlib.sha256(model.read_bytes()).hexdigest() == FOCUS
    raw = subprocess.check_output([BUILD / "target/release/focus-profile", model], cwd=ROOT, text=True)
    data = dict(version=VERSION, rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                focus_sha256=FOCUS, threads=1, plans={})
    for line in raw.splitlines():
        tag, plan, *args = line.split("\t")
        if tag == "plan":
            n, arena, state = map(int, args)
            data["plans"][plan] = dict(steps=n, arena_f32=arena, state_f32=state)
        elif tag == "run":
            _, frames, ns = map(int, args)
            row = data.setdefault(plan, dict(frames=frames, direct_ms=[], ops_ns=Counter(),
                                             count=Counter(), step_ns=Counter()))
            row["direct_ms"].append(ns / frames / 1e6)
        else:
            trial, idx, kind, ns = args
            row = data[plan]
            row["ops_ns"][kind] += int(ns)
            row["step_ns"][idx + "-" + kind] += int(ns)
            if trial == "0":
                row["count"][kind] += 1
    for name in ("split", "main"):
        row = data[name]
        assert sum(row["count"].values()) == data["plans"][name]["steps"]
        ns = sum(row["ops_ns"].values())
        row["instrumented_ms"] = ns / (row["frames"] * len(row["direct_ms"])) / 1e6
        row["share_pct"] = {k: round(100 * v / ns, 3) for k, v in row.pop("ops_ns").most_common()}
        row["top10_pct"] = {k: round(100 * v / ns, 3) for k, v in row.pop("step_ns").most_common(10)}
    (ROOT / "results/focus_native.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
