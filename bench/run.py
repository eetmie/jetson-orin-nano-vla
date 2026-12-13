"""Build the engines for an exported bundle, check them against the stock policy, benchmark.

    ./run.sh <bundle> [--duration-s 300] [--baseline]

VLA bundles come from ./export.sh, world-action-model bundles from scripts/wam.

Engines are cached per bundle under ~/.cache/jetson-orin-nano-vla; the first run builds
them (5-15 min), later runs go straight to the benchmark.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from bench import models

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "jetson-orin-nano-vla"

# AOT Triton stages per family: (stage, builder script, mode, extra flags). --score-fp32
# computes attention scores in FP32 where that measured faster and closer to stock.
AOT_STAGES = {
    "smolvla": [("vision", "build_vision.py", "triton-attention-flat", []),
                ("expert", "build_expert.py", "ffn", [])],
    "xvla": [("denoise", "build_denoise.py", "actions", ["--score-fp32"]),
             ("vision", "build_vision.py", "dwconv", [])],
    "evo1": [("output", "build_output.py", "gemv", []),
             ("step", "build_step.py", "attention", [])],
    "pi05": [("attention", "build_templates.py", "attention", ["--score-fp32"])],
    "groot": [("attention", "build.py", "all", [])],
}
# pi05-base's 50 action rows run faster on native TensorRT attention than on the
# kernel tuned for pi05-libero's 10 (118.5 vs 141.7 ms denoise).
NATIVE_ONLY = {"pi05-base"}


def detect_model(bundle: Path) -> str:
    from .model_contract import load as load_contract
    contract = load_contract(bundle)
    if contract:
        return contract["profile"]
    if (bundle / "wam.json").is_file():
        return json.loads((bundle / "wam.json").read_text())["model"]
    if (bundle / "export_info.json").is_file():
        return "smolvla-base"
    info = json.loads((bundle / "bundle.json").read_text())
    if info.get("policy") in ("pi05_libero", "pi05_openpi"):
        return "pi05-libero"
    if info.get("policy") == "pi05_lerobot":
        return "pi05-base"
    if info.get("model") == "evo1" or "random_action_head" in info:
        return "evo1-libero"
    if "deepstack" in info or "frames" in info:
        return "groot-n17-base"
    if "embodiment" in info:
        return "groot-n16-base"
    if "action_mode" in info or "domain_id" in info:
        return "xvla-base"
    raise ValueError(f"cannot tell which model {bundle} was exported from; pass --model")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inside(bundle: Path, name: str) -> Path:
    path = bundle / name
    if not path.resolve().is_relative_to(bundle.resolve()) or not path.is_file():
        raise ValueError(f"bundle is missing {name}; copy the whole export directory")
    return path


def validate_bundle(model: str, bundle: Path, optimized: bool) -> dict:
    """Refuse incomplete or altered bundles before spending minutes on engine builds."""
    if models.get(model).family == "wam":
        if not (bundle / "wam.json").is_file():
            raise ValueError(f"seal the bundle first: python3 scripts/wam/seal.py {bundle} {model}")
        info = json.loads(inside(bundle, "wam.json").read_text())
        if info.get("model") != model:
            raise ValueError(f"wam.json names {info.get('model')}, not {model}")
        check_manifest(bundle)
        return info
    meta = bundle / ("export_info.json" if model == "smolvla-base" else "bundle.json")
    info = json.loads(meta.read_text())
    if model == "smolvla-base":
        if not (info.get("fixture") or {}).get("file") or not info.get("embed_tokens"):
            raise ValueError("bundle lacks the stock-policy fixture; export it with ./export.sh")
        if optimized and ((info.get("kv") or {}).get("cross") != "expert-projected"
                          or info.get("n_cam_slots") != 2):
            raise ValueError("the SmolVLA AOT recipe is built for two-camera --hoist-cross-kv "
                             "exports (./export.sh smolvla); run other exports with --baseline")
    elif model in ("pi05-libero", "pi05-base"):
        if not info.get("complete"):
            raise ValueError("incomplete pi0.5 bundle")
        if optimized and model == "pi05-libero" and info.get("prefix_tokens") != 521:
            raise ValueError("the AOT attention recipe needs the compact 521-token prefix")
        if not list((bundle / "fixtures").glob("*.npz")):
            raise ValueError("pi0.5 bundle lacks stock-policy fixtures")
    else:
        fixture = (info.get("fixture") or {}).get("file")
        if not fixture:
            raise ValueError("bundle lacks the stock-policy fixture; export it with ./export.sh")
        inside(bundle, fixture)
        if model == "evo1-libero" and (info.get("random_action_head") or info.get("deployable") is False):
            raise ValueError("EVO1 bundle has a random action head, not trained weights")
    check_manifest(bundle)
    return info


def check_manifest(bundle: Path) -> None:
    """Every file in the bundle is listed in MANIFEST.sha256 and matches it."""
    covered = set()
    for line in inside(bundle, "MANIFEST.sha256").read_text().splitlines():
        if not line.strip():
            continue
        sha, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if digest(inside(bundle, name)) != sha:
            raise ValueError(f"bundle checksum mismatch: {name}")
        covered.add(Path(name).as_posix())
    extra = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*")
             if p.is_file() and p.name != "MANIFEST.sha256"
             and not (p.name.startswith("_meta_") and p.suffix == ".json")} - covered
    if extra:
        raise ValueError(f"files not in the bundle manifest: {sorted(extra)[:5]}")


# The modules that write into an engine cache, per family: engine and op-engine builds
# (trt_runtime, trt_ops) and the family's own artifacts (GR00T's step constants, pi0.5's
# templates). The AOT builders under bench/aot/<family> are added whole.
BUILDERS = {
    "smolvla": ["smolvla_trt.py"], "xvla": ["xvla_trt.py"], "evo1": ["evo1_trt.py"],
    "groot": ["groot_trt.py", "groot17_trt.py"], "pi05": ["pi05_trt.py"], "wam": [],
}


def imported(entries: list[Path]) -> set[Path]:
    """The repository files `entries` import, transitively, function-level imports
    included. A bare `import plugin` resolves beside the importing file, as the AOT
    scripts run with their own directory on sys.path."""
    seen, todo = set(), list(entries)
    while todo:
        path = todo.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Import):
                names = [(a.name, []) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [(node.module or "", [a.name for a in node.names])]
            else:
                continue
            for module, members in names:
                level = getattr(node, "level", 0)
                if level:
                    base = path.parents[level - 1]
                elif module.split(".")[0] == "bench":
                    base = ROOT
                else:
                    base = path.parent              # a sibling script module, if any
                mod = base.joinpath(*module.split(".")) if module else base
                for target in [mod, *(mod / m for m in members)]:
                    todo += [target.with_name(target.name + ".py"), target / "__init__.py"]
    return seen


def build_sources(model: str) -> list[Path]:
    """Every file whose change can change what a cache holds."""
    family = models.get(model).family
    vendor = ROOT / "bench/vendor"
    entries = [vendor / "trt_runtime.py", vendor / "trt_ops.py", *(vendor / f for f in BUILDERS[family])]
    # The AOT stage scripts and what they import; the rest of the folder (run_candidate.py,
    # which imports the whole benchmark) is hashed as plain files.
    aot = ROOT / "bench/aot" / family
    entries += [aot / script for _, script, _, _ in AOT_STAGES.get(family, [])]
    aot_files = {p for p in aot.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    return sorted(imported(entries) | aot_files | {ROOT / "uv.lock"})


def trt_version() -> str:
    """In a child process: on JetPack the venv links the system bindings without package
    metadata, and importing TensorRT here would hold ~240 MB through the whole benchmark."""
    return subprocess.run([sys.executable, "-c", "from bench.vendor.trt_runtime import _trt_version; "
                           "print(_trt_version())"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def cache_dir(model: str, bundle: Path, mode: str) -> Path:
    """One cache per bundle location and content, TensorRT version and engine-building
    source (build_sources). Each engine inside also carries its own ONNX/option key."""
    h = hashlib.sha256(str(bundle.resolve()).encode())
    h.update(digest(bundle / "MANIFEST.sha256").encode())
    h.update(trt_version().encode())
    for path in build_sources(model):
        h.update(path.relative_to(ROOT).as_posix().encode())
        h.update(path.read_bytes())
    return CACHE_ROOT / f"{model}-{mode}-{h.hexdigest()[:12]}"


def plan(model: str, bundle: Path, cache: Path, optimized: bool, duration: float, out: Path):
    spec = models.get(model)
    py = sys.executable
    if spec.family == "wam":
        entry = [py, "-m", spec.extras["module"], str(bundle), "--engines", str(cache / "engines")]
        return ([("TensorRT engines", cache / "engines", [*entry, "--build-only"])],
                [*entry, "--duration-s", str(duration), "--label", f"{model}.trt", "--out", str(out)])
    from .model_contract import load as load_contract
    contract = load_contract(bundle)
    label = contract["name"] if contract else model
    lean_tokenizer = spec.family == "smolvla" and (contract or {}).get("runtime", {}).get("lean_tokenizer", True)
    common = ["trt-split", "--model", model, "--bundle", str(bundle), "--chain", "graph",
              "--accumulate", "fp32"]
    entry = [py, "-m", "bench"]
    if lean_tokenizer:
        # The saved Rust tokenizer, without importing Transformers.
        entry = [py, "-c", "from bench.aot.smolvla.runtime_memory import install_lean_tokenizer; "
                 "install_lean_tokenizer(); from bench.cli import main; raise SystemExit(main())"]
    base = cache / "baseline-cache"
    stages = [("TensorRT engines", base, [*entry, *common, "--cache-dir", str(base), "--iters", "3",
                                          "--warmup", "2", "--idle-s", "0",
                                          "--out", str(cache / "baseline.json")])]
    flags = []
    if optimized and model not in NATIVE_ONLY:
        specs = AOT_STAGES[spec.family]
        for i, (name, script, mode, extra) in enumerate(specs):
            dest = cache / ("optimized-cache" if i == len(specs) - 1 else f"{name}-cache")
            command = [py, f"bench/aot/{spec.family}/{script}", "--mode", mode, *extra,
                       "--bundle", str(bundle), "--base-cache", str(base), "--out", str(dest)]
            if spec.family != "pi05":
                command += ["--accumulate", "fp32"]
            stages.append((f"AOT Triton {name}", dest, command))
            base = dest
        entry = [py, f"bench/aot/{spec.family}/run_candidate.py"]
        if spec.family == "smolvla":
            flags = ["--trim-host-heap"] + (["--lean-tokenizer"] if lean_tokenizer else [])
    bench = [*entry, *common, "--cache-dir", str(base), *flags, "--warmup", "10", "--idle-s", "3",
             "--duration-s", str(duration), "--label", f"{label}.{'aot' if optimized else 'trt'}",
             "--out", str(out)]
    return stages, bench


# A TensorRT build can take an 8 GB Orin Nano out of memory, and the board then freezes
# instead of killing the builder: a build stage is stopped once the board passes this.
# 0.4 GB short of the 7.9 GB total; pi0.5's TensorRT build needs 7.2 GB.
BUILD_LIMIT_BYTES = 7_500_000_000


def board_used() -> tuple[int, int]:
    """(bytes in use, total) from /proc/meminfo."""
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    total, available = (int(info[k].split()[0]) * 1024 for k in ("MemTotal", "MemAvailable"))
    return total - available, total


def execute(name: str, command: list[str], log: Path, cache: Path, guard: bool = False) -> None:
    """Run one stage, logging to `log`. With `guard` on a board of 8 GB or less, the stage
    and every process it started are killed if the board passes BUILD_LIMIT_BYTES."""
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONPATH": str(ROOT),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TRITON_CACHE_DIR": str(cache / "triton-cache")}
    started, peak = time.monotonic(), 0
    limit = BUILD_LIMIT_BYTES if guard and board_used()[1] < 9e9 else None
    print(f"  {name} ...", end="", flush=True)
    with log.open("w") as stream:
        # Its own session, so the builder subprocesses can be killed with it.
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            while proc.poll() is None:
                peak = max(peak, board_used()[0])
                if limit and peak > limit:
                    raise MemoryError
                time.sleep(0.2)
        except BaseException as e:             # the guard, Ctrl-C: nothing may keep building
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            if isinstance(e, MemoryError):
                print(" stopped", flush=True)
                raise SystemExit(f"{name}: the board passed {limit / 1e9:.1f} GB in use; stopped "
                                 f"to keep it from freezing. Close other programs and run again.")
            raise
    code = proc.returncode
    print(f" {time.monotonic() - started:.0f} s, board peak {peak / 1e9:.1f} GB"
          + ("" if code == 0 else " FAILED"), flush=True)
    if code:
        tail = log.read_text(errors="replace").splitlines()[-25:]
        print("\n".join("    " + line for line in tail), file=sys.stderr)
        raise SystemExit(f"{name} failed; full log: {log}")


def unapplied_masks(conf: Path = Path("/etc/nvpmodel.conf"),
                    gpu: Path = Path("/sys/devices/platform/gpu.0")) -> list[str]:
    """MAXN_SUPER's GPU power masks this boot did not get, e.g. ["tpc_pg_mask 0, want 240"]."""
    try:
        section = conf.read_text().split("NAME=MAXN_SUPER", 1)[1].split("\n<", 1)[0]
    except (OSError, IndexError):
        return []
    wrong = []
    for line in section.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in ("TPC_PG_MASK", "FBP_PG_MASK"):
            name = parts[1].lower()
            try:
                have = (gpu / name).read_text().strip()
            except OSError:
                continue
            if have != parts[2]:
                wrong.append(f"{name} {have}, want {parts[2]}")
    return wrong


def power_mode_note() -> None:
    try:
        mode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return
    if "MAXN_SUPER" not in mode:
        print("note: the published numbers use MAXN_SUPER with pinned clocks (./tune-board.sh); this board is in "
              + (mode.splitlines()[0].split(":")[-1].strip() if mode else "an unknown mode"))
    elif wrong := unapplied_masks():
        print(f"WARNING: MAXN_SUPER is not fully applied this boot ({'; '.join(wrong)}); the GPU was "
              "opened before nvpmodel. Numbers will not match the tables: run ./tune-board.sh and reboot.")


def summarize(result: Path) -> bool:
    """Print the result; False when the actions missed the parity gate."""
    r = json.loads(result.read_text())
    lat = r.get("latency_ms", {})
    ram = (((r.get("system") or {}).get("windows") or {}).get("load") or {}).get("ram_used_mb", {})
    meta = r.get("meta") or {}
    parity, ring = meta.get("fixture_parity") or {}, meta.get("ring_parity") or {}
    print(f"\n{r.get('label')}: {r.get('status')}")
    print(f"  p50 {lat.get('p50')} ms   p95 {lat.get('p95')} ms   {lat.get('hz_mean')} Hz")
    if ram.get("mean"):
        print(f"  RAM in use {ram['mean'] / 1024:.2f} GB (whole board)")
    if parity:
        print(f"  parity vs stock policy: {parity.get('status')}"
              + (f" (cosine {parity['cosine']:.6f}, max {parity['max_pct_range']:.2f} % of range)"
                 if "cosine" in parity else ""))
    if ring:
        misses = sum(not row["fp32_pass"] for row in ring.values())
        print(f"  ring observations missing the gate: {misses}/{len(ring)}")
    print(f"  full result: {result}")
    if parity.get("status", "PASS") != "PASS":
        print(f"  WARNING: parity {parity.get('status')}: these actions do not match the stock policy")
        return False
    return True


def main(argv=None) -> int:
    # A plain kill stops the stage it is running too (execute() cleans up on SystemExit).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    p = argparse.ArgumentParser(prog="run.sh", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle", type=Path, help="directory written by ./export.sh or sealed by scripts/wam/seal.py")
    p.add_argument("--model", choices=list(models.REGISTRY), help="default: read from the bundle")
    p.add_argument("--duration-s", type=float, default=300, help="benchmark length (default 300)")
    p.add_argument("--baseline", action="store_true", help="plain TensorRT engines, no AOT Triton kernels")
    p.add_argument("--rebuild", action="store_true", help="discard this bundle's cached engines first")
    p.add_argument("--out", type=Path, help="result JSON (default: in the engine cache)")
    args = p.parse_args(argv)
    if args.duration_s <= 0:
        p.error("--duration-s must be positive")
    bundle = args.bundle.expanduser().resolve()
    if not bundle.is_dir():
        p.error(f"{bundle} is not a directory")

    model = args.model or detect_model(bundle)
    optimized = not args.baseline and models.get(model).family != "wam"   # no AOT kernels for WAMs
    from .model_contract import aot_unavailable, export_info, load as load_contract
    contract = load_contract(bundle)
    if contract and contract["profile"] != model:
        p.error("--model disagrees with the model specification saved on the host PC")
    reason = aot_unavailable(contract, export_info(bundle))
    if optimized and reason:
        print(f"native TensorRT selected: {reason}")
        optimized = False
    print(f"{contract['name'] if contract else model}: {bundle}")
    validate_bundle(model, bundle, optimized)
    power_mode_note()

    cache = cache_dir(model, bundle, "aot" if optimized else "trt")
    if args.rebuild and cache.exists():
        shutil.rmtree(cache)
    (cache / "logs").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (args.out.expanduser().resolve() if args.out else cache / "runs" / f"{stamp}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        p.error(f"{out} exists")

    stages, bench = plan(model, bundle, cache, optimized, args.duration_s, out)
    for name, dest, command in stages:
        done = dest.with_name(dest.name + ".done")
        if done.exists():
            print(f"  {name}: cached")
            continue
        if dest.exists():                      # an interrupted build
            shutil.rmtree(dest)
        execute(name, command, cache / "logs" / f"{dest.name}.log", cache, guard=True)
        done.touch()
    execute(f"benchmark ({args.duration_s:.0f} s)", bench, cache / "logs" / f"benchmark-{stamp}.log", cache)
    return 0 if summarize(out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
