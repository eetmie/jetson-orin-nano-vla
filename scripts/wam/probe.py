"""What the WAM benchmarks share: engine builds, parity against the stock policy, the CLI.

./run.sh runs a WAM bundle in two steps, like a VLA bundle: `--build-only` builds the
engines into the cache directory (the same builder and cache keys as the VLAs), then the
benchmark loads them and writes the result. A bundle carries the stock policy's action
chunks for ring observations: FP32, which the parity gate compares against, and for most
models others (BF16, attention variants) for context. Ring observation 0 is the fixture.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bench.backends.base import record_parity
from bench.parity import chunk_metrics, fixture_report, passes
from bench.runner import run_benchmark, write_result
from bench.vendor.trt_device import Device
from bench.vendor.trt_runtime import Engines, prebuild_engines

# The settings every WAM number was measured with: optimization level 3 (level 1 ran
# Cosmos' GEMMs 7 % and its VAE convolutions 35 % slower), a 256 MiB workspace, and
# TensorRT's own accumulation: the graphs already carry their FP32-accumulate casts
# (export/vla_common/fp32_accumulate.py).
BUILD = {"opt_level": 3, "workspace_mb": 256, "accumulate": "auto"}


def build(bundle: Path, engines: Path, stages) -> SimpleNamespace:
    graphs = SimpleNamespace(names=list(stages), root=bundle)
    prebuild_engines(graphs, engines, **BUILD)
    return graphs


def load_device(bundle: Path, engines: Path, stages) -> Device:
    return Device(Engines(build(bundle, engines, stages), engines))


def load_ring(path: Path) -> dict[int, np.ndarray]:
    """Reference chunks keyed by ring observation index."""
    with np.load(path) as refs:
        return {int(k): refs[k] for k in refs.files}


def ring_row(actual, fp32, **others) -> dict:
    """One observation against the FP32 stock chunk (gated) and other references (reported)."""
    m = chunk_metrics(actual, fp32)
    row = {"fp32_cosine": m["cosine"], "fp32_max_abs": m["max_abs"],
           "fp32_max_pct_range": m["max_pct_range"], "fp32_pass": passes(m)}
    for name, ref in others.items():
        o = chunk_metrics(actual, ref)
        row[f"{name}_cosine"], row[f"{name}_max_abs"] = o["cosine"], o["max_abs"]
        row[f"{name}_vs_fp32_cosine"] = chunk_metrics(ref, fp32)["cosine"]
    return row


def fixture_parity(actual, reference, what: str) -> dict:
    if not np.isfinite(actual).all():
        raise ValueError("non-finite fixture actions")
    report = fixture_report(chunk_metrics(actual, reference), what)
    record_parity(report, report["status"] == "PASS", f"fixture parity failed: {report}")
    return report


def main(make_probe, source, stages, description: str, **run_options) -> None:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--engines", type=Path, required=True, help="engine cache directory")
    ap.add_argument("--build-only", action="store_true", help="build the engines and stop")
    ap.add_argument("--duration-s", type=float, default=300, help="benchmark length (default 300)")
    ap.add_argument("--label", help="result label")
    ap.add_argument("--out", type=Path, help="result JSON")
    args = ap.parse_args()
    bundle, engines = args.bundle.resolve(), args.engines.resolve()
    if args.build_only:
        build(bundle, engines, stages)
        return
    if args.out is None:
        ap.error("--out is required")
    result = run_benchmark(make_probe(bundle, engines), source, duration_s=args.duration_s,
                           label=args.label, **{"fps": 20, **run_options})
    write_result(result, args.out)
    if result["status"] != "ok":
        print(result.get("traceback") or result.get("error"), file=sys.stderr)
        sys.exit(1)
