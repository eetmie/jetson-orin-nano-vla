# ─────────────────────────────────────────────────────────────────────────────
# VENDORED from spark-projects @ 9e367cd — vla-onnx/groot/pipeline.py
#
# GR00T N1.6 split bundle on TensorRT alone: no ONNX Runtime, no torch. Given the
# benchmark's preprocessing and fixture gate; the engine runtime is trt_runtime.py.
# The graph order, host glue and denoising loop are the tested implementation.
# ─────────────────────────────────────────────────────────────────────────────
"""GR00T N1.6 split-engine inference on the TensorRT runtime, numpy host glue.

GR00T deploys ~2.3 B params, so only a runtime that holds each weight once fits: the
engines load through trt_runtime.Engines (why not ORT: see there).

Pipeline per observation (V views, 4 denoising steps):

    host     tokens -> rows of the mmap'd FP16 embedding table (never resident)
    vision_k [V,3,252,252] -> [V,81,2048]
    host     scatter image tokens into the sequence (right-padded to a fixed S)
    llm_k    16 Qwen3 layers + final norm
    cond     vlln, embodiment-sliced state encoder
    4x:  time -> dit_0 .. dit_10   (last chunk applies the decoder and Euler step)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..parity import chunk_metrics, fixture_report
from .imaging import lookup, normalize_table
from .trt_runtime import Engines

# ── bundle + host glue ──────────────────────────────────────────────────────


class Bundle:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.b = json.loads((self.root / "bundle.json").read_text())
        self.embed = np.load(self.root / self.b["embed_tokens"], mmap_mode="r")
        self.names = [g["name"] for g in self.b["graphs"]]
        self.graph = {g["name"]: g for g in self.b["graphs"]}
        self.vision = [n for n in self.names if n.startswith("vision_")]
        self.llm = [n for n in self.names if n.startswith("llm_")]
        self.dit = [n for n in self.names if n.startswith("dit_")]
        self.mod = [n for n in self.names if n.startswith("mod_")]
        self.kv = [n for n in self.names if n.startswith("kv_")]
        self.consts = None
        ids = np.asarray(self.b["input_ids"], dtype=np.int64)
        n, neg = self.b["prompt_tokens"], np.float32(self.b["mask_neg"])
        valid = np.arange(ids.shape[0]) < n
        img = ids == self.b["image_token"]
        self.input_ids = ids
        self.image_positions = img
        self.text_bias = np.where(~img & valid, 0.0, neg).astype(np.float32)[None, None]
        self.image_bias = np.where(img & valid, 0.0, neg).astype(np.float32)[None, None]
        self._normalize = None      # (x/255 - mean)/std as a lookup table, built on first use
        # The prompt never changes within a bundle, so its embedded rows are gathered once.
        self.prompt_embeds = np.asarray(self.embed[ids], dtype=np.float32)[None]

    def preprocess(self, image_u8: np.ndarray) -> np.ndarray:
        """One HxWx3 uint8 frame -> [3,H',W'] float32, as the stock eval pipeline does it.

        Gr00tN1d6Processor eval transform: letterbox to square, shortest edge to 256
        (INTER_AREA), center crop 0.95, shortest edge back to 256; then the Eagle
        processor's resize to a multiple of 28 (PIL bicubic), and (x/255 - 0.5)/0.5.
        """
        import cv2
        from PIL import Image

        h, w = image_u8.shape[:2]
        if h != w:
            m = max(h, w)
            top, left = (m - h) // 2, (m - w) // 2
            image_u8 = cv2.copyMakeBorder(image_u8, top, m - h - top, left, m - w - left,
                                          cv2.BORDER_CONSTANT, value=0)
        edge = self.b.get("shortest_image_edge", 256)
        frac = self.b.get("crop_fraction", 0.95)

        def smallest_max(img):
            hh, ww = img.shape[:2]
            s = edge / min(hh, ww)
            if s == 1:
                return img
            return cv2.resize(img, (round(ww * s), round(hh * s)), interpolation=cv2.INTER_AREA)

        img = smallest_max(image_u8)
        hh, ww = img.shape[:2]
        ch, cw = int(hh * frac), int(ww * frac)
        y0, x0 = (hh - ch) // 2, (ww - cw) // 2
        img = smallest_max(img[y0:y0 + ch, x0:x0 + cw])
        th, tw = self.b["image_hw"]
        img = np.asarray(Image.fromarray(img).resize((tw, th), Image.BICUBIC))
        if self._normalize is None:
            mean, std = self.b["image_mean"], self.b["image_std"]
            self._normalize = normalize_table(lambda u: (u.astype(np.float32) / 255.0 - mean) / std)
        return np.ascontiguousarray(lookup(img, self._normalize).transpose(2, 0, 1))


def _pool_name(output: str) -> str:
    """A DiT output's name as the next graph's input: h_out -> h, actions_next -> actions."""
    for suffix in ("_out", "_next"):
        if output.endswith(suffix):
            return output[:-len(suffix)]
    return output


def step_constants(bundle, run) -> list[dict]:
    """Per denoising step, everything that depends on the timestep alone: the time
    graph's encodings and, in schema 2 bundles, every block's AdaLN modulation (the
    mod graphs). Computed once; the runtime can unload the mod engines afterwards."""
    if bundle.consts is None:
        consts = []
        for step in bundle.b["timesteps"]:
            c = dict(run("time", {"t": np.array([step], np.float32)}))
            for name in bundle.mod:
                c.update(run(name, {"t_proj": c["t_proj"]}))
            consts.append(c)
        bundle.consts = consts
    return bundle.consts


def _write_constants(root: str, cache_dir: str) -> None:
    """Subprocess entry: load only the time and mod engines, write their per-step outputs."""
    from types import SimpleNamespace

    b = json.loads((Path(root) / "bundle.json").read_text())
    mods = [g["name"] for g in b["graphs"] if g["name"].startswith("mod_")]
    sub = SimpleNamespace(root=Path(root), b=b, names=["time", *mods], mod=mods, consts=None)
    engines = Engines(sub, cache_dir)
    consts = step_constants(sub, engines.run)
    np.savez(Path(cache_dir).expanduser() / "step_constants.npz",
             **{f"{i}/{k}": v for i, c in enumerate(consts) for k, v in c.items()})


def load_step_constants(bundle, cache_dir) -> list[dict]:
    """step_constants, computed in a short-lived subprocess and cached beside the engines.

    The mod engines are needed only for this: run in the benchmark process, the memory
    they held is not given back to the board after they are released (measured: RSS
    falls by their size, MemAvailable does not move).
    """
    cache = Path(cache_dir).expanduser()
    path, key = cache / "step_constants.npz", cache / "step_constants.key"
    want = "\n".join((cache / f"{n}.onnx.sha256").read_text().strip()
                      for n in ["time", *bundle.mod]) + f"\n{bundle.b['timesteps']}"
    if not (path.exists() and key.exists() and key.read_text() == want):
        subprocess.run(
            [sys.executable, "-c",
             "import sys; from bench.vendor.groot_trt import _write_constants; "
             "_write_constants(sys.argv[1], sys.argv[2])", str(bundle.root), str(cache)],
            check=True, cwd=str(Path(__file__).resolve().parents[2]))
        key.write_text(want)
    with np.load(path) as z:
        consts = [{} for _ in bundle.b["timesteps"]]
        for k in z.files:
            i, name = k.split("/", 1)
            consts[int(i)][name] = z[k]
    bundle.consts = consts
    return consts


def denoise(bundle, run, pool: dict, noise: np.ndarray) -> np.ndarray:
    """The DiT loop, fed by graph input names, so both bundle layouts run.

    pool: vl, state_features and the attention biases. Schema 2 bundles add the
    cross-attention K/V (kv graphs, once per observation) and per-step modulation;
    schema 1 bundles carry vl and temb through the chunks instead.
    """
    pool = dict(pool)
    for name in bundle.kv:
        pool.update(run(name, {"vl": pool["vl"]}))
    actions = noise.astype(np.float32)
    for c in step_constants(bundle, run):
        pool.update(c)
        pool["actions"] = actions
        for name in bundle.dit:
            out = run(name, {k: pool[k] for k in bundle.graph[name]["inputs"]})
            pool.update({_pool_name(k): v for k, v in out.items()})
        actions = pool["actions"]
    return actions


def infer(bundle: Bundle, run, pixel_values: np.ndarray, state: np.ndarray,
          noise: np.ndarray, timings: dict | None = None) -> np.ndarray:
    """One action chunk. pixel_values [V,3,H,W], state [1,1,128], noise [1,50,128]."""
    t = {} if timings is None else timings
    t0 = time.perf_counter()
    x = pixel_values
    for name in bundle.vision:
        x = next(iter(run(name, {"pixel_values" if name == bundle.vision[0] else "x": x}).values()))
    t1 = time.perf_counter()
    h = bundle.prompt_embeds.copy()
    h[0, bundle.image_positions] = x.reshape(-1, x.shape[-1])
    for name in bundle.llm:
        h = next(iter(run(name, {"h": h}).values()))
    cond = run("cond", {"features": h, "state": state.astype(np.float32)})
    t2 = time.perf_counter()
    actions = denoise(bundle, run, {"vl": cond["vl"], "state_features": cond["state_features"],
                                    "text_bias": bundle.text_bias,
                                    "image_bias": bundle.image_bias}, noise)
    t3 = time.perf_counter()
    t.update(vision=(t1 - t0) * 1e3, backbone=(t2 - t1) * 1e3, denoise=(t3 - t2) * 1e3,
             total=(t3 - t0) * 1e3)
    return actions


# ── fixture gate ─────────────────────────────────────────────────────────────


def validate_fixture(bundle: Bundle, engines: Engines) -> dict:
    """Engines vs the stock-PyTorch FP32 outputs the exporter stored in the bundle.

    Same pixels, state and noise as the reference; fails closed on the full chunk.
    `image_preprocess` checks this runtime's host preprocessing against the stock
    processor's own pixels for the same raw frames.
    """
    fx = bundle.b.get("fixture") or {}
    path = bundle.root / fx.get("file", "fixture.npz")
    if not path.exists():
        return {"status": "MISSING", "file": str(path)}
    r = np.load(path)
    act = infer(bundle, engines.run, r["pixel_values"].astype(np.float32), r["state"], r["noise"])
    ref = r["action_pred"]
    pre = np.stack([bundle.preprocess(np.ascontiguousarray(im)) for im in r["raw"]])
    reports = {
        "action": chunk_metrics(act[:, 0], ref[:, 0]),
        "chunk": chunk_metrics(act, ref),
        "image_preprocess": chunk_metrics(pre, r["pixel_values"]),
    }
    return fixture_report(reports["chunk"], fx.get("source", "stock PyTorch float32"), reports=reports)
