"""Benchmark the fixed LIBERO LaWAM proof-of-concept bundle on a Jetson."""

import time

import numpy as np

from bench.backends.base import Backend, InferResult
from bench.obs import SyntheticObs
from bench.vendor.trt_device import DevBuf
from scripts.wam.probe import fixture_parity, load_device, load_ring, main, ring_row

TASK = "Pick up the cube."
FRONT = (
    [f"vis{i}" for i in range(4)]
    + [f"lang{i}" for i in range(4)]
    + ["dino", "latent", "kv"]
)
KV = ("kt", "vt", "ki", "vi")
FLOW = [f"g{i}" for i in range(4)]


class LaWAMProbe(Backend):
    name = "lawam-libero-split-poc"
    noise_injected = True

    def __init__(self, bundle, engines):
        self.bundle, self.engines = bundle, engines
        self.parity = {}
        self.ring_parity = {}

    def constant(self, array):
        buf = DevBuf(array.shape, array.dtype)
        self.device.set_once(buf, array)
        return buf

    def load(self):
        self.device = load_device(self.bundle, self.engines, FRONT + FLOW)
        # vis0 and dino read the same uint8 camera frames and normalize them on the GPU.
        self.bound = {"frames": self.device.buf_for("vis0", "frames")}
        for stage in FRONT:
            self.bound.update(self.device.outputs(stage))
        self.hidden = [self.device.buf_for("g0", "out") for _ in range(2)]
        self.actions = [self.device.buf_for("g3", "out") for _ in range(2)]
        self.initial = self.device.buf_for("g0", "actions")
        with np.load(self.bundle / "fixture.npz") as f:
            self.pos = self.constant(f["pos"])
            self.times = [self.constant(t[None]) for t in f["times"]]
        with np.load(self.bundle / "post.npz") as f:
            self.lo, self.hi = f["lo"][:6], f["hi"][:6]
        with np.load(self.bundle / "input.npz") as f:
            self.bound["frames"].host()[...] = f["frames"]
            self.initial.host()[...] = f["noise"][:, : self.initial.shape[1]]
            reference = f["reference"].astype(np.float64)
        # The stock policy with eager and SDPA attention (BF16 VLM), and in FP32: the gate.
        self.references = {kind: load_ring(self.bundle / name) for kind, name in (
            ("eager", "ring-reference.npz"), ("sdpa", "ring-sdpa-reference.npz"), ("fp32", "ring-fp32-reference.npz"))}
        self.enqueue()
        self.device.sync()
        self.graph = self.device.capture(self.enqueue)
        self.device.launch(self.graph)
        self.device.sync()
        actual = self.actions[1].host()[:, :8, :7].astype(np.float64)
        if not np.isfinite(actual).all():
            for stage in FRONT:  # which stage went non-finite
                for key in self.device.spec(stage):
                    if self.device.spec(stage)[key][2]:
                        continue
                    value = self.bound[key]
                    self.device.download(value)
                    self.device.sync()
                    print(stage, key, "finite fraction", np.isfinite(value.host()).mean(), flush=True)
        self.parity = fixture_parity(actual, reference,
                                     "FP32 LeRobot LaWAM normalized 8x7 action chunk, observation 0")

    def enqueue(self):
        self.enqueue_front()
        self.enqueue_flow()

    def enqueue_front(self):
        self.device.upload_staged(self.bound["frames"])
        self.device.upload_staged(self.initial)
        for stage in FRONT:
            self.device.enqueue(stage, self.bound)

    def enqueue_flow(self):
        actions = self.initial
        for step, timestep in enumerate(self.times):
            for i, stage in enumerate(FLOW):
                out = self.hidden[i % 2] if i < 3 else self.actions[step % 2]
                self.device.enqueue(
                    stage,
                    {
                        "x": self.hidden[(i + 1) % 2],
                        "context": self.bound["context"],
                        "t": timestep,
                        "pos": self.pos,
                        "actions": actions,
                        "out": out,
                        **{k: self.bound[f"{k}{i}"] for k in KV},
                    },
                )
            actions = out
        self.device.download(actions)

    def infer(self, obs):
        start = time.perf_counter()
        self.bound["frames"].host()[...] = obs.images
        self.initial.host()[...] = obs.noise[:, : self.initial.shape[1]]
        prepared = time.perf_counter()
        self.device.launch(self.graph)
        self.device.sync()
        normalized = self.actions[1].host()[0, :8, :7].astype(np.float32)
        if obs.index in self.references["fp32"] and obs.index not in self.ring_parity:
            refs = {kind: ring[obs.index] for kind, ring in self.references.items()}
            self.ring_parity[obs.index] = ring_row(normalized, refs.pop("fp32"), **refs)
        actions = np.clip(normalized, -1, 1)
        actions[:, :6] = (actions[:, :6] + 1) / 2 * (self.hi - self.lo) + self.lo
        actions[:, 6] = np.where(actions[:, 6] >= 0.5, 1, -1)
        return InferResult(
            actions,
            {
                "total": (time.perf_counter() - start) * 1000,
                "preprocess": (prepared - start) * 1000,
            },
        )

    def meta(self):
        return {
            "chunk_size": 8,
            "cameras": 2,
            "flow_steps": 10,
            "task": TASK,
            "embodiment_id": 25,
            "fixture_parity": self.parity,
            "ring_parity": self.ring_parity,
            "checkpoint_revision": "f3d7b131bf612127a6e384ea84f563bc23564832",
        }

    def close(self):
        if hasattr(self, "graph"):
            self.device.destroy_graph(self.graph)


if __name__ == "__main__":
    main(LaWAMProbe, SyntheticObs(task=TASK, chunk_size=50, state_dim=32, n_views=2, h=256, w=256),
         FRONT + FLOW, __doc__)
