"""Benchmark the Light-WAM LIBERO-Goal (Wan2.1 state-fusion) bundle on a Jetson."""

import time

import numpy as np

from bench.backends.base import Backend, InferResult
from bench.obs import SyntheticObs
from scripts.wam.probe import fixture_parity, load_device, load_ring, main, ring_row

STAGES = ["vae", "dit0", "dit1", "dit2", "dit3", "dit4", "head"]
HORIZON, ACTION_DIM, REPLAN = 32, 7, 10
TASK = "open the middle drawer of the cabinet"


def source():
    return SyntheticObs(task=TASK, chunk_size=HORIZON, state_dim=8, n_views=2, h=256, w=256, state_scale=0.1)


class LightWAMProbe(Backend):
    name = "lightwam-libero-split-poc"

    def __init__(self, bundle, engines):
        self.bundle, self.engines = bundle, engines
        self.parity = {}
        self.ring_parity = {}

    def load(self):
        self.device = load_device(self.bundle, self.engines, STAGES)
        self.bound = {name: self.device.buf_for(stage, name)
                      for stage, name in (("vae", "frames"), ("dit0", "context"), ("dit0", "mask"), ("dit0", "state"))}
        for stage in STAGES:
            self.bound.update(self.device.outputs(stage))
        with np.load(self.bundle / "input.npz") as f:
            self.bound["frames"].host()[...] = f["frames"]
            self.bound["state"].host()[...] = f["state"]
            self.device.set_once(self.bound["context"], f["context"])  # the fixed task prompt's T5 tokens
            self.device.set_once(self.bound["mask"], f["mask"])
            reference = f["reference"]
        with np.load(self.bundle / "stats.npz") as f:
            self.scale, self.offset = f["scale"], f["offset"]
        self.references = {kind: load_ring(self.bundle / f"ring-{kind}-reference.npz") for kind in ("fp32", "bf16")}
        self.enqueue()  # allocates the pinned staging buffers, which a capture cannot
        self.device.sync()
        self.graph = self.device.capture(self.enqueue)
        self.device.launch(self.graph)
        self.device.sync()
        self.parity = fixture_parity(self.bound["actions"].host()[0], reference,
                                     "FP32 stock Light-WAM normalized 32x7 action chunk, observation 0")

    def enqueue(self):
        self.device.upload_staged(self.bound["frames"])
        self.device.upload_staged(self.bound["state"])
        for stage in STAGES:
            self.device.enqueue(stage, self.bound)
        self.device.download(self.bound["actions"])

    def infer(self, obs):
        start = time.perf_counter()
        self.bound["frames"].host()[...] = obs.images
        self.bound["state"].host()[...] = obs.state
        prepared = time.perf_counter()
        self.device.launch(self.graph)
        self.device.sync()
        normalized = self.bound["actions"].host()[0].astype(np.float32)
        if obs.index in self.references["fp32"] and obs.index not in self.ring_parity:
            self.ring_parity[obs.index] = ring_row(normalized, self.references["fp32"][obs.index],
                                                   bf16=self.references["bf16"][obs.index])
        return InferResult(
            (normalized - self.offset) / self.scale,  # min/max normalizer: n = x * scale + offset
            {"total": (time.perf_counter() - start) * 1000, "preprocess": (prepared - start) * 1000},
        )

    def meta(self):
        return {
            "chunk_size": HORIZON,
            "replan_steps": REPLAN,
            "cameras": 2,
            "task": TASK,
            "fixture_parity": self.parity,
            "ring_parity": self.ring_parity,
        }

    def close(self):
        if hasattr(self, "graph"):
            self.device.destroy_graph(self.graph)


if __name__ == "__main__":
    main(LightWAMProbe, source(), STAGES, __doc__)
