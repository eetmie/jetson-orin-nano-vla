"""Benchmark the FAR LIBERO (I-JEPA-H) bundle on a Jetson."""

import time

import numpy as np

from bench.backends.base import Backend, InferResult
from bench.obs import SyntheticObs
from scripts.wam.probe import fixture_parity, load_device, load_ring, main, ring_row

STAGES = ["enc0", "enc1", "enc2", "enc3", "head"]


class FARProbe(Backend):
    name = "far-libero-split-poc"

    def __init__(self, bundle, engines):
        self.bundle, self.engines = bundle, engines
        self.parity = {}
        self.ring_parity = {}

    def load(self):
        self.device = load_device(self.bundle, self.engines, STAGES)
        self.bound = {"frames": self.device.buf_for("enc0", "frames"), "task": self.device.buf_for("head", "task")}
        for stage in STAGES:
            self.bound.update(self.device.outputs(stage))
        with np.load(self.bundle / "input.npz") as f:
            self.bound["frames"].host()[...] = f["frames"]
            self.device.set_once(self.bound["task"], f["task"])
            self.task_id = int(f["task"][0])
            reference = f["reference"]
        with np.load(self.bundle / "stats.npz") as f:
            self.mean, self.std = f["mean"], f["std"]
        self.references = {kind: load_ring(self.bundle / f"ring-{kind}-reference.npz") for kind in ("fp32", "bf16")}
        self.enqueue()  # allocates the pinned staging buffers, which a capture cannot
        self.device.sync()
        self.graph = self.device.capture(self.enqueue)
        self.device.launch(self.graph)
        self.device.sync()
        self.parity = fixture_parity(self.bound["actions"].host()[0], reference,
                                     "FP32 stock FAR normalized 16x7 action chunk, observation 0")

    def enqueue(self):
        self.device.upload_staged(self.bound["frames"])
        for stage in STAGES:
            self.device.enqueue(stage, self.bound)
        self.device.download(self.bound["actions"])

    def infer(self, obs):
        start = time.perf_counter()
        self.bound["frames"].host()[...] = obs.images
        prepared = time.perf_counter()
        self.device.launch(self.graph)
        self.device.sync()
        normalized = self.bound["actions"].host()[0].astype(np.float32)
        if obs.index in self.references["fp32"] and obs.index not in self.ring_parity:
            self.ring_parity[obs.index] = ring_row(normalized, self.references["fp32"][obs.index],
                                                   bf16=self.references["bf16"][obs.index])
        return InferResult(
            normalized * self.std + self.mean,
            {"total": (time.perf_counter() - start) * 1000, "preprocess": (prepared - start) * 1000},
        )

    def meta(self):
        return {
            "chunk_size": 16,
            "cameras": 2,
            "task_id": self.task_id,
            "fixture_parity": self.parity,
            "ring_parity": self.ring_parity,
        }

    def close(self):
        if hasattr(self, "graph"):
            self.device.destroy_graph(self.graph)


if __name__ == "__main__":
    main(FARProbe, SyntheticObs(task="FAR task 0", chunk_size=50, state_dim=32, n_views=2, h=256, w=256),
         STAGES, __doc__)
