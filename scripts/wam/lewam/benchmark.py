"""Benchmark the LeWAM RoboTwin (I-JEPA-H) bundle on a Jetson."""

import time

import numpy as np

from bench.backends.base import Backend, InferResult
from bench.obs import SyntheticObs
from bench.vendor.trt_device import DevBuf
from scripts.wam.probe import fixture_parity, load_device, load_ring, main, ring_row

FRONT = ["enc0", "enc1", "enc2", "enc3", "kv"]
HORIZON, ACTION_DIM, REPLAN = 32, 14, 24


def source():
    return SyntheticObs(task="adjust_bottle", chunk_size=HORIZON, state_dim=ACTION_DIM, n_views=3, h=240, w=320)


class LeWAMProbe(Backend):
    name = "lewam-robotwin-split-poc"
    noise_injected = True

    def __init__(self, bundle, engines):
        self.bundle, self.engines = bundle, engines
        self.parity = {}
        self.ring_parity = {}

    def load(self):
        self.device = load_device(self.bundle, self.engines, FRONT + ["step"])
        self.bound = {"frames": self.device.buf_for("enc0", "frames"), "task": self.device.buf_for("kv", "task")}
        for stage in FRONT:
            self.bound.update(self.device.outputs(stage))
        self.initial = self.device.buf_for("step", "actions")
        self.actions = [self.device.buf_for("step", "next") for _ in range(2)]
        with np.load(self.bundle / "flow.npz") as f:
            self.dts = []
            for dt in f["dt"]:
                buf = DevBuf((1,), np.float32)
                self.device.set_once(buf, dt[None])
                self.dts.append(buf)
        with np.load(self.bundle / "input.npz") as f:
            self.bound["frames"].host()[...] = f["frames"]
            self.initial.host()[...] = f["noise"]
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
        self.parity = fixture_parity(self.actions[1].host()[0], reference,
                                     "FP32 stock LeWAM normalized 32x14 action chunk, observation 0")

    def enqueue(self):
        self.device.upload_staged(self.bound["frames"])
        self.device.upload_staged(self.initial)
        for stage in FRONT:
            self.device.enqueue(stage, self.bound)
        actions = self.initial
        for s, dt in enumerate(self.dts):  # 10 steps: the result lands in self.actions[1]
            out = self.actions[s % 2]
            self.device.enqueue("step", {**self.bound, "actions": actions, "m": self.bound[f"m{s}"], "dt": dt, "next": out})
            actions = out
        self.device.download(actions)

    def infer(self, obs):
        start = time.perf_counter()
        self.bound["frames"].host()[...] = obs.images
        self.initial.host()[...] = obs.noise[:, :, :ACTION_DIM]
        prepared = time.perf_counter()
        self.device.launch(self.graph)
        self.device.sync()
        normalized = self.actions[1].host()[0].astype(np.float32)
        if obs.index in self.references["fp32"] and obs.index not in self.ring_parity:
            self.ring_parity[obs.index] = ring_row(normalized, self.references["fp32"][obs.index],
                                                   bf16=self.references["bf16"][obs.index])
        return InferResult(
            normalized * self.std + self.mean,
            {"total": (time.perf_counter() - start) * 1000, "preprocess": (prepared - start) * 1000},
        )

    def meta(self):
        return {
            "chunk_size": HORIZON,
            "replan_steps": REPLAN,
            "cameras": 3,
            "flow_steps": len(self.dts),
            "task_id": self.task_id,
            "fixture_parity": self.parity,
            "ring_parity": self.ring_parity,
        }

    def close(self):
        if hasattr(self, "graph"):
            self.device.destroy_graph(self.graph)


if __name__ == "__main__":
    main(LeWAMProbe, source(), FRONT + ["step"], __doc__)
