# ─────────────────────────────────────────────────────────────────────────────
# Written for this repo (not vendored). Device-resident execution on top of trt_runtime's
# Engines: the same engines, contexts and shared scratch, without the host round trip.
# Model-agnostic; the VLA chains built on it are in vla_device.py.
# ─────────────────────────────────────────────────────────────────────────────
"""Device-resident engine chains, optionally replayed as one CUDA graph.

`Engines.run` uploads every input, downloads every output and synchronizes after each
engine. A chain here binds each producer's output buffer straight to its consumer's
input, keeps everything on one stream, uploads the observation once through pinned
staging, and downloads the action chunk once at the end. With `graph=True` the whole
enqueue sequence is captured once and replayed per inference.

Stage times come from CUDA events on the stream, not from the host clock: with nothing
synchronizing in between, host time measures enqueue, not execution.
"""

from __future__ import annotations

import ctypes

import numpy as np

from .trt_runtime import _ck, _cuda, _malloc

_H2D, _D2H, _D2D = 1, 2, 3
_CAPTURE_THREAD_LOCAL = 1


class DevBuf:
    """A device tensor: pointer, shape and dtype, plus a pinned host mirror on demand."""

    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(int(x) for x in shape), np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize
        self.ptr = _malloc(self.nbytes)
        self._host = None

    @classmethod
    def view(cls, base: "DevBuf", offset_bytes: int, shape) -> "DevBuf":
        """A non-owning window into `base` (e.g. one camera's tokens)."""
        v = cls.__new__(cls)
        v.shape, v.dtype = tuple(int(x) for x in shape), base.dtype
        v.nbytes = int(np.prod(v.shape)) * v.dtype.itemsize
        if offset_bytes + v.nbytes > base.nbytes:
            raise ValueError("view runs past its buffer")
        v.ptr, v._host = base.ptr + offset_bytes, None
        return v

    def host(self) -> np.ndarray:
        """Pinned host array of the same shape (allocated once): a fixed address the
        copy engine can DMA from and that a captured graph may reference."""
        if self._host is None:
            p = ctypes.c_void_p()
            _ck(_cuda().cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(max(self.nbytes, 1)),
                                      ctypes.c_uint(0)), "cudaHostAlloc")
            raw = (ctypes.c_byte * self.nbytes).from_address(p.value)
            self._host = np.frombuffer(raw, self.dtype).reshape(self.shape)
        return self._host


class Device:
    """Enqueue-only helpers over an Engines instance (its contexts, scratch and stream)."""

    def __init__(self, engines):
        self.e = engines
        self.trt = engines.trt
        self.stream = engines.stream
        self.cu = _cuda()
        self.capturing = False

    # -- buffers --------------------------------------------------------------
    def spec(self, name: str) -> dict:
        """{tensor: (shape, dtype, is_input)} of one engine."""
        trt = self.trt
        return {n: (shape, dt, mode == trt.TensorIOMode.INPUT)
                for n, mode, shape, dt, _key in self.e.io[name]}

    def outputs(self, name: str) -> dict[str, DevBuf]:
        return {n: DevBuf(shape, dt) for n, (shape, dt, is_in) in self.spec(name).items()
                if not is_in}

    def buf_for(self, name: str, tensor: str) -> DevBuf:
        shape, dt, _ = self.spec(name)[tensor]
        return DevBuf(shape, dt)

    def chain_outputs(self, links: list[tuple[str, str]]) -> list[dict[str, DevBuf]]:
        """Output buffers for a chain where each (engine, tensor) output is read only by
        the next engine: two buffers per shape, used alternately, instead of one per
        engine. Other outputs get their own buffers."""
        pools: dict[tuple, list[DevBuf]] = {}
        turn: dict[tuple, int] = {}
        out = []
        for name, chained in links:
            bufs = {}
            for n, (shape, dt, is_in) in self.spec(name).items():
                if is_in:
                    continue
                if n != chained:
                    bufs[n] = DevBuf(shape, dt)
                    continue
                key = (tuple(shape), np.dtype(dt).str)
                if key not in pools:
                    pools[key] = [DevBuf(shape, dt), DevBuf(shape, dt)]
                pool = pools[key]
                i = turn.get(key, 0)
                bufs[n], turn[key] = pool[i % 2], i + 1
            out.append(bufs)
        return out

    # -- one-time writes (load time; no pinned mirror kept) ------------------------
    def set_once(self, dst: DevBuf, arr: np.ndarray) -> None:
        """Synchronous copy from pageable memory, for constants written once at load:
        unlike upload(), it leaves no pinned host buffer behind."""
        x = np.ascontiguousarray(np.asarray(arr, dtype=dst.dtype).reshape(dst.shape))
        _ck(self.cu.cudaStreamSynchronize(self.stream), "sync")
        _ck(self.cu.cudaMemcpy(ctypes.c_void_p(dst.ptr), ctypes.c_void_p(x.ctypes.data),
                               ctypes.c_size_t(dst.nbytes), _H2D), "H2D once")

    def zero_once(self, dst: DevBuf) -> None:
        _ck(self.cu.cudaStreamSynchronize(self.stream), "sync")
        _ck(self.cu.cudaMemset(ctypes.c_void_p(dst.ptr), 0, ctypes.c_size_t(dst.nbytes)),
            "cudaMemset")

    # -- stream work ------------------------------------------------------------
    def upload(self, dst: DevBuf, arr: np.ndarray) -> None:
        h = dst.host()
        h[...] = np.asarray(arr, dtype=dst.dtype).reshape(dst.shape)
        self.upload_staged(dst)

    def upload_staged(self, dst: DevBuf) -> None:
        _ck(self.cu.cudaMemcpyAsync(ctypes.c_void_p(dst.ptr),
                                    ctypes.c_void_p(dst.host().ctypes.data),
                                    ctypes.c_size_t(dst.nbytes), _H2D, self.stream), "H2D")

    def download(self, src: DevBuf) -> None:
        _ck(self.cu.cudaMemcpyAsync(ctypes.c_void_p(src.host().ctypes.data),
                                    ctypes.c_void_p(src.ptr),
                                    ctypes.c_size_t(src.nbytes), _D2H, self.stream), "D2H")

    def d2d(self, dst: DevBuf, src: DevBuf, nbytes: int, dst_off: int = 0,
            src_off: int = 0) -> None:
        _ck(self.cu.cudaMemcpyAsync(ctypes.c_void_p(dst.ptr + dst_off),
                                    ctypes.c_void_p(src.ptr + src_off),
                                    ctypes.c_size_t(nbytes), _D2D, self.stream), "D2D")

    def copy2d(self, dst: DevBuf, dpitch: int, src: DevBuf, spitch: int, width: int,
               height: int, dst_off: int = 0, src_off: int = 0) -> None:
        """Strided device copy: `height` rows of `width` bytes (e.g. one half of a concat)."""
        _ck(self.cu.cudaMemcpy2DAsync(ctypes.c_void_p(dst.ptr + dst_off), ctypes.c_size_t(dpitch),
                                      ctypes.c_void_p(src.ptr + src_off), ctypes.c_size_t(spitch),
                                      ctypes.c_size_t(width), ctypes.c_size_t(height), _D2D,
                                      self.stream), "D2D 2D")

    def enqueue(self, name: str, bind: dict[str, DevBuf]) -> None:
        """Run one engine on the stream with these buffers; no synchronization."""
        ctx = self.e.contexts[name]
        for n in self.spec(name):
            ctx.set_tensor_address(n, bind[n].ptr)
        if not ctx.execute_async_v3(self.stream.value):
            raise RuntimeError(f"{name}: enqueue failed")

    def sync(self) -> None:
        _ck(self.cu.cudaStreamSynchronize(self.stream), "sync")

    # -- events -----------------------------------------------------------------
    def event(self) -> ctypes.c_void_p:
        ev = ctypes.c_void_p()
        _ck(self.cu.cudaEventCreate(ctypes.byref(ev)), "cudaEventCreate")
        return ev

    def record(self, ev) -> None:
        # External: under stream capture this becomes an event node the graph records on
        # every launch; a plain record would only be a capture-time dependency.
        if self.capturing:
            _ck(self.cu.cudaEventRecordWithFlags(ev, self.stream, ctypes.c_uint(1)),
                "cudaEventRecordWithFlags")
        else:
            _ck(self.cu.cudaEventRecord(ev, self.stream), "cudaEventRecord")

    def elapsed_ms(self, a, b) -> float:
        ms = ctypes.c_float()
        _ck(self.cu.cudaEventElapsedTime(ctypes.byref(ms), a, b), "cudaEventElapsedTime")
        return float(ms.value)

    # -- CUDA graphs ------------------------------------------------------------
    def capture(self, enqueue_fn) -> ctypes.c_void_p:
        """Capture enqueue_fn's stream work into an instantiated graph.

        Every engine must have run once uncaptured first (TensorRT may allocate on its
        first enqueue), and the bound addresses must not change afterwards.
        """
        cu = self.cu
        _ck(cu.cudaStreamBeginCapture(self.stream, ctypes.c_int(_CAPTURE_THREAD_LOCAL)),
            "cudaStreamBeginCapture")
        self.capturing = True
        graph = ctypes.c_void_p()
        try:
            try:
                enqueue_fn()
            finally:
                self.capturing = False
                rc = cu.cudaStreamEndCapture(self.stream, ctypes.byref(graph))
            _ck(rc, "cudaStreamEndCapture")
            gexec = ctypes.c_void_p()
            _ck(cu.cudaGraphInstantiate(ctypes.byref(gexec), graph, ctypes.c_ulonglong(0)),
                "cudaGraphInstantiate")
            return gexec
        finally:
            # The executable owns its graph state after instantiation. Release the
            # source graph on success and on failed enqueue/instantiation alike.
            if graph:
                _ck(cu.cudaGraphDestroy(graph), "cudaGraphDestroy")

    def destroy_graph(self, gexec) -> None:
        """Release an executable that will no longer be launched."""
        if gexec is not None:
            _ck(self.cu.cudaGraphExecDestroy(gexec), "cudaGraphExecDestroy")

    def launch(self, gexec) -> None:
        _ck(self.cu.cudaGraphLaunch(gexec, self.stream), "cudaGraphLaunch")
