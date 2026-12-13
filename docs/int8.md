# INT8: measured, not done

INT8 is the largest speedup left on the Orin Nano, and nothing in the repo uses it yet.
These are the measurements so far, for whoever picks it up. Measured on 2026-12-12
(JetPack 7.2.1, TensorRT 10.16, MAXN_SUPER) on LaWAM's split graphs.

## Speed

`trtexec --int8` alone does nothing in TensorRT 10 ("Calibrator is not being used"): INT8
needs explicit QuantizeLinear/DequantizeLinear (Q/DQ) nodes in the ONNX graph. W8A8 with
per-channel weight scales and per-tensor activation scales, built weakly typed with
`--fp16 --int8`, `trtexec` GPU compute median per graph:

| graph (LaWAM) | FP16 | W8A8 | |
|---|---:|---:|---:|
| vision blocks (vis0, vis1) | 10.5 ms | 6.5–6.6 ms | −37 % |
| language layers (lang1, lang2) | 10.3 ms | 6.6 ms | −36 % |
| 8-token action expert (g0) | 1.4 ms | 1.0 ms | −28 % |

Engines are also half the size. Graphs where the calibration kept outlier MatMuls in FP16
gain less (vis3: 10.4 → 8.6 ms with 5 of 24 kept).

Ceiling if every MatMul of a policy ran W8A8, from each model's per-stage timings and an
earlier probe with placeholder scales (−46 % vision, −41 % language, −28 % action
expert; the calibrated graphs above reach −37 %). It also assumes INT8 versions of the
Triton kernels, so treat it as an upper bound:

| model | p50 now | INT8 ceiling |
|---|---:|---:|
| SmolVLA | 108 ms | ~66 ms |
| EVO1 LIBERO | 333 ms | ~203 ms |
| X-VLA | 343 ms | ~230 ms |
| GR00T N1.6/N1.7 | 273 ms | ~169 ms |
| π0.5 LIBERO / base | 438 / 643 ms | ~272 / ~392 ms |
| LaWAM | 176 ms | ~110 ms |

## Why it is not on: accuracy

LaWAM, worst of the fixture and 16 synthetic observations against the stock policy in
FP32. Activation scales are amax over 32 calibration observations of another seed;
MatMuls whose activation amax exceeds 128 stayed FP16.

| front end (rest of the policy unchanged) | p50 | worst cosine | worst relative L2 |
|---|---:|---:|---:|
| mixed FP16, as published | 166.9 ms | 0.999976 | 0.7 % |
| vision W8A8 | 152.4 ms | 0.931 | 43 % |
| vision + language W8A8 | 135.6 ms | 0.50 | 90 % |
| plain FP16 (weakly typed, no FP32 residual or norms) | 163.9 ms | 0.65 | 84 % |
| vision plain FP16, language mixed FP16 | 165.5 ms | 0.999976 | 0.7 % |

So the vision tower tolerates plain FP16 but not per-tensor W8A8, and the language model
needs its FP32 residual stream and norms even before any INT8. Both are far outside the
parity gate (cosine 0.9999, every action within 1 % of range).

## What to try next

- Put the Q/DQ nodes into the mixed FP16, strongly typed graph (`vla_common.fp16_mixed`
  output) instead of a weakly typed FP32 graph, so residuals, norms and softmax stay
  FP32. `vla_common.fp32_accumulate`'s Cast → MatMul → Cast pattern hides the MatMul from
  INT8 fusion, so quantized MatMuls need their own path.
- Handle activation outliers rather than skipping them: SmoothQuant-style scale
  migration into the weights, per-token activation scales, or percentile calibration.
- Quantize the MLPs first (most of the FLOPs), keeping attention projections in FP16.
- Score each step with the fixture plus ring parity, not latency alone.
