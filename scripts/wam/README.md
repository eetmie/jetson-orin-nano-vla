# World-action models

Each model is exported on a CUDA host with its own scripts here, then benchmarked on the Jetson with the same `./run.sh` as the VLAs:

```sh
python3 "$WAM/seal.py" full far-libero     # on the host, last: names the model, checksums every file
./run.sh full                              # on the Jetson: builds the engines once, then benchmarks
```

`run.sh` builds the engines with the same builder, cache and memory guard as the VLAs (optimization level 3, a 256 MiB workspace), checks the bundle against its `MANIFEST.sha256`, and writes the result JSON with the same layout. Models: `lawam-libero`, `far-libero`, `lewam-robotwin`, `lightwam-libero`, `cosmos3-edge-libero` (`python -m bench models`). Each has a `benchmark.py` here, built on `probe.py`.

The benchmarks use two synthetic cameras and the fixed instruction “Pick up the cube.” (FAR: LIBERO task 0; LeWAM: three cameras and RoboTwin task 0; Light-WAM: a LIBERO-Goal instruction from its text cache). From the repository root, set `export PYTHONPATH="$PWD:$PYTHONPATH"`, `REPO="$PWD"` and `WAM="$PWD/scripts/wam"` on each machine. Export in a separate working directory per model with the checkpoint snapshot in `ckpt/`, using the venv from `export/setup.sh wam` (LeRobot 0.7.1, `export/.venv-wam`). The manifests alongside the scripts pin the checkpoint revision, the LeRobot version and the exported files. Parity is measured against the stock policy run in FP32, with the same noise, and must reach cosine 0.9999, with no action value off by more than 1 % of the reference chunk's range: the same rule as the VLA bundles (`bench/parity.py`). As with the VLAs, parity is recorded, not enforced: when the fixture (ring observation 0) misses the gate, the benchmark still runs, the result's `fixture_parity.status` says FAIL and `run.sh` exits with status 1. `ring_parity` has the same check for every ring observation. LeWAM misses it on half the ring; see [its section](#lewam-robotwin-i-jepa-h).

## Cosmos3-Edge LIBERO

On a CUDA host, generate the portable bundle and the stock FP32/BF16 reference chunks, then seal it. Copy `pack/` to the Jetson and run `./run.sh pack`.

```sh
python "$WAM/cosmos3_edge/fixtures.py"
python "$WAM/cosmos3_edge/export_full.py"
python "$WAM/cosmos3_edge/reference.py"
python "$WAM/seal.py" pack cosmos3-edge-libero
```

## LaWAM LIBERO

On the export host, export FP32 graphs: the front end, the native DINO encoder and the 8-token flow sampler. Then generate the reference fixtures. The stock policy runs its VLM in BF16, which drifts as far as cos 0.9997 from FP32, so the engines run FP16 and are held to the FP32 reference.

```sh
python "$WAM/lawam/export_front.py" --fp32
python "$WAM/lawam/dino_native.py" --fp32
python "$WAM/lawam/export_sampler_full.py"
for attention in eager sdpa fp32; do python "$WAM/lawam/extra_refs.py" --attention $attention; done
cp front32/vis*.onnx front32/lang*.onnx front32/latent.onnx front32/input.npz full/
cp dino-fp32.onnx full/dino.onnx
```

Convert them to mixed FP16 (norms, softmax and the front end's residual stream stay FP32), and make every FP16 matrix multiply (MatMul or Gemm) accumulate in FP32. Run this from `export/`.

```sh
FRONT="vis0.onnx vis1.onnx vis2.onnx vis3.onnx lang0.onnx lang1.onnx lang2.onnx lang3.onnx dino.onnx latent.onnx"
FLOW="kv.onnx g0.onnx g1.onnx g2.onnx g3.onnx"
cd "$REPO/export"
.venv-wam/bin/python -m vla_common.fp16_mixed --bundle "$OLDPWD/full" --graphs $FRONT --fp32-residual
.venv-wam/bin/python -m vla_common.fp16_mixed --bundle "$OLDPWD/full" --graphs $FLOW --half-io '.*'
.venv-wam/bin/python -m vla_common.fp32_accumulate --bundle "$OLDPWD/full" --graphs $FRONT $FLOW
```

Seal it, copy `full/` to the Jetson and run `./run.sh full`.

```sh
python "$WAM/seal.py" "$OLDPWD/full" lawam-libero
```

## FAR LIBERO (I-JEPA-H)

FAR ([A Simple World Action Model](https://github.com/adobe-research/ASimpleWAM), Adobe Research License, noncommercial; the I-JEPA encoder is CC BY-NC) predicts a 16-step chunk in one pass, conditioned on a LIBERO task id rather than text. It needs a clone of ASimpleWAM; its stock code runs in `.venv-wam`. Download `haodongli/FAR` `LIBERO/I-JEPA-H.pt` to `ckpt/far/` and `facebook/ijepa_vith14_22k` to `ckpt/encoders/I-JEPA-H/`, then export the FP32 graphs and references. The stock policy runs in BF16, which drifts to cos 0.99990 from FP32.

```sh
FAR_SRC=path/to/ASimpleWAM/FAR python "$WAM/far/export.py"
cd "$REPO/export"
G="enc0.onnx enc1.onnx enc2.onnx enc3.onnx head.onnx"
.venv-wam/bin/python -m vla_common.fp16_mixed --bundle "$OLDPWD/full" --graphs $G --fp32-residual
.venv-wam/bin/python -m vla_common.fp32_accumulate --bundle "$OLDPWD/full" --graphs $G
python "$WAM/seal.py" "$OLDPWD/full" far-libero
```

Copy `full/` to the Jetson and run `./run.sh full`.

## LeWAM RoboTwin (I-JEPA-H)

[LeWAM](https://github.com/XuejiFang/LeWAM) flow-matches a 32-step, 14-dim RoboTwin 2.0 chunk in 10 Euler steps from three 240×320 cameras and a task id (here `adjust_bottle`, id 0). The repository has no license file; its model card licenses only the bundled I-JEPA encoder (CC BY-NC). It needs a clone of LeWAM; its stock code runs in `.venv-wam`. Download `XuejiFang/LeWAM` to `ckpt/lewam/` (its `vision_encoder/model.safetensors` is the `facebook/ijepa_vith14_22k` file FAR uses), then export the FP32 graphs and references. The K/V cache passes between the engines in FP16.

```sh
LEWAM_SRC=path/to/LeWAM python "$WAM/lewam/export.py"
cd "$REPO/export"
ENC="enc0.onnx enc1.onnx enc2.onnx enc3.onnx"
.venv-wam/bin/python -m vla_common.fp16_mixed --bundle "$OLDPWD/full" --graphs $ENC --fp32-residual
.venv-wam/bin/python -m vla_common.fp16_mixed --bundle "$OLDPWD/full" --graphs kv.onnx step.onnx --fp32-residual --half-io '[kv]\d+'
.venv-wam/bin/python -m vla_common.fp32_accumulate --bundle "$OLDPWD/full" --graphs $ENC kv.onnx step.onnx
python "$WAM/seal.py" "$OLDPWD/full" lewam-robotwin
```

Copy `full/` to the Jetson and run `./run.sh full`. It exits with status 1: the fixture misses the gate.

LeWAM is sensitive to precision on the synthetic ring: the stock BF16 policy drifts to cosine 0.93 from FP32 on one observation. The engines keep cosine ≥ 0.99956 but miss the gate on 9 of 16 observations, the fixture included, with action values off by up to 4.3 % of the chunk's range. Most of that error comes from the FP16 encoder: its state tokens reach only cosine 0.9997 (FP16 autocast in PyTorch: 0.99986). An FP32 encoder, built with `trtexec --noTF32` because TF32 rounds like FP16, raises every cosine to ≥ 0.99994, but two observations still miss the range check (1.25 and 1.47 %, from the FP16 K/V and step graphs). It also runs at 335 ms instead of 148 ms and needs 4.6 GB, so it is not the default.

## Light-WAM LIBERO-Goal (Wan2.1)

[Light-WAM](https://github.com/L1ziang/Light-WAM) (code MIT, Wan2.1 Apache 2.0; the checkpoint repo states no license) reads the adapters at layers 8, 16 and 24 of a LoRA-tuned Wan2.1-T2V-1.3B DiT, run once on the first-frame latent of two 256×256 cameras, the robot state and the instruction's cached T5 tokens. An MLP head turns them into a 32×7 chunk in one pass. It needs a clone of Light-WAM; its stock code runs in `.venv-wam`. Download `l1ziang/lightwam-checkpoints` (`config.yaml`, `lightwam_libero_goal/`) to `ckpt/lightwam/`, `Wan2.1_VAE.pth` from `Wan-AI/Wan2.1-T2V-1.3B` to `ckpt/Wan-AI/Wan2.1-T2V-1.3B/`, and extract `text_embeds_cache/libero.tar` from the `l1ziang/lightwam-offline-cache` dataset to `cache/text/`. Then export the FP32 graphs and references.

```sh
LIGHTWAM_SRC=path/to/Light-WAM python "$WAM/lightwam/export.py"
cd "$REPO/export"
G="vae.onnx dit0.onnx dit1.onnx dit2.onnx dit3.onnx dit4.onnx head.onnx"
.venv-wam/bin/python -m vla_common.fp16_mixed --bundle "$OLDPWD/full" --graphs $G --fp32-residual
.venv-wam/bin/python -m vla_common.fp32_accumulate --bundle "$OLDPWD/full" --graphs $G
python "$WAM/seal.py" "$OLDPWD/full" lightwam-libero
```

Copy `full/` to the Jetson and run `./run.sh full`.
