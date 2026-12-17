# jetson-orin-nano-vla

A collection of vision-language-action (VLA) models on an **8 GB Jetson Orin Nano Super**, running on
TensorRT with ahead-of-time compiled Triton kernels. Export a checkpoint on your PC as a split ONNX bundle,
copy the bundle to the Jetson and run the model.

This repo is for benchmarking only. It measures how fast the models run on the board, and it does not provide the code to drive a robot with them. Use this as a base for your own projects.


## Vision-language-action models

| model | checkpoint | cameras | p50 | rate | RAM in use |
|---|---|---:|---:|---:|---:|
| [SmolVLA 450M](results/smolvla-base.json) | [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) | 2 | 107.55 ms | 9.30 Hz | 1.78 GB |
| [EVO1 775M LIBERO](results/evo1-libero.json) | [`zuoxingdong/evo1_libero`](https://huggingface.co/zuoxingdong/evo1_libero) | 2 | 332.77 ms | 3.00 Hz | 2.76 GB |
| [X-VLA 0.9B](results/xvla-base.json) | [`lerobot/xvla-base`](https://huggingface.co/lerobot/xvla-base) | 3 | 342.59 ms | 2.92 Hz | 3.04 GB |
| [GR00T N1.7 3B](results/groot-n17-base.json) | [`nvidia/GR00T-N1.7-3B`](https://huggingface.co/nvidia/GR00T-N1.7-3B) | 3 (×2 frames) | 273.70 ms | 3.66 Hz | 5.78 GB |
| [GR00T N1.6 3B](results/groot-n16-base.json) | [`nvidia/GR00T-N1.6-3B`](https://huggingface.co/nvidia/GR00T-N1.6-3B) | 3 | 273.19 ms | 3.66 Hz | 5.33 GB |
| [π0.5 LIBERO 3.3B](results/pi05-libero.json) | [openpi](https://github.com/Physical-Intelligence/openpi) `pi05_libero` | 2 | 438.47 ms | 2.28 Hz | 6.39 GB |
| [π0.5 base 3.3B](results/pi05-base.json) | [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base) | 3 | 643.39 ms | 1.55 Hz | 6.18 GB |

JetPack 7.2.1, MAXN_SUPER with pinned clocks, desktop running (though headless recommended!). 300-second runs,
synthetic observations with default denoising steps and views. RAM is whole-board usage during inference. Every run first checks its actions against the stock
policy's output stored in the bundle. Cosine ≥ 0.99999 on all runs.

Exported models are generally mostly FP16 because that's what Orin Nano supports, some smaller bits stay FP32 (or BF16) for accuracy.

**Custom checkpoint support is experimental.** ~20 Fine-tunes from the Hugging Face Hub
passed stock-policy parity and 30-second runs on the Orin Nano. Triton patches are sadly only available for the base ones at the moment, though single-view SmolVLA still ran at almost 12hz. Pretty cool, and there's still room for improvement!

## World-action models

Mostly untested, experimental. See the [WAM notes](scripts/wam/README.md). Parity is the fixture chunk against the
stock FP32 policy (cosine 0.9999, every action within 1 % of range).

| model | checkpoint | cameras | p50 | rate | RAM in use | note |
|---|---|---:|---:|---:|---:|---|
| [LaWAM LIBERO](results/lawam-libero-poc.json) | [`jialei02/lawam-libero-sft-lerobot`](https://huggingface.co/jialei02/lawam-libero-sft-lerobot) | 2 | 179.60 ms | 5.57 Hz | 4.28 GB |
| [FAR LIBERO](results/far-libero-poc.json) | [`haodongli/FAR`](https://huggingface.co/haodongli/FAR) I-JEPA-H | 2 | 76.06 ms | 13.12 Hz | 2.80 GB |
| [LeWAM RoboTwin](results/lewam-robotwin-poc.json) | [`XuejiFang/LeWAM`](https://huggingface.co/XuejiFang/LeWAM) | 3 | 152.28 ms | 6.57 Hz | 3.23 GB | parity 3.0 % of range |
| [Light-WAM LIBERO-Goal](results/lightwam-libero-poc.json) | [`l1ziang/lightwam-checkpoints`](https://huggingface.co/l1ziang/lightwam-checkpoints) Wan2.1 | 2 | 301.26 ms | 3.32 Hz | 3.92 GB |
| [Cosmos3-Edge LIBERO](results/cosmos3-edge-libero-poc.json) | [`lerobot/Cosmos3-Edge-Policy-LIBERO`](https://huggingface.co/lerobot/Cosmos3-Edge-Policy-LIBERO) | 2 | 3246.74 ms | 0.31 Hz | 4.00 GB |

## Use

Both machines need [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh`

Most of the models are too big to build as a single "monolithic" TensorRT engine on 8 GB, so here the export splits each policy into several ONNX graphs (vision, language, denoise, ...). The Jetson builds them into engines one piece at a time. At run time `bench/backends/` and `bench/vendor/vla_device.py` (on the model-agnostic `trt_runtime.py` and `trt_device.py`) chain the engines together on the GPU and replay the chain as one CUDA graph. The export itself runs on a PC because it needs the whole FP32 policy in memory, though I have not tested to export directly on the Jetson. Might work with small mods, but will prob take a long time haha.

**1. Export** on your PC (Linux, enough RAM for the FP32 policy):

```bash
git clone https://github.com/eetmie/jetson-orin-nano-vla && cd jetson-orin-nano-vla
./export.sh https://huggingface.co/your-name/your-model
./export.sh path/to/checkpoints/020000/pretrained_model --out bundles/my-model
./export.sh path/to/pretrained_model --inspect   # metadata only; no weights loaded
./export.sh smolvla                              # pinned base checkpoint -> bundles/smolvla
```

Models: `smolvla`, `xvla`, `evo1`, `groot-n16`, `groot-n17`, `pi05-base`, `pi05-libero`.
Checkpoint URLs, Hub IDs and local paths automatically select the corresponding model. The host PC discovers the cameras, state/action dimensions and chunk
length, Jetson reads those settings from the exported bundle. Custom OpenPI policies
need their training configuration and observation mapping: [instructions](export/README.md#openpi-checkpoints).
The first export of each model sets up its environment and downloads the checkpoint.
`pi05-libero` needs Docker with the NVIDIA container toolkit. GR00T N1.7 and π0.5 base use
gated tokenizers: accept their terms on Hugging Face and `hf auth login` first.
More options: [export/README.md](export/README.md).

**2. Copy** the bundle folder to the Jetson.

**3. Run** on the Jetson:

```bash
git clone https://github.com/eetmie/jetson-orin-nano-vla && cd jetson-orin-nano-vla
./run.sh ~/smolvla
```

The same command runs the experimental world-action-model bundles from [scripts/wam](scripts/wam/README.md).
The first run builds the engines for that bundle (5-15 minutes) and caches them; later
runs start in seconds. A build stops if the board passes 7.5 GB in use, before it can
freeze. For numbers comparable to the table, run `./tune-board.sh` first: it sets MAXN_SUPER,
makes sure the GPU really got it, and pins the clocks.

`./tune-board.sh --experimental-l2` is a faster (~5-15%), unofficial mode. Details, and board quirks worth knowing before comparing numbers:
[docs/board.md](docs/board.md).


| `run.sh` option | |
|---|---|
| `--duration-s N` | benchmark length, default 300 |
| `--baseline` | plain TensorRT engines, without the Triton kernels |
| `--rebuild` | discard this bundle's cached engines |
| `--model M` | for a bundle that does not say which model it is (`python -m bench models`) |

Each run writes one JSON with the latency distribution and per-stage timings, RAM,
CPU/GPU load, power per rail, temperatures, the clocks the board actually ran at,
throttle events, parity against the stock policy, and package versions.
Parity is measured, not enforced: if the fixture misses the gate (cosine 0.9999, every
action within 1 % of the chunk's range; the same rule for every model, `bench/parity.py`), the benchmark still runs, its result says FAIL,
and `run.sh` warns and exits with status 1.
Custom shapes use compatible AOT kernels when available and otherwise select native
TensorRT automatically. The result records the custom checkpoint and its dimensions.

Note that cached models take quite bit of space once you start collecting them!

## Layout

```
export.sh, export/   PC: checkpoint -> ONNX bundle with the stock policy's reference actions
run.sh, bench/       Jetson: TensorRT runtimes per model, bench/aot/ Triton kernels, the benchmark
tools/               PC-side helpers that are not part of a run (e.g. extract_frames.py)
results/             the runs behind the table
docs/                board notes, the optimisation ledger, vendored provenance
```

`python -m bench report results` prints a table of the saved runs; `--reference LABEL` adds a
pairwise parity comparison against that run. `tools/extract_frames.py` builds a `frames/`
directory for `bench trt-split --obs frames:DIR`.

How the speed was found, and what did not work: [docs/optimization.md](docs/optimization.md). There is still plenty to tune, good enough for my use!
INT8 is measured but not used yet (up to ~40 % faster, accuracy not there): [docs/int8.md](docs/int8.md).
Vendored code, pinned commits and how to re-sync: [docs/vendored.md](docs/vendored.md).

## Thanks

To the teams behind [LeRobot and SmolVLA](https://github.com/huggingface/lerobot),
[X-VLA](https://thu-air-dream.github.io/X-VLA/), [EVO-1](https://github.com/MINT-SJTU/Evo-1),
[NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) and
[openpi](https://github.com/Physical-Intelligence/openpi) for sharing their models and code;
to [FlashRT](https://github.com/flashrt-project/FlashRT) for optimization ideas; and to
Jeremy Gracey's [triton-kernel-lab](https://github.com/JeremyGracey-AI/triton-kernel-lab)
for the Orin Nano softmax the SmolVLA kernel started from.

## License

Code: Apache-2.0 (see `LICENSE`); `bench/aot/smolvla/vendor/LICENSE.triton-kernel-lab` (MIT) covers the adapted kernel. Weights and exported bundles keep their upstream licenses (GR00T N1.6: NVIDIA
One-Way Noncommercial License; N1.7: NVIDIA License with a non-commercial use limitation).
