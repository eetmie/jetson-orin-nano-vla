# Vendored code

Parts of this repository are copied from upstream projects so the benchmark stands
alone and the measured code stays pinned beside its result. The source and commit are
recorded in the first lines of each file; this page is the index and the re-sync
procedure. Files marked `# Written for this repo (not vendored).` are repo-owned.

## What is vendored, and from where

### `vla-onnx` — the author's fine-tuning pipeline

| file | upstream path | commit |
|---|---|---|
| `export/smolvla/export_split_onnx.py` | `vla-onnx/smolvla/export_split_onnx.py` (robot-specific comments trimmed) | `54be8cd` |
| `export/smolvla/export_valid_onnx.py` | `vla-onnx/smolvla/export_valid_onnx.py` | `54be8cd` |
| `export/xvla/export_split_onnx.py` | `vla-onnx/xvla/export_split_onnx.py` (robot-specific comments trimmed) | `3f7793d` |
| `export/xvla/bundle_contract.py` | `vla-onnx/xvla/bundle_contract.py` | `3f7793d` |
| `export/evo1/export_split_onnx.py` | `vla-onnx/evo1/export_split_onnx.py` | `268c686` |
| `export/evo1/reference.py` | `vla-onnx/evo1/emit_reference.py` | `268c686` |
| `export/vla_common/bundle/__init__.py` | `vla-onnx/common/vla_common/bundle/__init__.py` | `3f7793d` |
| `export/vla_common/bundle/manifest.py` | `vla-onnx/common/vla_common/bundle/manifest.py` | `3f7793d` |
| `export/vla_common/bundle/provenance.py` | `vla-onnx/common/vla_common/bundle/provenance.py` | `3f7793d` |
| `export/vla_common/bundle/validate.py` | `vla-onnx/common/vla_common/bundle/validate.py` | `3f7793d` |
| `export/vla_common/fp16_weights.py` | `vla-onnx/common/vla_common/fp16_weights.py` | `3f7793d` |

### `spark-projects` @ `9e367cd` — `vla-onnx/groot/`

| file | upstream path |
|---|---|
| `bench/vendor/trt_runtime.py` | `vla-onnx/groot/trt_runtime.py` (was in `groot_trt.py`) |
| `bench/vendor/groot_trt.py` | `vla-onnx/groot/pipeline.py` |
| `export/groot/export_split_onnx.py` | `vla-onnx/groot/export_split_onnx.py` |
| `export/groot/groot_split.py` | `vla-onnx/groot/groot_split.py` |
| `export/groot/reference.py` | `vla-onnx/groot/reference.py` |

### `spark-projects` @ `c73dea0` — `vla-onnx/groot/` (GR00T N1.7)

| file | upstream path |
|---|---|
| `bench/vendor/groot17_trt.py` | `vla-onnx/groot/pipeline17.py` |
| `export/groot/export_split_onnx17.py` | `vla-onnx/groot/export_split_onnx17.py` |
| `export/groot/groot17_split.py` | `vla-onnx/groot/groot17_split.py` |
| `export/groot/reference17.py` | `vla-onnx/groot/reference17.py` |

### π0.5 Orin Nano prototype (`spark-projects`, `pi05-spark-inference/prototype/`)

| file | upstream path |
|---|---|
| `export/pi05/export_utils.py` | `pi05_fp16_full_20261010/export_utils.py` |
| `export/pi05/prepare_full.py` | `pi05_fp16_full_20261010/prepare_full.py` |
| `export/pi05/prepare_compact.py` | `pi05_fp16_compact_20261010/prepare_compact.py` |
| `export/pi05/prepare_blocks.py` | `orin_initial_20261010_001/prepare_blocks.py` |
| `export/pi05/prepare_conditioning.py` | `orin_initial_20261010_001/prepare_conditioning.py` |
| `bench/vendor/pi05_trt.py` | ported from `pi05_fp16_full_20261010` (`build_template.py`, `refit_pilot.py`, `run_full.py`) |

### Other

| file | source | note |
|---|---|---|
| `bench/vendor/smolvla_split.py` | vendored split-engine SmolVLA runtime | only local change: the prebuild subprocess imports `bench.vendor.smolvla_split` instead of `lerobot_vla.smolvla_split` (two lines in `prebuild_engines`); re-sync by copying the file again and re-applying that change |
| `bench/aot/smolvla/aot_kernel.py` | adapted from [triton-kernel-lab](https://github.com/JeremyGracey-AI/triton-kernel-lab) row softmax (MIT) | keep `bench/aot/smolvla/vendor/LICENSE.triton-kernel-lab` |

Repo-owned (not vendored) files say so in their header, e.g. `bench/vendor/trt_device.py`,
`bench/vendor/vla_device.py`, `bench/vendor/imaging.py`, `bench/aot/<family>/plugin.py`
and the `export/vla_common/` graph passes (`fp16_mixed.py`, `fp32_accumulate.py`,
`boundary_report.py`, `half_boundary.py`).

## Re-syncing a vendored file

1. Find all vendored files: `grep -rn -m1 "VENDORED\|Vendored" --include='*.py' bench export`.
2. Note the source path and commit in the file header, and check the file's own comments
   for local modifications to re-apply after copying (for example the import rename in
   `smolvla_split.py` or the trimmed robot-specific comments in the exporters).
3. Copy the upstream file over, keep the header line, re-apply the listed local changes.
4. Update the commit ID in the header and in this table in the same change.
5. Run the tests on a host with numpy: `python3 -m unittest discover -s tests -t .`
   (OpenCV is also present; TensorRT/board checks need the Jetson).

Vendored files are pinned rather than imported on purpose: a benchmark result names the
exact code that produced it, and changing a runtime line means benchmarking something
other than what ran on the board.
