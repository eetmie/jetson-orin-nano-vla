#!/usr/bin/env python3
r"""Dump frames from a LeRobot dataset for `--obs frames:DIR`.

`bench/obs.py`'s FrameDirObs cycles a sorted directory of `.png`/`.jpg` frames. This
tool fills that directory from a LeRobot dataset so parity runs can use real inputs
instead of the synthetic scene:

    python3 tools/extract_frames.py path/to/lerobot-dataset --out frames/
    python3 tools/extract_frames.py path/to/lerobot-dataset \
        --camera observation.images.top --episode 2 --stride 5 --limit 200 --out frames/

It reads `meta/info.json` to find camera features and supports the LeRobot v2.x layouts:
video features decode `videos/chunk-NNN/<camera>/episode_XXXXXX.mp4` with OpenCV, and
image features decode the episode's parquet column with pyarrow + OpenCV (pyarrow ships
with the export environments; the video layout does not need it). LeRobot v3 packs
several episodes into one video file and is not handled here.

Writes `frame_000000.png`, ... in playback order plus `frames.json` next to them with
the source dataset, camera, episode, stride and per-file source frame indices. The JSON
sidecar is not an image, so FrameDirObs ignores it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def load_info(dataset: Path) -> dict:
    path = dataset / "meta" / "info.json"
    if not path.is_file():
        raise SystemExit(f"{dataset} is not a LeRobot dataset (missing meta/info.json)")
    return json.loads(path.read_text())


def camera_features(info: dict) -> list[tuple[str, dict]]:
    return [(key, feature) for key, feature in (info.get("features") or {}).items()
            if isinstance(feature, dict) and feature.get("dtype") in ("image", "video")]


def choose_camera(info: dict, camera: str | None) -> tuple[str, dict]:
    cameras = camera_features(info)
    if not cameras:
        raise SystemExit("dataset meta/info.json declares no image or video features")
    if camera is None:
        for key, feature in cameras:
            if key.startswith("observation.images."):
                return key, feature
        return cameras[0]
    for key, feature in cameras:
        if key == camera:
            return key, feature
    keys = ", ".join(key for key, _ in cameras)
    raise SystemExit(f"unknown camera {camera!r}; dataset cameras: {keys}")


def _chunks_size(info: dict) -> int:
    return int(info.get("chunks_size") or 1000)


def selected_indices(total: int, start: int, stride: int, limit: int | None) -> list[int]:
    indices = list(range(start, total, stride))
    return indices if limit is None else indices[:limit]


def _prepare_out(out: Path, overwrite: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    existing = [p for p in out.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    if existing and not overwrite:
        raise SystemExit(f"{out} already holds {len(existing)} image frame(s); "
                         "choose an empty directory or pass --overwrite")
    for path in existing:
        path.unlink()


def _write_frame(cv2, out: Path, index: int, image) -> str:
    name = f"frame_{index:06d}.png"
    if not cv2.imwrite(str(out / name), image):
        raise SystemExit(f"could not write {out / name}")
    return name


def _video_path(dataset: Path, info: dict, camera: str, episode: int) -> Path:
    chunk = episode // _chunks_size(info)
    expected = dataset / "videos" / f"chunk-{chunk:03d}" / camera / f"episode_{episode:06d}.mp4"
    if expected.is_file():
        return expected
    matches = sorted((dataset / "videos").glob(f"**/{camera}/episode_{episode:06d}.mp4"))
    if len(matches) == 1:
        return matches[0]
    hint = f"looked for {expected.relative_to(dataset)}"
    v3 = sorted((dataset / "videos").glob(f"{camera}/chunk-*/file-*.mp4"))
    if v3:
        hint += (f"; found LeRobot v3 chunk video {v3[0].relative_to(dataset)}, which packs "
                 "several episodes per file and is not supported here")
    raise SystemExit(f"no video for episode {episode}, camera {camera!r}: {hint}")


def extract_video(dataset: Path, info: dict, camera: str, episode: int,
                  out: Path, start: int, stride: int, limit: int | None) -> dict:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("video features need OpenCV "
                         "(pip install opencv-python-headless)") from exc

    path = _video_path(dataset, info, camera, episode)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"could not open {path}")
    frames = []
    source_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if source_index >= start and (source_index - start) % stride == 0:
            name = _write_frame(cv2, out, len(frames), frame)
            frames.append({"file": name, "source_frame": source_index})
            if limit is not None and len(frames) >= limit:
                break
        source_index += 1
    fps = capture.get(cv2.CAP_PROP_FPS) or info.get("fps") or 30
    capture.release()
    if not frames:
        raise SystemExit(f"{path} produced no frames at start={start} stride={stride}")
    return {"fps": round(float(fps), 3), "frames": frames}


def _decode_image(cv2, cell, dataset: Path):
    if cell is None:
        return None
    if isinstance(cell, dict):
        data = cell.get("bytes")
        if data is not None:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise SystemExit("could not decode image bytes from the parquet column")
            return image
        location = cell.get("path")
    elif isinstance(cell, (str, Path)):
        location = cell
    else:
        raise SystemExit(f"unsupported image cell type: {type(cell).__name__}")
    if not location:
        return None
    path = Path(location)
    if not path.is_absolute():
        path = dataset / path
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"could not read image file {path}")
    return image


def extract_images(dataset: Path, info: dict, camera: str, episode: int,
                   out: Path, start: int, stride: int, limit: int | None) -> dict:
    try:
        import cv2
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("image features need pyarrow and OpenCV (pyarrow ships with the "
                         "export environments): " + str(exc)) from exc

    chunk = episode // _chunks_size(info)
    direct = dataset / "data" / f"chunk-{chunk:03d}" / f"episode_{episode:06d}.parquet"
    files = [direct] if direct.is_file() else sorted((dataset / "data").glob("**/*.parquet"))
    if not files:
        raise SystemExit(f"no parquet data under {dataset / 'data'}")

    rows: list[tuple[int | None, object]] = []
    for file in files:
        table = pq.read_table(file)
        names = set(table.column_names)
        if camera not in names:
            continue
        cells = table.column(camera).to_pylist()
        episodes = table.column("episode_index").to_pylist() if "episode_index" in names else None
        frame_col = table.column("frame_index").to_pylist() if "frame_index" in names else None
        for i, cell in enumerate(cells):
            if episodes is not None and episodes[i] != episode:
                continue
            rows.append((frame_col[i] if frame_col is not None else None, cell))
        if rows:
            break
    if not rows:
        raise SystemExit(f"no rows for episode {episode}, camera {camera!r} in {dataset}")

    if all(frame is not None for frame, _ in rows):
        rows.sort(key=lambda row: row[0])
    frames = []
    for row_index in selected_indices(len(rows), start, stride, limit):
        image = _decode_image(cv2, rows[row_index][1], dataset)
        if image is None:
            continue
        source = rows[row_index][0]
        if source is None:
            source = row_index
        name = _write_frame(cv2, out, len(frames), image)
        frames.append({"file": name, "source_frame": int(source)})
    if not frames:
        raise SystemExit(f"no decodable image rows for episode {episode}, camera {camera!r}")
    return {"fps": info.get("fps", 30), "frames": frames}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="LeRobot dataset directory (holds meta/info.json)")
    ap.add_argument("--out", type=Path, required=True,
                    help="directory for frame_*.png and frames.json")
    ap.add_argument("--camera", default=None,
                    help="camera feature key (default: first observation.images.* feature)")
    ap.add_argument("--episode", type=int, default=0, help="episode index (default: 0)")
    ap.add_argument("--start", type=int, default=0, help="first source frame to take (default: 0)")
    ap.add_argument("--stride", type=int, default=1, help="take every Nth source frame (default: 1)")
    ap.add_argument("--limit", type=int, default=None, help="maximum number of frames to write")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace existing image frames in --out")
    args = ap.parse_args(argv)

    dataset = args.dataset.resolve()
    info = load_info(dataset)
    total_episodes = info.get("total_episodes")
    if args.episode < 0 or (isinstance(total_episodes, int) and args.episode >= total_episodes):
        raise SystemExit(f"episode {args.episode} out of range (dataset has {total_episodes})")
    if args.stride < 1:
        raise SystemExit("--stride must be at least 1")
    if args.start < 0:
        raise SystemExit("--start must be non-negative")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive when set")

    camera, feature = choose_camera(info, args.camera)
    _prepare_out(args.out, args.overwrite)
    if feature.get("dtype") == "video":
        extracted = extract_video(dataset, info, camera, args.episode, args.out,
                                  args.start, args.stride, args.limit)
    else:
        extracted = extract_images(dataset, info, camera, args.episode, args.out,
                                   args.start, args.stride, args.limit)

    manifest = {
        "source": str(dataset),
        "camera": camera,
        "feature_dtype": feature.get("dtype"),
        "episode": args.episode,
        "fps": extracted["fps"],
        "start": args.start,
        "stride": args.stride,
        "limit": args.limit,
        "frames": extracted["frames"],
        "note": "sorted file names are the order bench/obs.py's FrameDirObs cycles",
    }
    (args.out / "frames.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(extracted['frames'])} frames from {camera} episode {args.episode} "
          f"-> {args.out} (manifest: frames.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
