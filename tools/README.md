# tools

PC-side helpers for working with the benchmarks. None of this is imported by `bench/`
or `run.sh`; tools only read datasets, bundles and result JSONs.

## extract_frames.py

Dumps frames from a LeRobot dataset into the sorted `.png` directory that
`bench/cli.py --obs frames:DIR` (see `bench/obs.py`'s `FrameDirObs`) cycles.

```bash
python3 tools/extract_frames.py path/to/lerobot-dataset --out frames/
python3 tools/extract_frames.py path/to/lerobot-dataset \
    --camera observation.images.top --episode 2 --stride 5 --limit 200 --out frames/
```

Reads `meta/info.json` for the camera features and supports the LeRobot v2.x layouts:

| feature dtype | source | needs |
|---|---|---|
| `video` | `videos/chunk-NNN/<camera>/episode_XXXXXX.mp4` | OpenCV |
| `image` | the episode's parquet column (`data/chunk-NNN/episode_XXXXXX.parquet`) | pyarrow + OpenCV |

Writes `frame_000000.png`, ... in playback order and `frames.json` next to them with the
dataset, camera, episode, stride and per-file source frame indices. `FrameDirObs` ignores
the JSON (not an image). LeRobot v3 packs several episodes into one video file; that
layout is not handled and the error names the chunk file it found.
