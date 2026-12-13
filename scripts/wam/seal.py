"""Finish a WAM bundle for ./run.sh: name its model in wam.json and checksum every file.

    python3 scripts/wam/seal.py <bundle> <model>      # e.g. full far-libero

Run it last, after the FP16 conversion: run.sh refuses a bundle whose files changed
since, or that holds files the manifest does not list.
"""

import argparse
import hashlib
import json
from pathlib import Path

from bench import models


def seal(bundle: Path, model: str) -> int:
    if models.get(model).family != "wam":
        raise SystemExit(f"{model} is not a world-action model")
    (bundle / "wam.json").write_text(json.dumps({"model": model}) + "\n")
    lines = []
    for path in sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256"):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        lines.append(f"{h.hexdigest()}  {path.relative_to(bundle).as_posix()}")
    (bundle / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    return len(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("model", choices=[k for k, s in models.REGISTRY.items() if s.family == "wam"])
    args = ap.parse_args()
    print(f"{seal(args.bundle, args.model)} files in {args.bundle / 'MANIFEST.sha256'}")
