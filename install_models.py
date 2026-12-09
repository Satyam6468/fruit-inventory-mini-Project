"""
Install the 5 pretrained YOLO26 detection models (n, s, m, l, x) into models/.

Put this file in the project root (next to backend.py), then run:

    python install_models.py

Needs internet and `pip install ultralytics`. Models already in models/ are skipped,
so it is safe to run again after an interrupted download (a few hundred MB in total).
"""

import os
import sys
from pathlib import Path

MODELS = [f"yolo26{size}.pt" for size in ("n", "s", "m", "l", "x")]
MODELS_DIR = Path(__file__).resolve().parent / "models"


def main() -> int:
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed. Run:  pip install ultralytics")
        return 1

    MODELS_DIR.mkdir(exist_ok=True)
    os.chdir(MODELS_DIR)          # Ultralytics downloads into the current folder
    failed = []

    for i, name in enumerate(MODELS, 1):
        if (MODELS_DIR / name).exists():
            print(f"[{i}/{len(MODELS)}] {name}: already installed, skipping")
            continue
        print(f"[{i}/{len(MODELS)}] {name}: downloading ...", flush=True)
        try:
            YOLO(name)
            path = MODELS_DIR / name
            if not path.exists():
                raise FileNotFoundError("download finished but the file was not found")
            print(f"    saved: {path} ({path.stat().st_size / 1e6:.0f} MB)")
        except Exception as e:    # keep going; one failure should not stop the rest
            failed.append(name)
            print(f"    FAILED: {e}")

    if failed:
        print(f"\n{len(failed)} failed: {', '.join(failed)}. Check your connection and run again.")
        return 1
    print(f"\nDone. All 5 models are in {MODELS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
