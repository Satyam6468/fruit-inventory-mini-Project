"""
Download the pretrained base models into models/ (skips any that are already there).

    python -m ml.download_models                 # all of them (segmentation + detection, n/s/m/l/x)
    python -m ml.download_models --task seg      # only the segmentation models the counter offers
    python -m ml.download_models --sizes n s     # only the small ones
    python -m ml.download_models --list          # show what is downloaded and what is not

Needs internet and the `ultralytics` package. The files total roughly a gigabyte for everything.
"""

from __future__ import annotations

import argparse
import sys

from . import registry
from .paths import MODELS_DIR


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download pretrained YOLO models into models/.")
    ap.add_argument("--task", choices=["all", "seg", "detect"], default="all")
    ap.add_argument("--sizes", nargs="+", choices=["n", "s", "m", "l", "x"], default=None,
                    help="only these sizes (default: all)")
    ap.add_argument("--list", action="store_true", help="only show what is already downloaded")
    args = ap.parse_args(argv)

    wanted = []
    for name, ref in registry.PRETRAINED.items():
        if args.task == "seg" and ref["task"] != "segment":
            continue
        if args.task == "detect" and ref["task"] != "detect":
            continue
        size = name.replace("yolo26", "").replace("-seg", "")
        if args.sizes and size not in args.sizes:
            continue
        wanted.append(ref)

    if args.list:
        for ref in wanted:
            p = MODELS_DIR / ref["file"]
            status = f"{p.stat().st_size / 1e6:.0f} MB" if p.exists() else "not downloaded"
            print(f"{ref['file']:<20} {status}")
        return 0

    failed = []
    for i, ref in enumerate(wanted, 1):
        dest = MODELS_DIR / ref["file"]
        if dest.exists():
            print(f"[{i}/{len(wanted)}] {ref['file']}: already in models/, skipping", flush=True)
            continue
        print(f"[{i}/{len(wanted)}] {ref['file']}: downloading ...", flush=True)
        try:
            path = registry.ensure_pretrained(ref["file"])
            print(f"    saved to {path} ({path.stat().st_size / 1e6:.0f} MB)", flush=True)
        except Exception as e:   # keep going; one bad download should not stop the rest
            failed.append(ref["file"])
            print(f"    FAILED: {e}", flush=True)

    if failed:
        print(f"\n{len(failed)} failed: {', '.join(failed)}. Check your internet connection and run again; "
              "finished files are skipped.")
        return 1
    print("\nDone. All requested models are in models/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
