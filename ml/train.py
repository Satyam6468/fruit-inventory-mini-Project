"""
Fine-tune a YOLO model on your fruit dataset.

When training finishes this script, on its own:
  1. copies the best checkpoint into  models/<name>.pt   (+ models/<name>.json with the details)
  2. copies the training curves into  metrics/<name>/training/
  3. evaluates the new model and writes metrics/<name>/eval_<dataset>_<split>.json
     (on 'val', and on 'test' too if the dataset has one) and refreshes metrics/summary.csv

Command line (the dashboard runs exactly this):
    python -m ml.train --data datasets/mango_guava/data.yaml --base yolo26s-seg.pt --epochs 50 --name mango_guava_s
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from . import registry
from .datasets import inspect_dataset
from .paths import METRICS_DIR, RUNS_DIR


def _epochs_run(results_csv: Path) -> int | None:
    try:
        import pandas as pd
        return int(len(pd.read_csv(results_csv)))
    except Exception:
        return None


def finalize_run(best_path, run_dir, name, data_yaml, base, task, params: dict,
                 minutes: float | None = None, evaluate: bool = True) -> dict:
    """
    Put a finished training run into the project: register the weights in models/,
    keep the training curves in metrics/<name>/training/, and evaluate the model.
    Also used by the notebook, so notebook-trained models end up in the same places.
    """
    from .evaluate import evaluate_model

    dataset = inspect_dataset(data_yaml)
    run_dir = Path(run_dir)
    info = {
        "kind": "fine-tuned", "base_model": Path(str(base)).name, "task": task,
        "dataset": dataset["name"], "data_yaml": str(data_yaml), "classes": dataset["classes"],
        "train_images": dataset["splits"].get("train", {}).get("images"),
        "val_images": dataset["splits"].get("val", {}).get("images"),
        "training_minutes": round(minutes, 1) if minutes else None,
        "epochs_run": _epochs_run(run_dir / "results.csv"),
        **params,
    }
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    final_name = registry.register_model(best_path, name, info)

    training_dir = METRICS_DIR / final_name / "training"
    training_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("results.csv", "results.png", "args.yaml"):
        if (run_dir / fname).exists():
            shutil.copy2(run_dir / fname, training_dir / fname)

    result = {"model": final_name, "weights": str(registry.model_path(final_name)), "evaluations": [], "errors": []}
    if evaluate:
        splits = ["val"] + (["test"] if "test" in dataset["splits"] else [])
        for split in splits:
            try:
                rec = evaluate_model(final_name, data_yaml, split=split, imgsz=params.get("imgsz"),
                                     batch=max(1, int(params.get("batch") or 8)), device=params.get("device"))
                result["evaluations"].append({"split": split, **rec["metrics"]})
            except Exception as e:   # the model is already saved; don't lose it over an evaluation problem
                result["errors"].append(f"evaluation on {split} failed: {e}")
    return result


def fine_tune(data_yaml, base="yolo26s-seg.pt", name=None, epochs=50, imgsz=640, batch=8,
              patience=20, workers=2, device=None, freeze=None, seed=42) -> dict:
    from ultralytics import YOLO

    data_yaml = Path(data_yaml)
    dataset = inspect_dataset(data_yaml)
    if dataset["problems"]:
        raise ValueError("Dataset problems:\n- " + "\n- ".join(dataset["problems"]))

    weights = registry.resolve_weights(base)
    model = YOLO(str(weights))
    task = model.task
    if task == "segment" and dataset["task"] == "detect":
        raise ValueError("The base model is a segmentation model but the dataset only has bounding-box labels. "
                         "Pick a detection model (e.g. yolo26s.pt) or label the fruit with polygons.")
    if task == "detect" and dataset["task"] == "segment":
        print("Note: the dataset has polygon labels but the base model is detection-only; "
              "it will be trained on the boxes and will not produce masks.", flush=True)

    name = registry.unique_name(name or f"{dataset['name']}_{weights.stem}")
    run_name = f"{name}"
    print(f"[train] name={name} base={weights.name} task={task} dataset={dataset['name']} "
          f"classes={dataset['classes']}", flush=True)

    kwargs = dict(
        data=str(data_yaml), epochs=int(epochs), imgsz=int(imgsz), batch=int(batch), patience=int(patience),
        workers=int(workers), device=device, seed=int(seed), project=str(RUNS_DIR / "train"), name=run_name,
        pretrained=True, plots=True, exist_ok=True,
    )
    if freeze:
        kwargs["freeze"] = int(freeze)

    start = time.time()
    model.train(**kwargs)
    minutes = (time.time() - start) / 60

    trainer = model.trainer
    run_dir = Path(trainer.save_dir)
    best = Path(trainer.best)
    if not best.exists():
        best = Path(trainer.last)
    if not best.exists():
        raise FileNotFoundError(f"Training finished but no checkpoint was found in {run_dir / 'weights'}")

    params = {"epochs": int(epochs), "imgsz": int(imgsz), "batch": int(batch), "patience": int(patience),
              "freeze": int(freeze) if freeze else None, "seed": int(seed),
              "device": None if device in (None, "") else str(device)}
    result = finalize_run(best, run_dir, name, data_yaml, weights, task, params, minutes=minutes)
    print("[train] saved:", result["weights"], flush=True)
    for e in result["errors"]:
        print("[train] WARNING:", e, flush=True)
    print("RESULT " + json.dumps(result), flush=True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune a YOLO model; saves into models/ and metrics/.")
    ap.add_argument("--data", required=True, help="path to the dataset's data.yaml")
    ap.add_argument("--base", default="yolo26s-seg.pt", help="pretrained file or a model name from models/")
    ap.add_argument("--name", default=None, help="name for the new model (default: <dataset>_<base>)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None, help="'cpu', '0', ... (default: automatic)")
    ap.add_argument("--freeze", type=int, default=None, help="freeze the first N layers (small datasets)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    try:
        fine_tune(args.data, args.base, args.name, args.epochs, args.imgsz, args.batch, args.patience,
                  args.workers, args.device, args.freeze, args.seed)
    except Exception as e:
        print(f"[train] FAILED: {e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
