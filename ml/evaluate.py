"""
Evaluate models on a labelled dataset and store the results in metrics/.

    metrics/
        summary.csv                       one row per (model, dataset, split) evaluation
        <model>/
            eval_<dataset>_<split>.json   precision, recall, mAP, per-class numbers, speed, size
            plots_<dataset>_<split>/      confusion matrix, PR / F1 curves, sample predictions
            training/                     loss and mAP curves (fine-tuned models only)

Command line (the dashboard runs this for you):
    python -m ml.evaluate --models mango_guava_s mango_guava_m --data datasets/mango_guava/data.yaml --split test
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

from . import registry
from .datasets import SPLITS, _images_in, _label_path, inspect_dataset
from .paths import METRICS_DIR, RUNS_DIR


def _norm(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def classes_match(model_names: dict, dataset_names: dict) -> bool:
    a = {int(k): _norm(v) for k, v in model_names.items()}
    b = {int(k): _norm(v) for k, v in dataset_names.items()}
    return a == b


def class_mapping(model_names: dict, dataset_names: dict) -> dict[int, int] | None:
    """
    {dataset class id: model class id} if the model knows every dataset class by name, else None.
    This lets a model with more classes (e.g. COCO's 80) or a different class order be scored fairly
    on your classes.
    """
    by_name = {_norm(v): int(k) for k, v in model_names.items()}
    mapping = {}
    for did, dname in dataset_names.items():
        if _norm(dname) not in by_name:
            return None
        mapping[int(did)] = by_name[_norm(dname)]
    return mapping


def can_score(m: dict, dataset: dict) -> tuple[bool, str]:
    """Can this registry entry be scored on this dataset? Used by the Evaluate page (no PyTorch needed)."""
    if m["task"] == "segment" and dataset["task"] == "detect":
        return False, "segmentation model: scoring it needs polygon labels, and this dataset has boxes only"
    names = dict(enumerate(registry.COCO_NAMES)) if m["kind"] == "pretrained" else (
        dict(enumerate(m["classes"])) if m["classes"] else None)
    if names is None:
        return True, ""   # classes unknown (imported file); checked when the evaluation runs
    if class_mapping(names, dataset["names"]) is None:
        missing = [c for c in dataset["classes"] if _norm(c) not in {_norm(n) for n in names.values()}]
        return False, "does not know these classes: " + ", ".join(missing)
    return True, ""


def _remapped_dataset(data_yaml: Path, dataset: dict, split: str, mapping: dict, model_names: dict, tag: str) -> Path:
    """
    Build a temporary copy of one split whose label ids use the MODEL's class numbering, so
    Ultralytics scores the model on exactly the dataset's classes. Images are hard-linked
    (or copied if that is not possible). Lives in runs/remap/ and can be deleted at any time.
    """
    import json

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    entry = data_yaml.parent / cfg[split]
    root = RUNS_DIR / "remap" / tag
    shutil.rmtree(root, ignore_errors=True)
    img_dir, lab_dir = root / "images" / split, root / "labels" / split
    img_dir.mkdir(parents=True)
    lab_dir.mkdir(parents=True)

    for i, img in enumerate(_images_in(entry)):
        stem = img.stem if not (img_dir / img.name).exists() else f"{img.stem}_{i}"
        dst = img_dir / f"{stem}{img.suffix}"
        try:
            os.link(img, dst)
        except OSError:
            shutil.copy2(img, dst)
        lines = []
        label = _label_path(img)
        if label.exists():
            for ln in label.read_text().splitlines():
                parts = ln.split()
                if parts:
                    parts[0] = str(mapping[int(float(parts[0]))])
                    lines.append(" ".join(parts))
        (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    rel = f"images/{split}"
    new_yaml = root / "data.yaml"
    new_yaml.write_text(yaml.safe_dump({
        "path": str(root.resolve()), "train": rel, "val": rel, "test": rel,
        "names": {int(k): v for k, v in model_names.items()},
    }, sort_keys=False), encoding="utf-8")
    return new_yaml


def _f(x):
    try:
        return round(float(x), 5)
    except (TypeError, ValueError):
        return None


def _per_class(metric, class_index, names) -> list[dict]:
    rows = []
    for i, cid in enumerate(class_index):
        try:
            p, r, ap50, ap = metric.class_result(i)
        except Exception:
            return rows
        rows.append({"class": names.get(int(cid), str(cid)), "precision": _f(p), "recall": _f(r),
                     "map50": _f(ap50), "map50_95": _f(ap)})
    return rows


def evaluate_model(model_ref, data_yaml, split: str = "val", imgsz: int | None = None,
                   batch: int = 8, device=None) -> dict:
    """Run validation for one model, save everything under metrics/<model>/, return the record."""
    from ultralytics import YOLO

    data_yaml = Path(data_yaml)
    dataset = inspect_dataset(data_yaml)
    if split not in dataset["splits"]:
        raise ValueError(f"The dataset has no '{split}' split (it has: {', '.join(dataset['splits']) or 'none'}).")

    weights = registry.resolve_weights(model_ref)
    name = weights.stem
    info = registry.read_json(registry.info_path(name))
    imgsz = int(imgsz or info.get("imgsz") or 640)

    model = YOLO(str(weights))
    if model.task == "segment" and dataset["task"] == "detect":
        raise ValueError(
            f"'{name}' is a segmentation model; scoring it needs polygon labels, but this dataset only has "
            "bounding boxes. Score detection models on it, or use a dataset labelled with polygons."
        )

    dataset_name = registry.slugify(data_yaml.parent.name)
    tag = f"{dataset_name}_{split}"

    # Same classes in the same order: score directly. Otherwise, if the model knows every dataset class
    # by name (a COCO model, or a different class order), score it on those classes via a remapped copy.
    data_for_val, remapped = data_yaml, False
    if not classes_match(model.names, dataset["names"]):
        mapping = class_mapping(model.names, dataset["names"])
        if mapping is None:
            known = {_norm(v) for v in model.names.values()}
            missing = [c for c in dataset["classes"] if _norm(c) not in known]
            raise ValueError(
                f"'{name}' does not know these classes from the dataset: {', '.join(missing)}. "
                "Fine-tune it on this dataset first."
            )
        data_for_val = _remapped_dataset(data_yaml, dataset, split, mapping, model.names, f"{name}_{tag}")
        remapped = True

    res = model.val(data=str(data_for_val), split=split, imgsz=imgsz, batch=batch, device=device,
                    plots=True, project=str(RUNS_DIR / "val"), name=f"{name}_{tag}",
                    exist_ok=True, verbose=False)

    rd = {k: v for k, v in getattr(res, "results_dict", {}).items() if isinstance(v, (int, float))}
    box_p = rd.get("metrics/precision(B)")
    box_r = rd.get("metrics/recall(B)")
    metrics = {
        "precision": _f(box_p), "recall": _f(box_r),
        "f1": _f(2 * box_p * box_r / (box_p + box_r)) if box_p and box_r else None,
        "map50": _f(rd.get("metrics/mAP50(B)")), "map50_95": _f(rd.get("metrics/mAP50-95(B)")),
        "mask_precision": _f(rd.get("metrics/precision(M)")), "mask_recall": _f(rd.get("metrics/recall(M)")),
        "mask_map50": _f(rd.get("metrics/mAP50(M)")), "mask_map50_95": _f(rd.get("metrics/mAP50-95(M)")),
    }

    names = {int(k): v for k, v in getattr(res, "names", model.names).items()}
    class_index = list(getattr(res, "ap_class_index", []))
    per_class = {"box": _per_class(res.box, class_index, names)}
    if getattr(res, "seg", None) is not None:
        per_class["mask"] = _per_class(res.seg, class_index, names)

    # only report the dataset's own classes (a COCO model has 80; the other 77 are not part of this test)
    wanted = {_norm(c) for c in dataset["classes"]}
    per_class = {k: [r for r in rows if _norm(r["class"]) in wanted] for k, rows in per_class.items()}

    speed = dict(getattr(res, "speed", {}) or {})
    inference = speed.get("inference")
    total = sum(v for v in speed.values() if isinstance(v, (int, float)))
    try:
        params_m = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)
    except Exception:
        params_m = None

    out_dir = METRICS_DIR / name
    plots_dir = out_dir / f"plots_{tag}"
    shutil.rmtree(plots_dir, ignore_errors=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    save_dir = Path(getattr(res, "save_dir", RUNS_DIR / "val" / f"{name}_{tag}"))
    for f in list(save_dir.glob("*.png")) + list(save_dir.glob("val_batch*.jpg")):
        shutil.copy2(f, plots_dir / f.name)

    record = {
        "model_name": name, "dataset": dataset_name, "split": split, "task": model.task,
        "images": dataset["splits"][split]["images"], "imgsz": imgsz,
        "classes": dataset["classes"], "metrics": metrics, "per_class": per_class,
        "speed": {"inference_ms": _f(inference), "total_ms": _f(total),
                  "note": "milliseconds per image on the machine that ran the evaluation"},
        "model": {"size_mb": round(weights.stat().st_size / 1e6, 1), "params_m": params_m},
        "evaluated_at": registry.now_iso(),
        "plots_dir": plots_dir.name,
        "scored_via_class_mapping": remapped,
    }
    registry.write_json(out_dir / f"eval_{tag}.json", record)
    registry.rebuild_summary()
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate models and store the metrics in metrics/.")
    ap.add_argument("--models", nargs="+", required=True, help="model names from models/ (or weight paths)")
    ap.add_argument("--data", required=True, help="path to the dataset's data.yaml")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=None, help="default: each model's own training size")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    failures = 0
    for ref in args.models:
        print(f"[eval] start: {ref}", flush=True)
        try:
            rec = evaluate_model(ref, args.data, args.split, args.imgsz, args.batch, args.device)
            m = rec["metrics"]
            print(f"[eval] done: {ref}  mAP50-95={m['map50_95']}  mAP50={m['map50']}  "
                  f"P={m['precision']}  R={m['recall']}", flush=True)
        except Exception as e:   # one bad model must not stop the others
            failures += 1
            print(f"[eval] FAILED: {ref}: {e}", flush=True)
    print(f"[eval] finished: {len(args.models) - failures} ok, {failures} failed", flush=True)
    return 1 if failures == len(args.models) else 0


if __name__ == "__main__":
    sys.exit(main())
