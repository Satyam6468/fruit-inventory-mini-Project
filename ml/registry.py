"""
Model registry
--------------
`models/` holds every model the project can use:

    models/yolo26s-seg.pt          pretrained base model (downloaded on first use)
    models/mango_guava_s.pt        a model you fine-tuned
    models/mango_guava_s.json      what it was trained from / on (classes, epochs, ...)

Fine-tuning (ml/train.py) saves its result here automatically. Accuracy numbers
for each model live in `metrics/<model name>/` (see ml/evaluate.py).

This module only needs the standard library (pandas is imported lazily), so the
counter and dashboard can use it without importing PyTorch.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
from pathlib import Path

from .paths import METRICS_DIR, MODELS_DIR, ROOT

# The COCO-pretrained models know these 80 classes; only the three below are fruit.
COCO_FRUITS = ("apple", "banana", "orange")
COCO_NAMES = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign "
    "parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie "
    "suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard "
    "tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot "
    "hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
    "cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush"
).split()

# ---------------------------------------------------------------------------
# Pretrained base models. The mAP numbers are Ultralytics' published COCO
# val2017 benchmarks (mAP50-95). They are NOT accuracy on your fruit.
# Detection-model COCO numbers are left out rather than guessed.
# ---------------------------------------------------------------------------
_SIZES = [
    ("n", "Fastest / lightest", 39.6, 33.9),
    ("s", "Balanced — recommended start", 47.3, 40.0),
    ("m", "Higher accuracy, more compute", 52.5, 44.1),
    ("l", "High accuracy, heavy", 54.4, 45.5),
    ("x", "Highest benchmark score, heaviest", 56.5, 47.0),
]

PRETRAINED: dict[str, dict] = {}
for _size, _profile, _box, _mask in _SIZES:
    PRETRAINED[f"yolo26{_size}-seg"] = {
        "title": f"YOLO26{_size}-seg", "file": f"yolo26{_size}-seg.pt", "task": "segment",
        "box_map": _box, "mask_map": _mask, "profile": _profile,
    }
for _size, _profile, _box, _mask in _SIZES:
    PRETRAINED[f"yolo26{_size}"] = {
        "title": f"YOLO26{_size}", "file": f"yolo26{_size}.pt", "task": "detect",
        "box_map": None, "mask_map": None, "profile": _profile,
    }


# ---------------------------------------------------------------------------
# Names and small file helpers
# ---------------------------------------------------------------------------
def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text).strip()).strip("_-")
    return s[:60] or "model"


def model_path(name: str) -> Path:
    return MODELS_DIR / f"{name}.pt"


def info_path(name: str) -> Path:
    return MODELS_DIR / f"{name}.json"


def unique_name(name: str) -> str:
    """name, or name_v2, name_v3 ... if a model with that name already exists."""
    name = slugify(name)
    if not model_path(name).exists():
        return name
    n = 2
    while model_path(f"{name}_v{n}").exists():
        n += 1
    return f"{name}_v{n}"


def now_iso() -> str:
    return dt.datetime.now().replace(microsecond=0).isoformat(sep=" ")


def read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_json(path: Path, data: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Finding / downloading / registering weights
# ---------------------------------------------------------------------------
def ensure_pretrained(filename: str) -> Path:
    """Make sure a pretrained weight file (e.g. yolo26s-seg.pt) is inside models/."""
    dest = MODELS_DIR / filename
    if dest.exists():
        return dest

    from ultralytics import YOLO  # imported here: downloading needs it, listing doesn't

    model = YOLO(filename)  # Ultralytics downloads it if it is not found locally
    src = Path(getattr(model, "ckpt_path", None) or filename)
    if not src.exists():
        src = Path(filename)
    if src.exists() and src.resolve() != dest.resolve():
        # A fresh download lands in the project root; tidy it into models/.
        if src.resolve().parent == ROOT:
            shutil.move(str(src), str(dest))
        else:
            shutil.copy2(src, dest)
    return dest if dest.exists() else src


def resolve_weights(ref: str | Path) -> Path:
    """
    Turn whatever the user gave into a real weights file.
    Accepts an existing path, a model name from models/ ("mango_guava_s"),
    or a pretrained file name ("yolo26s-seg.pt", downloaded on first use).
    """
    ref = str(ref)
    p = Path(ref)
    if p.suffix == ".pt" and p.exists():
        return p.resolve()
    fname = ref if ref.endswith(".pt") else f"{ref}.pt"
    cand = MODELS_DIR / Path(fname).name
    if cand.exists():
        return cand
    if Path(fname).name == fname:  # a bare name such as yolo26s-seg.pt -> let Ultralytics fetch it
        return ensure_pretrained(fname)
    raise FileNotFoundError(f"Model not found: {ref}")


def register_model(weights_path: str | Path, name: str, info: dict | None = None,
                   overwrite: bool = False) -> str:
    """Copy weights into models/ and write their metadata. Returns the final model name."""
    name = slugify(name)
    if not overwrite:
        name = unique_name(name)
    shutil.copy2(weights_path, model_path(name))
    meta = dict(info or {})
    meta.setdefault("kind", "fine-tuned")
    meta["name"] = name
    meta.setdefault("created_at", now_iso())
    write_json(info_path(name), meta)
    return name


def delete_model(name: str):
    """Remove a model, its metadata and its metrics."""
    for p in (model_path(name), info_path(name)):
        p.unlink(missing_ok=True)
    shutil.rmtree(METRICS_DIR / name, ignore_errors=True)
    rebuild_summary()


# ---------------------------------------------------------------------------
# Metrics lookup (written by ml/evaluate.py)
# ---------------------------------------------------------------------------
def load_evals(name: str) -> list[dict]:
    """Every evaluation recorded for a model, newest first."""
    evals = []
    for f in (METRICS_DIR / name).glob("eval_*.json"):
        data = read_json(f)
        if data:
            data["_file"] = f.name
            evals.append(data)
    evals.sort(key=lambda e: e.get("evaluated_at", ""), reverse=True)
    return evals


def headline(ev: dict | None) -> tuple[str, float] | None:
    """The single number that best summarises a model: mask mAP50-95 if it has masks, else box."""
    if not ev:
        return None
    m = ev.get("metrics", {})
    if m.get("mask_map50_95") is not None:
        return "mask mAP50-95", m["mask_map50_95"]
    if m.get("map50_95") is not None:
        return "box mAP50-95", m["map50_95"]
    return None


def rebuild_summary():
    """Rewrite metrics/summary.csv: one row per (model, dataset, split) evaluation."""
    import pandas as pd

    rows = []
    for model_dir in sorted(p for p in METRICS_DIR.iterdir() if p.is_dir()):
        info = read_json(info_path(model_dir.name))
        for ev in load_evals(model_dir.name):
            m, s = ev.get("metrics", {}), ev.get("speed", {})
            rows.append({
                "model": model_dir.name,
                "type": info.get("kind", "pretrained" if model_dir.name in PRETRAINED else "imported"),
                "task": ev.get("task"),
                "dataset": ev.get("dataset"),
                "split": ev.get("split"),
                "images": ev.get("images"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1": m.get("f1"),
                "map50": m.get("map50"),
                "map50_95": m.get("map50_95"),
                "mask_map50": m.get("mask_map50"),
                "mask_map50_95": m.get("mask_map50_95"),
                "inference_ms": s.get("inference_ms"),
                "total_ms": s.get("total_ms"),
                "size_mb": ev.get("model", {}).get("size_mb"),
                "params_m": ev.get("model", {}).get("params_m"),
                "imgsz": ev.get("imgsz"),
                "evaluated_at": ev.get("evaluated_at"),
            })
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "summary.csv", index=False)
    return df


def read_summary():
    import pandas as pd

    f = METRICS_DIR / "summary.csv"
    if not f.exists():
        return rebuild_summary()
    try:
        return pd.read_csv(f)
    except Exception:
        return rebuild_summary()


# ---------------------------------------------------------------------------
# Listing models
# ---------------------------------------------------------------------------
def list_models(include_undownloaded: bool = False) -> list[dict]:
    """
    Every model in models/, newest fine-tuned first. With include_undownloaded=True the
    pretrained base models that have not been downloaded yet are appended too.
    """
    out = []
    for pt in sorted(MODELS_DIR.glob("*.pt")):
        name = pt.stem
        info = read_json(info_path(name))
        ref = PRETRAINED.get(name)
        kind = info.get("kind") or ("pretrained" if ref else "imported")
        task = info.get("task") or (ref or {}).get("task") or ("segment" if name.endswith("-seg") else None)
        evals = load_evals(name)
        out.append({
            "name": name, "file": pt.name, "path": str(pt), "kind": kind, "task": task,
            "downloaded": True, "classes": info.get("classes"),
            "size_mb": round(pt.stat().st_size / 1e6, 1), "info": info,
            "reference": ref, "eval": evals[0] if evals else None, "evals": evals,
            "created_at": info.get("created_at") or dt.datetime.fromtimestamp(pt.stat().st_mtime).isoformat(sep=" ", timespec="seconds"),
        })
    if include_undownloaded:
        have = {m["name"] for m in out}
        for name, ref in PRETRAINED.items():
            if name not in have:
                out.append({
                    "name": name, "file": ref["file"], "path": None, "kind": "pretrained",
                    "task": ref["task"], "downloaded": False, "classes": None, "size_mb": None,
                    "info": {}, "reference": ref, "eval": None, "evals": [], "created_at": "",
                })
    # fine-tuned first (newest on top), then imported, then pretrained base models
    fine = sorted((m for m in out if m["kind"] == "fine-tuned"), key=lambda m: m["created_at"], reverse=True)
    imported = sorted((m for m in out if m["kind"] == "imported"), key=lambda m: m["name"])
    catalog = list(PRETRAINED)
    pretrained = sorted((m for m in out if m["kind"] == "pretrained"),
                        key=lambda m: catalog.index(m["name"]) if m["name"] in catalog else len(catalog))
    return fine + imported + pretrained


def describe(m: dict) -> str:
    """One-line label for a model picker."""
    if m["kind"] == "pretrained":
        ref = m.get("reference") or {}
        score = ref.get("mask_map") if m["task"] == "segment" else ref.get("box_map")
        tag = f"COCO reference {score:.1f}%" if score is not None else "COCO pretrained"
        extra = "" if m["downloaded"] else "  (downloads on first use)"
        return f"{ref.get('title', m['name'])}  |  pretrained  |  {tag}{extra}"
    h = headline(m.get("eval"))
    if h:
        ms = (m["eval"].get("speed") or {}).get("inference_ms")
        speed = f"  |  {ms:.0f} ms/img" if ms else ""
        return f"{m['name']}  |  {m['kind']}  |  {h[0]} {h[1] * 100:.1f}%{speed}"
    return f"{m['name']}  |  {m['kind']}  |  not evaluated yet"
