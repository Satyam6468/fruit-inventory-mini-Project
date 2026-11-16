"""
Datasets
--------
Upload a YOLO-format dataset as a .zip, extract it safely into datasets/<name>/,
tidy its data.yaml so Ultralytics can find the images, and report what is in it
(classes, images per split, detection vs segmentation, likely problems).

    datasets/mango_guava/
        data.yaml
        images/train  images/val  [images/test]
        labels/train  labels/val  [labels/test]
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

import yaml

from .paths import DATASETS_DIR
from .registry import slugify

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
MAX_UNZIPPED_BYTES = 8 * 1024 ** 3   # refuse zips that expand to more than 8 GB
MAX_LABEL_FILES_SCANNED = 50_000


# ---------------------------------------------------------------------------
# Zip extraction
# ---------------------------------------------------------------------------
def safe_extract(zip_file, dest: Path):
    """Extract a zip, refusing paths that would escape `dest` and absurdly large archives."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_file) as zf:
        if sum(i.file_size for i in zf.infolist()) > MAX_UNZIPPED_BYTES:
            raise ValueError("The zip expands to more than 8 GB; refusing to extract it.")
        for item in zf.infolist():
            name = item.filename
            if name.startswith("__MACOSX/") or Path(name).name in {".DS_Store", "Thumbs.db"}:
                continue
            target = (dest / name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe path in zip: {name!r}")
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(item) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)


# ---------------------------------------------------------------------------
# data.yaml handling
# ---------------------------------------------------------------------------
def _names_dict(names) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in sorted(names.items(), key=lambda kv: int(kv[0]))}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return {}


def _load_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def find_data_yaml(root: Path) -> Path | None:
    """The dataset's yaml: prefer data.yaml, shallowest first, must define class names."""
    candidates = [p for p in Path(root).rglob("*") if p.suffix.lower() in {".yaml", ".yml"}]
    candidates = [p for p in candidates if "names" in _load_yaml(p)]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p.name.lower() not in {"data.yaml", "data.yml"},
                                   len(p.relative_to(root).parts), str(p)))
    return candidates[0]


def _resolve_split(value: str, bases: list[Path]) -> Path | None:
    """Find the images folder a yaml entry points at (handles Roboflow-style '../train/images')."""
    variants = [value]
    stripped = value
    while stripped.startswith("../") or stripped.startswith("./"):
        stripped = stripped[3:] if stripped.startswith("../") else stripped[2:]
        variants.append(stripped)
    for base in bases:
        for v in variants:
            p = (base / v).resolve()
            if p.exists():
                if p.is_dir() and (p / "images").is_dir():
                    p = p / "images"
                return p
    return None


def normalize_yaml(yaml_path: Path) -> list[str]:
    """
    Rewrite data.yaml so it works wherever the folder is moved to: no absolute `path`,
    split folders relative to the yaml, class names as an {id: name} map.
    The original is kept once as data.original.yaml. Returns a list of problems found.
    """
    yaml_path = Path(yaml_path)
    root = yaml_path.parent
    cfg = _load_yaml(yaml_path)
    problems = []

    original = root / "data.original.yaml"
    if not original.exists():
        shutil.copy2(yaml_path, original)

    bases = [root]
    old_path = cfg.get("path")
    if old_path and Path(str(old_path)).exists():
        bases.append(Path(str(old_path)))

    for split in SPLITS:
        value = cfg.get(split)
        if not isinstance(value, str):
            continue
        found = _resolve_split(value, bases)
        if found is None:
            problems.append(f"'{split}' points to '{value}', which was not found in the zip.")
        else:
            try:
                cfg[split] = found.relative_to(root.resolve()).as_posix()
            except ValueError:
                problems.append(f"'{split}' resolves outside the dataset folder.")

    cfg.pop("path", None)
    names = _names_dict(cfg.get("names"))
    cfg["names"] = names
    cfg.pop("nc", None)
    cfg.pop("download", None)   # never let a downloaded yaml run a download script

    ordered = {k: cfg[k] for k in ("train", "val", "test") if k in cfg}
    ordered["names"] = names
    for k, v in cfg.items():
        ordered.setdefault(k, v)
    yaml_path.write_text(yaml.safe_dump(ordered, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return problems


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------
def _images_in(entry: Path) -> list[Path]:
    if entry.is_file() and entry.suffix == ".txt":
        return [Path(line.strip()) for line in entry.read_text().splitlines() if line.strip()]
    if entry.is_dir():
        return [p for p in entry.rglob("*") if p.suffix.lower() in IMG_EXTS]
    return []


def _label_path(img: Path) -> Path:
    s = str(img)
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    if sa in s:
        s = sb.join(s.rsplit(sa, 1))
    return Path(s).with_suffix(".txt")


def inspect_dataset(yaml_path: str | Path) -> dict:
    yaml_path = Path(yaml_path)
    root = yaml_path.parent
    cfg = _load_yaml(yaml_path)
    names = _names_dict(cfg.get("names"))
    info = {
        "name": root.name, "yaml": str(yaml_path), "names": names,
        "classes": [names[i] for i in sorted(names)], "splits": {},
        "task": "unknown", "problems": [], "warnings": [],
    }
    if not names:
        info["problems"].append("data.yaml has no class names.")

    tokens_seen = set()
    scanned = 0
    stems = {}
    for split in SPLITS:
        value = cfg.get(split)
        if not isinstance(value, str):
            continue
        entry = (root / value)
        images = _images_in(entry)
        stems[split] = {p.stem for p in images}
        per_class, objects, labelled, empty = {}, 0, 0, 0
        for img in images:
            lp = _label_path(img)
            if not lp.exists():
                continue
            labelled += 1
            lines = [ln.split() for ln in lp.read_text().splitlines() if ln.strip()]
            if not lines:
                empty += 1
            for parts in lines:
                try:
                    cid = int(float(parts[0]))
                except (ValueError, IndexError):
                    continue
                objects += 1
                cname = names.get(cid)
                if cname is None:
                    info["problems"].append(f"{split}: label uses class id {cid}, which is not in data.yaml.")
                    cname = f"id_{cid}"
                per_class[cname] = per_class.get(cname, 0) + 1
                if scanned < 500:
                    tokens_seen.add("detect" if len(parts) == 5 else "segment" if len(parts) > 5 else "bad")
                    scanned += 1
        info["splits"][split] = {
            "images": len(images), "labelled": labelled, "empty": empty,
            "objects": objects, "per_class": per_class,
        }
        if not images:
            info["problems"].append(f"No images found for '{split}' ({value}).")
        elif labelled == 0:
            info["problems"].append(f"'{split}' has images but no label .txt files "
                                    f"(labels must sit in a parallel 'labels' folder).")
        elif labelled < len(images):
            info["warnings"].append(f"{split}: {len(images) - labelled} of {len(images)} images have no label file "
                                    "(they will be treated as background).")

    for required in ("train", "val"):
        if required not in info["splits"]:
            info["problems"].append(f"data.yaml has no '{required}' entry.")

    kinds = tokens_seen - {"bad"}
    if "bad" in tokens_seen:
        info["problems"].append("Some label lines are malformed.")
    if kinds == {"detect"}:
        info["task"] = "detect"
    elif kinds == {"segment"}:
        info["task"] = "segment"
    elif len(kinds) > 1:
        info["task"] = "mixed"
        info["problems"].append("Labels mix bounding boxes and polygons; use one format.")

    val = info["splits"].get("val")
    if val and 0 < val["images"] < 10:
        info["warnings"].append(f"Only {val['images']} validation images: the accuracy numbers will be very noisy.")
    if val:
        missing = [c for c in info["classes"] if val["per_class"].get(c, 0) == 0]
        if missing and val["labelled"]:
            info["warnings"].append("No validation examples of: " + ", ".join(missing))
    if "train" in stems and "val" in stems:
        overlap = stems["train"] & stems["val"]
        if overlap:
            info["warnings"].append(f"{len(overlap)} file names appear in both train and val; "
                                    "if they are near-duplicates the scores will be inflated.")
    if "test" not in info["splits"]:
        info["warnings"].append("No separate 'test' split: scores come from val, which training also used "
                                "to pick the best checkpoint, so they are slightly optimistic.")
    return info


# ---------------------------------------------------------------------------
# Upload + listing
# ---------------------------------------------------------------------------
def list_datasets() -> list[str]:
    return sorted(p.name for p in DATASETS_DIR.iterdir()
                  if p.is_dir() and not p.name.startswith(".") and (p / "data.yaml").exists())


def dataset_yaml(name: str) -> Path:
    return DATASETS_DIR / name / "data.yaml"


def prepare_dataset(zip_file, name: str, overwrite: bool = False) -> dict:
    """Extract an uploaded zip into datasets/<name>/ and return inspect_dataset() for it."""
    name = slugify(name)
    dest = DATASETS_DIR / name
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"A dataset called '{name}' already exists.")
        shutil.rmtree(dest)

    tmp = DATASETS_DIR / f".tmp_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        safe_extract(zip_file, tmp)
        found = find_data_yaml(tmp)
        if found is None:
            raise ValueError("No data.yaml (with class names) found in the zip.")
        root = found.parent
        if root.resolve() == tmp.resolve():
            tmp.rename(dest)
        else:
            shutil.move(str(root), str(dest))
        yaml_in_dest = dest / found.name
        if found.name != "data.yaml":
            shutil.copy2(yaml_in_dest, dest / "data.yaml")
        yaml_problems = normalize_yaml(dest / "data.yaml")
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    info = inspect_dataset(dest / "data.yaml")
    info["problems"] = yaml_problems + [p for p in info["problems"] if p not in yaml_problems]
    return info
