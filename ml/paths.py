"""Where everything lives on disk (one source of truth)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"      # every model: pretrained base models + your fine-tuned ones
METRICS_DIR = ROOT / "metrics"    # accuracy / speed / per-class metrics, one sub-folder per model
DATASETS_DIR = ROOT / "datasets"  # uploaded and extracted datasets (YOLO format)
RUNS_DIR = ROOT / "runs"          # scratch space: raw Ultralytics output and job logs


def ensure_dirs():
    for d in (MODELS_DIR, METRICS_DIR, DATASETS_DIR, RUNS_DIR):
        d.mkdir(parents=True, exist_ok=True)


ensure_dirs()
