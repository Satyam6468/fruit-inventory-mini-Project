"""
REST API used by the React dashboard (frontend/).

Everything the old Streamlit pages did is exposed here: the counter window,
models & metrics, datasets, fine-tuning and evaluation jobs.
It is mounted into backend.py, so `uvicorn backend:app` serves all of it.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ml import datasets, registry
from ml.evaluate import can_score
from ml.paths import METRICS_DIR, MODELS_DIR, ROOT, RUNS_DIR

router = APIRouter()

API_URL = "http://127.0.0.1:8000"
COUNTER_SCRIPT = ROOT / "fruit_counter.py"
UPLOAD_DIR = ROOT / "uploads"
COUNTER_LOG = ROOT / "counter.log"

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _clean(value):
    """Make pandas / numpy values JSON safe (NaN -> None)."""
    import math
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        return _clean(value.item())
    return value


def log_tail(path, lines: int = 15) -> str:
    try:
        text = Path(path).read_text(errors="replace")[-8000:]
    except OSError:
        return ""
    text = _ANSI.sub("", text)
    parts = [p.strip() for p in re.split(r"[\r\n]+", text) if p.strip()]
    return "\n".join(parts[-lines:])


def _safe_name(name: str) -> str:
    if name != Path(name).name or name in ("", ".", ".."):
        raise HTTPException(400, "Invalid name")
    return name


def _model_or_404(name: str) -> dict:
    _safe_name(name)
    for m in registry.list_models():
        if m["name"] == name:
            return m
    raise HTTPException(404, f"Model '{name}' not found")


def _public_model(m: dict) -> dict:
    """What the browser needs to know about a model (no absolute paths)."""
    out = {k: v for k, v in m.items() if k != "path"}
    out["label"] = registry.describe(m)
    h = registry.headline(m.get("eval"))
    out["headline"] = {"label": h[0], "value": h[1]} if h else None
    return out


# ---------------------------------------------------------------------------
# Background processes (training, evaluation, the counter window)
# ---------------------------------------------------------------------------
class Job:
    def __init__(self, kind: str, args: list[str], log_name: str, meta: dict):
        self.id = uuid.uuid4().hex[:10]
        self.kind = kind
        self.meta = meta
        self.started = time.time()
        self.stopped = False
        self.log = RUNS_DIR / f"{log_name}.log"
        handle = open(self.log, "w")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-m", *args],
            stdout=handle, stderr=subprocess.STDOUT, cwd=ROOT,
        )

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    def stop(self):
        if self.running:
            self.stopped = True
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def state(self) -> str:
        if self.running:
            return "running"
        if self.stopped:
            return "stopped"
        return "finished" if self.proc.returncode == 0 else "failed"


JOBS: dict[str, Job] = {}
COUNTER: dict = {"proc": None, "session_id": None, "stopped": False}


def _counter_running() -> bool:
    p = COUNTER["proc"]
    return p is not None and p.poll() is None


def _stop_counter():
    p = COUNTER["proc"]
    if p is not None and p.poll() is None:
        COUNTER["stopped"] = True
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


def _start_counter(extra: list[str]) -> str:
    _stop_counter()
    session_id = uuid.uuid4().hex[:12]
    log = open(COUNTER_LOG, "w")
    COUNTER["proc"] = subprocess.Popen(
        [sys.executable, str(COUNTER_SCRIPT), "--api", API_URL, "--session-id", session_id, *extra],
        stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
    )
    COUNTER["session_id"] = session_id
    COUNTER["stopped"] = False
    return session_id


# ---------------------------------------------------------------------------
# Counter
# ---------------------------------------------------------------------------
@router.get("/counter/status")
def counter_status():
    p = COUNTER["proc"]
    if p is None:
        state = "idle"
    elif p.poll() is None:
        state = "running"
    elif COUNTER["stopped"]:
        state = "stopped"
    else:
        state = "finished" if p.returncode == 0 else "failed"
    return {
        "state": state,
        "session_id": COUNTER["session_id"],
        "log": log_tail(COUNTER_LOG, 12) if state == "failed" else "",
    }


@router.post("/counter/start")
async def counter_start(
    source: str = Form("webcam"),
    camera: int = Form(0),
    line_pct: int = Form(60),
    model: str = Form("yolo26s.pt"),
    video: UploadFile | None = File(None),
):
    args = ["--line-pct", str(line_pct), "--model", Path(model).name]
    if source == "webcam":
        args = ["--source", "webcam", "--camera", str(camera), *args]
    else:
        if video is None or not video.filename:
            raise HTTPException(400, "Choose a video file first.")
        UPLOAD_DIR.mkdir(exist_ok=True)
        saved = UPLOAD_DIR / f"{uuid.uuid4().hex}{Path(video.filename).suffix.lower()}"
        with open(saved, "wb") as f:
            while chunk := await video.read(1024 * 1024):
                f.write(chunk)
        args = ["--source", "video", "--path", str(saved), *args, "--delete-when-done"]
    return {"session_id": _start_counter(args)}


@router.post("/counter/stop")
def counter_stop():
    _stop_counter()
    return {"ok": True}


# ---------------------------------------------------------------------------
# Models & metrics
# ---------------------------------------------------------------------------
@router.get("/models")
def list_models(include_undownloaded: bool = False):
    return {"models": [_public_model(m) for m in registry.list_models(include_undownloaded)]}


@router.get("/models/pretrained")
def pretrained_reference():
    have = {m["name"] for m in registry.list_models() if m["kind"] == "pretrained"}
    return {"models": [{"name": n, **r, "downloaded": n in have} for n, r in registry.PRETRAINED.items()]}


@router.get("/metrics/summary")
def metrics_summary():
    df = registry.read_summary()
    if df.empty:
        return {"rows": []}
    rows = [{k: _clean(v) for k, v in r.items()} for r in df.to_dict(orient="records")]
    return {"rows": rows}


@router.get("/models/{name}")
def model_detail(name: str):
    m = _model_or_404(name)
    data = _public_model(m)
    plots = {}
    for ev in m["evals"]:
        d = METRICS_DIR / name / ev.get("plots_dir", "")
        plots[ev["_file"]] = (
            sorted(f.name for f in d.glob("*") if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
            if ev.get("plots_dir") and d.is_dir() else []
        )
    data["plots"] = plots
    data["has_training_png"] = (METRICS_DIR / name / "training" / "results.png").exists()
    return data


@router.get("/models/{name}/training")
def model_training(name: str):
    _model_or_404(name)
    csv = METRICS_DIR / name / "training" / "results.csv"
    if not csv.exists():
        return {"rows": []}
    import pandas as pd
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    return {"rows": [{k: _clean(v) for k, v in r.items()} for r in df.to_dict(orient="records")]}


@router.get("/models/{name}/plot/{plots_dir}/{filename}")
def model_plot(name: str, plots_dir: str, filename: str):
    path = METRICS_DIR / _safe_name(name) / _safe_name(plots_dir) / _safe_name(filename)
    if not path.is_file():
        raise HTTPException(404, "Plot not found")
    return FileResponse(path)


@router.get("/models/{name}/training-image")
def model_training_image(name: str):
    path = METRICS_DIR / _safe_name(name) / "training" / "results.png"
    if not path.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(path)


@router.get("/models/{name}/weights")
def model_weights(name: str):
    m = _model_or_404(name)
    return FileResponse(MODELS_DIR / m["file"], filename=m["file"])


@router.delete("/models/{name}")
def model_delete(name: str):
    m = _model_or_404(name)
    if m["kind"] == "pretrained":
        raise HTTPException(400, "Pretrained base models cannot be deleted here.")
    registry.delete_model(name)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
@router.get("/datasets")
def datasets_list():
    return {"datasets": datasets.list_datasets()}


@router.get("/datasets/{name}")
def dataset_info(name: str):
    _safe_name(name)
    if name not in datasets.list_datasets():
        raise HTTPException(404, "Dataset not found")
    return datasets.inspect_dataset(datasets.dataset_yaml(name))


@router.post("/datasets/upload")
async def dataset_upload(file: UploadFile = File(...), name: str = Form(...), overwrite: bool = Form(False)):
    tmp = RUNS_DIR / f"upload_{uuid.uuid4().hex}.zip"
    with open(tmp, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)
    try:
        return datasets.prepare_dataset(tmp, name, overwrite=overwrite)
    except FileExistsError as e:
        raise HTTPException(409, f"{e} Tick 'Replace it' or choose another name.")
    except Exception as e:
        raise HTTPException(400, f"Could not use this zip: {e}")
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Fine-tune and evaluate jobs
# ---------------------------------------------------------------------------
class TrainRequest(BaseModel):
    dataset: str
    base: str                      # file name, e.g. yolo26s.pt
    name: str
    epochs: int = 50
    imgsz: int = 640
    batch: int = 8
    patience: int = 20
    workers: int = 2
    device: str = "auto"
    freeze: int = 0


class EvaluateRequest(BaseModel):
    dataset: str
    split: str
    models: list[str]
    imgsz: int | None = None


@router.post("/jobs/train")
def start_train(req: TrainRequest):
    if req.dataset not in datasets.list_datasets():
        raise HTTPException(404, "Dataset not found")
    info = datasets.inspect_dataset(datasets.dataset_yaml(req.dataset))
    if info["problems"]:
        raise HTTPException(400, "Fix the dataset problems before training.")
    base = next((m for m in registry.list_models(include_undownloaded=True) if m["file"] == Path(req.base).name), None)
    if base is None:
        raise HTTPException(404, "Base model not found")
    if base["task"] == "segment" and info["task"] == "detect":
        raise HTTPException(400, "A segmentation model needs polygon labels; this dataset has boxes only.")
    name = registry.slugify(req.name)
    args = ["ml.train", "--data", info["yaml"], "--base", base["file"], "--name", name,
            "--epochs", str(req.epochs), "--imgsz", str(req.imgsz), "--batch", str(req.batch),
            "--patience", str(req.patience), "--workers", str(req.workers)]
    if req.device != "auto":
        args += ["--device", req.device]
    if req.freeze:
        args += ["--freeze", str(req.freeze)]
    job = Job("train", args, f"train_{name}", {"name": name, "epochs": req.epochs, "dataset": req.dataset})
    JOBS[job.id] = job
    return {"id": job.id}


@router.post("/jobs/evaluate")
def start_evaluate(req: EvaluateRequest):
    if req.dataset not in datasets.list_datasets():
        raise HTTPException(404, "Dataset not found")
    info = datasets.inspect_dataset(datasets.dataset_yaml(req.dataset))
    if info["problems"]:
        raise HTTPException(400, "Fix the dataset problems first.")
    if not req.models:
        raise HTTPException(400, "Choose at least one model.")
    args = ["ml.evaluate", "--models", *[_safe_name(m) for m in req.models],
            "--data", info["yaml"], "--split", req.split]
    if req.imgsz:
        args += ["--imgsz", str(req.imgsz)]
    job = Job("evaluate", args, f"eval_{int(time.time())}",
              {"models": req.models, "split": req.split, "dataset": req.dataset})
    JOBS[job.id] = job
    return {"id": job.id}


@router.get("/evaluate/candidates")
def evaluate_candidates(dataset: str):
    _safe_name(dataset)
    if dataset not in datasets.list_datasets():
        raise HTTPException(404, "Dataset not found")
    info = datasets.inspect_dataset(datasets.dataset_yaml(dataset))
    ok, skipped = [], []
    for m in registry.list_models():
        possible, why = can_score(m, info)
        (ok if possible else skipped).append({"name": m["name"], "kind": m["kind"], "reason": why})
    return {"ok": ok, "skipped": skipped}


def _final_model_name(job: Job) -> str:
    try:
        for line in reversed(job.log.read_text(errors="replace").splitlines()):
            if line.startswith("RESULT "):
                return json.loads(line[len("RESULT "):])["model"]
    except (OSError, ValueError, KeyError):
        pass
    return job.meta["name"]


@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    elapsed = int(time.time() - job.started)
    out = {"id": job.id, "kind": job.kind, "state": job.state(), "elapsed": elapsed,
           "meta": job.meta, "log": log_tail(job.log, 14)}

    if job.kind == "train":
        done, curve = 0, []
        csv = RUNS_DIR / "train" / job.meta["name"] / "results.csv"
        if csv.exists():
            try:
                import pandas as pd
                df = pd.read_csv(csv)
                df.columns = [c.strip() for c in df.columns]
                done = len(df)
                col = next((c for c in df.columns if c.startswith("metrics/mAP50-95")), None)
                if col:
                    curve = [{"epoch": i + 1, "map50_95": _clean(v)} for i, v in enumerate(df[col])]
            except Exception:
                pass
        out["epochs_done"], out["curve"] = done, curve
        if out["state"] == "finished":
            saved = _final_model_name(job)
            out["saved_as"] = saved
            evs = registry.load_evals(saved)
            out["eval"] = ({"split": evs[0]["split"], "dataset": evs[0]["dataset"], "metrics": evs[0]["metrics"]}
                           if evs else None)
    else:
        text = log_tail(job.log, 60)
        out["models_done"] = text.count("[eval] done:")
        out["failed"] = [ln.replace("[eval] FAILED: ", "") for ln in text.splitlines()
                         if ln.startswith("[eval] FAILED")]
        rows = []
        since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(job.started - 1))
        for n in job.meta["models"]:
            for ev in registry.load_evals(n):
                if (ev["dataset"] == job.meta["dataset"] and ev["split"] == job.meta["split"]
                        and ev["evaluated_at"] >= since):
                    m = ev["metrics"]
                    rows.append({"model": n, "precision": m.get("precision"), "recall": m.get("recall"),
                                 "map50": m.get("map50"), "map50_95": m.get("map50_95"),
                                 "inference_ms": (ev.get("speed") or {}).get("inference_ms")})
                    break
        out["rows"] = rows
    return out


@router.post("/jobs/{job_id}/stop")
def job_stop(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    job.stop()
    return {"ok": True}
