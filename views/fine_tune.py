import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from ml import registry
from ml.paths import METRICS_DIR, MODELS_DIR, RUNS_DIR
from ml.ui import dataset_picker, job_running, log_tail, page_link, start_job, stop_job

st.title("Fine-tune a model")
st.caption(f"Train on your own fruit images. The finished model is saved to `{MODELS_DIR.name}/` and its accuracy "
           f"to `{METRICS_DIR.name}/` automatically.")
st.info("Training needs a computer with `ultralytics` installed, ideally with an NVIDIA GPU. "
        "It runs on the machine that runs this dashboard, so it will not work on Render's free tier.")

job = st.session_state.get("train_job")
running = bool(job) and job_running(job["proc"])

# ---------------------------------------------------------------------------
# 1. Dataset
# ---------------------------------------------------------------------------
st.subheader("1. Dataset")
dataset = dataset_picker("ft")

# ---------------------------------------------------------------------------
# 2. Settings
# ---------------------------------------------------------------------------
st.subheader("2. Settings")

models = registry.list_models(include_undownloaded=True)
base_models = [m for m in models]
by_name = {m["name"]: m for m in base_models}
want_seg = dataset is None or dataset["task"] != "detect"
default_base = "yolo26s-seg" if (want_seg and "yolo26s-seg" in by_name) else ("yolo26s" if "yolo26s" in by_name else list(by_name)[0])

base_name = st.selectbox(
    "Start from", list(by_name), index=list(by_name).index(default_base),
    format_func=lambda n: f"{n}  ({by_name[n]['kind']}, {by_name[n]['task'] or 'task unknown'})"
                          + ("" if by_name[n]["downloaded"] else "  — downloads on first use"),
    help="A pretrained model, or one you already fine-tuned (to keep improving it with more data).",
)
base = by_name[base_name]

compat_problem = None
if dataset and base["task"] == "segment" and dataset["task"] == "detect":
    compat_problem = ("This base model is a segmentation model but the dataset only has bounding-box labels. "
                      "Choose a detection model (names without '-seg').")
if compat_problem:
    st.error(compat_problem)
elif dataset and base["task"] == "detect" and dataset["task"] == "segment":
    st.warning("The dataset has polygon labels but this is a detection model: it will learn from the boxes only "
               "and will not produce masks.")

c1, c2, c3 = st.columns(3)
epochs = c1.number_input("Epochs", 1, 1000, 50, help="Training stops earlier if validation stops improving (patience).")
imgsz = c2.select_slider("Image size", options=[320, 416, 512, 640, 800, 960, 1280], value=640,
                         help="Bigger helps small fruit but needs much more GPU memory.")
batch = c3.number_input("Batch size", 1, 128, 8, help="Lower it if you run out of GPU memory.")

default_name = registry.slugify(f"{dataset['name']}_{base_name}") if dataset else ""
name = st.text_input("Name for the new model", value=default_name, key=f"ft_modelname_{default_name}",
                     help="Saved as models/<name>.pt. If the name exists, _v2, _v3 ... is added.")

with st.expander("Advanced"):
    a1, a2, a3 = st.columns(3)
    patience = a1.number_input("Patience (epochs)", 1, 500, 20)
    device = a2.selectbox("Device", ["auto", "cpu", "0"], help="'0' is the first NVIDIA GPU.")
    workers = a3.number_input("Data workers", 0, 16, 2, help="Set 0 if training crashes on Windows.")
    freeze = st.number_input("Freeze first N layers (0 = none)", 0, 50, 0,
                             help="Can help on very small datasets.")

blocked = (dataset is None or bool(dataset["problems"]) or bool(compat_problem)
           or not name.strip() or running)
if dataset and dataset["problems"]:
    st.error("Fix the dataset problems above before training.")

if st.button("▶ Start fine-tuning", type="primary", disabled=blocked):
    args = ["ml.train", "--data", str(Path(dataset["yaml"])), "--base", base["file"],
            "--name", registry.slugify(name), "--epochs", str(int(epochs)), "--imgsz", str(int(imgsz)),
            "--batch", str(int(batch)), "--patience", str(int(patience)), "--workers", str(int(workers))]
    if device != "auto":
        args += ["--device", device]
    if freeze:
        args += ["--freeze", str(int(freeze))]
    proc, log_path = start_job(args, f"train_{registry.slugify(name)}")
    st.session_state.train_job = {"proc": proc, "log": log_path, "name": registry.slugify(name),
                                  "epochs": int(epochs), "started": time.time(), "stopped": False}
    st.rerun()

# ---------------------------------------------------------------------------
# 3. Progress
# ---------------------------------------------------------------------------
st.subheader("3. Progress")
st.caption("You can switch pages or refresh the browser: training keeps running, and the finished model "
           "appears on the Models & Metrics page.")


def final_model_name(job) -> str:
    """The name the model was actually saved under (a _v2 suffix is added if the name was taken)."""
    try:
        for line in reversed(Path(job["log"]).read_text(errors="replace").splitlines()):
            if line.startswith("RESULT "):
                return json.loads(line[len("RESULT "):])["model"]
    except (OSError, ValueError, KeyError):
        pass
    return job["name"]


@st.fragment(run_every=2)
def progress():
    job = st.session_state.get("train_job")
    if not job:
        st.write("No training started in this session.")
        return
    proc = job["proc"]
    elapsed = int(time.time() - job["started"])
    mins = f"{elapsed // 60}m {elapsed % 60:02d}s"

    csv = RUNS_DIR / "train" / job["name"] / "results.csv"
    done_epochs = 0
    df = None
    if csv.exists():
        try:
            df = pd.read_csv(csv)
            df.columns = [c.strip() for c in df.columns]
            done_epochs = len(df)
        except Exception:
            df = None

    if job_running(proc):
        st.markdown(f"**Training `{job['name']}`** — running for {mins}")
        st.progress(min(done_epochs / job["epochs"], 1.0), text=f"Epoch {done_epochs} of {job['epochs']}")
        if st.button("■ Stop training", key="stop_train"):
            job["stopped"] = True
            stop_job(proc)
    elif job["stopped"]:
        st.warning("Training was stopped. No model was saved.")
    elif proc.returncode == 0:
        saved_as = final_model_name(job)
        st.success(f"Finished in {mins}. Saved as `{MODELS_DIR.name}/{saved_as}.pt`.")
        ev = registry.load_evals(saved_as)
        if ev:
            m = ev[0]["metrics"]
            cols = st.columns(4)
            cols[0].metric("mAP50-95", f"{m['map50_95'] * 100:.1f}%" if m.get("map50_95") is not None else "—")
            cols[1].metric("mAP50", f"{m['map50'] * 100:.1f}%" if m.get("map50") is not None else "—")
            cols[2].metric("Precision", f"{m['precision'] * 100:.1f}%" if m.get("precision") is not None else "—")
            cols[3].metric("Recall", f"{m['recall'] * 100:.1f}%" if m.get("recall") is not None else "—")
            st.caption(f"Measured on the '{ev[0]['split']}' split of '{ev[0]['dataset']}'.")
        else:
            st.warning("The model was saved, but its automatic evaluation did not finish. "
                       "Run it from the Evaluate page. End of the log:")
            st.code(log_tail(job["log"], 8))
        page_link("views/models.py", "See it in Models & Metrics")
    else:
        st.error("Training failed. Last lines of the log:")

    if df is not None and not df.empty:
        maps = [c for c in df.columns if c.startswith("metrics/mAP50-95")]
        if maps:
            st.markdown("Validation mAP50-95 per epoch")
            st.line_chart(df[maps].reset_index(drop=True))
    tail = log_tail(job["log"], 14)
    if tail and (job_running(proc) or (proc.returncode not in (0, None) and not job["stopped"])):
        st.code(tail)


progress()
