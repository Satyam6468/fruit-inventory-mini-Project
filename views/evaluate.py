import time

import pandas as pd
import streamlit as st

from ml import registry
from ml.evaluate import can_score
from ml.paths import METRICS_DIR
from ml.ui import dataset_picker, job_running, log_tail, page_link, start_job, stop_job

st.title("Evaluate models")
st.caption(f"Score models on a labelled dataset. Results are saved to `{METRICS_DIR.name}/<model name>/` and "
           "compared on the Models & Metrics page.")
st.info("For an honest comparison, test every model on the **same** images that none of them were trained on "
        "(ideally photos from a different session than the training set). Upload that as its own dataset zip, "
        "with the images in a `test` (or `val`) split.")

job = st.session_state.get("eval_job")
running = bool(job) and job_running(job["proc"])

# ---------------------------------------------------------------------------
# 1. Dataset
# ---------------------------------------------------------------------------
st.subheader("1. Test dataset")
dataset = dataset_picker("ev", "Test dataset")

# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
st.subheader("2. Models to test")
split = None
selected = []
if dataset is None:
    st.write("Choose a dataset first.")
else:
    splits = [s for s in ("test", "val", "train") if s in dataset["splits"]]
    split = st.radio("Split", splits, horizontal=True,
                     help="'test' is best. 'train' only shows how well a model memorised its training images.")
    if split == "train":
        st.warning("Scoring on the training split flatters models that were trained on it.")

    ok, skipped = [], []
    for m in registry.list_models():
        possible, why = can_score(m, dataset)
        if possible:
            ok.append(m["name"])
        else:
            skipped.append((m["name"], why))

    if not ok:
        st.warning("No model in models/ can be scored on this dataset yet. Fine-tune one on the Fine-tune page, "
                   "or download pretrained models (python -m ml.download_models).")
    selected = st.multiselect("Models", ok, default=ok)
    if any(n in registry.PRETRAINED for n in selected):
        st.caption("Pretrained COCO models are scored on your classes only: their 80 classes are matched to yours "
                   "by name (apple, banana, ...), and everything else they detect is ignored.")
    if skipped:
        with st.expander(f"{len(skipped)} model(s) can't be scored on this dataset"):
            for n, why in skipped:
                st.write(f"`{n}` — {why}")

    own_size = st.checkbox("Use each model's own training image size", value=True)
    imgsz = None
    if not own_size:
        imgsz = st.select_slider("Image size for all models", options=[320, 416, 512, 640, 800, 960, 1280], value=640)

    if dataset["problems"]:
        st.error("Fix the dataset problems above first.")

    if st.button("▶ Run evaluation", type="primary",
                 disabled=not selected or running or bool(dataset["problems"])):
        args = ["ml.evaluate", "--models", *selected, "--data", dataset["yaml"], "--split", split]
        if imgsz:
            args += ["--imgsz", str(imgsz)]
        proc, log_path = start_job(args, f"eval_{int(time.time())}")
        st.session_state.eval_job = {"proc": proc, "log": log_path, "models": selected, "split": split,
                                     "dataset": dataset["name"], "started": time.time(), "stopped": False}
        st.rerun()

# ---------------------------------------------------------------------------
# 3. Results
# ---------------------------------------------------------------------------
st.subheader("3. Results")


@st.fragment(run_every=2)
def results():
    job = st.session_state.get("eval_job")
    if not job:
        st.write("No evaluation started in this session.")
        return
    proc = job["proc"]
    log = log_tail(job["log"], 40)
    done = log.count("[eval] done:")
    failed = [ln for ln in log.splitlines() if ln.startswith("[eval] FAILED")]

    if job_running(proc):
        st.markdown(f"**Evaluating** on `{job['dataset']}` / {job['split']}")
        st.progress(done / len(job["models"]), text=f"{done} of {len(job['models'])} models done")
        if st.button("■ Stop", key="stop_eval"):
            job["stopped"] = True
            stop_job(proc)
    elif job["stopped"]:
        st.warning("Evaluation was stopped.")
    else:
        if failed:
            st.warning(f"{len(failed)} model(s) could not be evaluated:")
            for ln in failed:
                st.write("- " + ln.replace("[eval] FAILED: ", ""))
        if done:
            st.success(f"Evaluated {done} model(s). Saved in {METRICS_DIR.name}/.")

    rows = []
    for n in job["models"]:
        for ev in registry.load_evals(n):
            if ev["dataset"] == job["dataset"] and ev["split"] == job["split"] and ev["evaluated_at"] >= \
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(job["started"] - 1)):
                m = ev["metrics"]
                rows.append({"Model": n,
                             "Precision %": round(m["precision"] * 100, 1) if m.get("precision") is not None else None,
                             "Recall %": round(m["recall"] * 100, 1) if m.get("recall") is not None else None,
                             "mAP50 %": round(m["map50"] * 100, 1) if m.get("map50") is not None else None,
                             "mAP50-95 %": round(m["map50_95"] * 100, 1) if m.get("map50_95") is not None else None,
                             "ms / image": ev["speed"].get("inference_ms")})
                break
    if rows:
        df = pd.DataFrame(rows).sort_values("mAP50-95 %", ascending=False)
        st.dataframe(df, hide_index=True)
        if not job_running(proc):
            page_link("views/models.py", "Open full comparison and plots in Models & Metrics")
    if job_running(proc) or (proc.returncode not in (0, None) and not rows):
        st.code(log)


results()
