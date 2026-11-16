import subprocess
import sys
import uuid
from pathlib import Path

import requests
import streamlit as st

from ml import registry
from ml.paths import ROOT as HERE
from ml.ui import page_link

BASE_URL = "http://127.0.0.1:8000"
COUNTER_SCRIPT = HERE / "fruit_counter.py"
UPLOAD_DIR = HERE / "uploads"
COUNTER_LOG = HERE / "counter.log"

st.title("Fruit Inventory Dashboard")


def api_get(path, **params):
    return requests.get(f"{BASE_URL}{path}", params=params, timeout=2).json()


# ---------------------------------------------------------
# Counter process helpers (the counter opens in its own window)
# ---------------------------------------------------------
def counter_running():
    proc = st.session_state.get("proc")
    return proc is not None and proc.poll() is None


def stop_counter():
    proc = st.session_state.get("proc")
    if proc is not None and proc.poll() is None:
        st.session_state.stopped_by_user = True
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def start_counter(extra_args):
    stop_counter()
    session_id = uuid.uuid4().hex[:12]
    log = open(COUNTER_LOG, "w")
    st.session_state.proc = subprocess.Popen(
        [sys.executable, str(COUNTER_SCRIPT),
         "--api", BASE_URL, "--session-id", session_id, *extra_args],
        stdout=log, stderr=subprocess.STDOUT, cwd=HERE,
    )
    st.session_state.session_id = session_id
    st.session_state.stopped_by_user = False


def log_tail(lines=12):
    try:
        return "\n".join(COUNTER_LOG.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


if st.button("Refresh"):
    st.rerun()

try:
    stock = api_get("/stock")["stock"]
except requests.exceptions.RequestException:
    st.error("Could not connect to the backend. Is it running?")
    st.stop()

# ---------------------------------------------------------
# Open the fruit counter
# ---------------------------------------------------------
st.subheader("Fruit Counter")
st.caption("Counting opens in a separate window on this computer. "
           "Counts are saved to the database and shown below.")

source = st.radio("Video source", ["Webcam", "Upload video"], horizontal=True)

uploaded, camera_index = None, 0
if source == "Webcam":
    camera_index = st.number_input(
        "Camera index", min_value=0, max_value=10, value=0, step=1,
        help="0 is the default camera. Try 1 or 2 for an external one.",
    )
else:
    uploaded = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv", "webm", "m4v"])

st.markdown("**Model**")
# Everything in models/ (your fine-tuned models first) plus the pretrained base models.
all_models = registry.list_models(include_undownloaded=True)
choices = [m for m in all_models if m["kind"] != "pretrained" or m["task"] == "segment" or m["downloaded"]]
by_name = {m["name"]: m for m in choices}
names = list(by_name)
default = "yolo26s-seg" if "yolo26s-seg" in by_name else names[0]
selected_name = st.selectbox(
    "Choose model", names, index=names.index(default),
    format_func=lambda n: registry.describe(by_name[n]),
    help="Fine-tuned models show the accuracy measured on your own dataset (see Models & Metrics). "
         "Pretrained models show Ultralytics' COCO benchmark, which is not accuracy on your fruit.",
)
model_info = by_name[selected_name]

metric_cols = st.columns(4)
ev = model_info.get("eval")
if model_info["kind"] == "pretrained":
    ref = model_info["reference"] or {}
    metric_cols[0].metric("Mask mAP (COCO)", f"{ref['mask_map']:.1f}%" if ref.get("mask_map") else "—")
    metric_cols[1].metric("Box mAP (COCO)", f"{ref['box_map']:.1f}%" if ref.get("box_map") else "—")
    metric_cols[2].metric("Profile", ref.get("profile", "—"))
    metric_cols[3].metric("Counts", "apple, banana, orange")
    st.caption(
        "COCO scores are generic benchmarks, not accuracy on your conveyor. To count other fruit, or to get a "
        "measured accuracy, fine-tune on your own images (Fine-tune page) and evaluate (Evaluate page)."
    )
elif ev:
    m = ev["metrics"]
    h = registry.headline(ev)
    metric_cols[0].metric((h[0][0].upper() + h[0][1:]) if h else "mAP", f"{h[1] * 100:.1f}%" if h else "—")
    metric_cols[1].metric("Precision", f"{m['precision'] * 100:.1f}%" if m.get("precision") is not None else "—")
    metric_cols[2].metric("Recall", f"{m['recall'] * 100:.1f}%" if m.get("recall") is not None else "—")
    ms = (ev.get("speed") or {}).get("inference_ms")
    metric_cols[3].metric("Inference", f"{ms:.0f} ms/img" if ms else "—")
    st.caption(f"Measured on dataset '{ev['dataset']}' ({ev['split']} split, {ev['images']} images). "
               f"Classes: {', '.join(model_info['classes'] or [])}.")
else:
    st.info("This model has not been evaluated yet. Run it on the Evaluate page to get accuracy numbers.")
    if model_info["classes"]:
        st.caption("Classes: " + ", ".join(model_info["classes"]))
page_link("views/models.py", "Open Models & Metrics")

line_pct = st.slider("Counting line position (% from top of frame)", 5, 95, 60)

b1, b2, _ = st.columns([2, 2, 6])
open_clicked = b1.button("▶ Open counter window", type="primary")
stop_clicked = b2.button("■ Stop counter")

if open_clicked:
    if source == "Upload video" and uploaded is None:
        st.warning("Choose a video file first.")
    elif source == "Webcam":
        start_counter(["--source", "webcam", "--camera", str(int(camera_index)),
                       "--line-pct", str(line_pct), "--model", model_info["file"]])
    else:
        UPLOAD_DIR.mkdir(exist_ok=True)
        saved = UPLOAD_DIR / f"{uuid.uuid4().hex}{Path(uploaded.name).suffix.lower()}"
        saved.write_bytes(uploaded.getvalue())
        start_counter(["--source", "video", "--path", str(saved),
                       "--line-pct", str(line_pct), "--model", model_info["file"], "--delete-when-done"])

if stop_clicked:
    stop_counter()


# ---------------------------------------------------------
# Live numbers: everything here is read from the database
# ---------------------------------------------------------
@st.fragment(run_every=1)
def live_numbers():
    proc = st.session_state.get("proc")
    if proc is None:
        st.markdown("**Status:** Counter not started")
    elif proc.poll() is None:
        st.markdown("**Status:** Counter window is open (press Q in it, or use Stop, to close)")
    elif st.session_state.get("stopped_by_user"):
        st.markdown("**Status:** Stopped")
    elif proc.returncode == 0:
        st.markdown("**Status:** Finished")
    else:
        st.error("The counter stopped with an error:")
        st.code(log_tail() or "(no output)")

    try:
        stock_data = api_get("/stock")
        session = api_get("/session/counts", session_id=st.session_state.get("session_id"))
    except requests.exceptions.RequestException:
        st.warning("Lost connection to the backend.")
        return

    st.markdown("**Inventory (from database)**")
    items = stock_data["stock"]
    for i in range(0, len(items), 4):
        cols = st.columns(4)
        for col, fruit in zip(cols, items[i:i + 4]):
            n = session["counts"].get(fruit["fruit"], 0)
            col.metric(fruit["fruit"].replace("_", " ").capitalize(), fruit["count"],
                       delta=f"+{n} this session" if n else None)

    for alert in stock_data["low_stock_alerts"]:
        fruit_name = alert.split(":")[1].split("(")[0].strip()
        st.warning(f"Low stock alert: Requisition required for {fruit_name}!")


live_numbers()

# ---------------------------------------------------------
# Dispatch
# ---------------------------------------------------------
st.divider()
st.subheader("Dispatch Fruit (Simulate a Sale)")

with st.form("dispatch_form"):
    fruit_choice = st.selectbox("Fruit", [item["fruit"] for item in stock])
    quantity = st.number_input("Quantity", min_value=1, value=1, step=1)
    submitted = st.form_submit_button("Dispatch")
    if submitted:
        try:
            res = requests.post(
                f"{BASE_URL}/dispatch",
                json={"fruit": fruit_choice, "quantity": quantity},
                timeout=2,
            )
            if res.status_code == 200:
                st.success(res.json()["message"])
                st.rerun()
            else:
                st.error(res.json()["detail"])
        except requests.exceptions.RequestException:
            st.error("Could not reach the backend to dispatch.")
