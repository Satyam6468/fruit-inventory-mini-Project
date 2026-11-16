"""Small Streamlit helpers shared by the Fine-tune, Evaluate and Models pages."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import streamlit as st

from . import datasets, registry
from .paths import ROOT, RUNS_DIR


# ---------------------------------------------------------------------------
# Background jobs (training / evaluation run as separate processes)
# ---------------------------------------------------------------------------
def start_job(args: list[str], log_name: str) -> tuple[subprocess.Popen, Path]:
    """Run `python -m ml.<...>` from the project root, writing its output to runs/<log_name>.log."""
    log_path = RUNS_DIR / f"{log_name}.log"
    log = open(log_path, "w")
    proc = subprocess.Popen([sys.executable, "-u", "-m", *args], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    return proc, log_path


def job_running(proc) -> bool:
    return proc is not None and proc.poll() is None


def stop_job(proc):
    if job_running(proc):
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def log_tail(log_path, lines: int = 15) -> str:
    """Last few lines of a log. Progress bars rewrite the same line with \\r, so split on both."""
    try:
        text = Path(log_path).read_text(errors="replace")[-8000:]
    except OSError:
        return ""
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)   # strip colour codes
    parts = [p.strip() for p in re.split(r"[\r\n]+", text) if p.strip()]
    return "\n".join(parts[-lines:])


# ---------------------------------------------------------------------------
# Dataset picker: upload a zip, or reuse one already in datasets/
# ---------------------------------------------------------------------------
def show_dataset_report(info: dict):
    st.markdown(f"**Dataset `{info['name']}`**  |  task: **{info['task']}**  |  "
                f"{len(info['classes'])} classes: {', '.join(info['classes']) or '—'}")
    rows = []
    for split, s in info["splits"].items():
        rows.append({"split": split, "images": s["images"], "labelled": s["labelled"],
                     "objects": s["objects"],
                     **{f"n_{c}": s["per_class"].get(c, 0) for c in info["classes"]}})
    if rows:
        st.dataframe(rows, hide_index=True)
    for p in info["problems"]:
        st.error(p)
    for w in info["warnings"]:
        st.warning(w)


def dataset_picker(key: str, label: str = "Dataset") -> dict | None:
    """Returns inspect_dataset() info for the chosen dataset, or None."""
    existing = datasets.list_datasets()
    tab_existing, tab_upload = st.tabs([f"Use a dataset already in datasets/ ({len(existing)})", "Upload a .zip"])

    with tab_existing:
        if existing:
            choice = st.selectbox(label, existing, key=f"{key}_existing")
            if st.button("Use this dataset", key=f"{key}_use"):
                st.session_state[f"{key}_selected"] = choice
        else:
            st.info("No datasets yet. Upload a .zip in the next tab.")

    with tab_upload:
        st.caption("YOLO format: a data.yaml plus images/ and labels/ folders (train, val, optional test). "
                   "Roboflow 'YOLO' exports work as they are.")
        up = st.file_uploader("Dataset zip", type=["zip"], key=f"{key}_zip")
        default_name = registry.slugify(Path(up.name).stem) if up else ""
        name = st.text_input("Save as", value=default_name, key=f"{key}_saveas_{default_name}")
        overwrite = st.checkbox("Replace it if a dataset with this name already exists", key=f"{key}_over")
        if st.button("Extract and check", key=f"{key}_extract", disabled=up is None or not name.strip()):
            with st.spinner("Extracting..."):
                try:
                    info = datasets.prepare_dataset(up, name, overwrite=overwrite)
                    st.session_state[f"{key}_selected"] = info["name"]
                    st.success(f"Saved to datasets/{info['name']}/")
                except FileExistsError as e:
                    st.error(f"{e} Tick 'Replace it' or choose another name.")
                except Exception as e:
                    st.error(f"Could not use this zip: {e}")

    selected = st.session_state.get(f"{key}_selected")
    if not selected or selected not in datasets.list_datasets():
        return None
    st.divider()
    info = datasets.inspect_dataset(datasets.dataset_yaml(selected))
    show_dataset_report(info)
    return info


def page_link(path: str, label: str):
    """st.page_link only works when the page is registered with st.navigation; skip quietly otherwise."""
    try:
        st.page_link(path, label=label)
    except Exception:
        pass
