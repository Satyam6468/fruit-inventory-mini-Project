import pandas as pd
import streamlit as st

from ml import registry
from ml.paths import METRICS_DIR, MODELS_DIR
from ml.ui import page_link

st.title("Models & Metrics")
st.caption(f"Every model lives in `{MODELS_DIR.name}/`; its accuracy and speed numbers live in "
           f"`{METRICS_DIR.name}/<model name>/`. A model you fine-tune appears here automatically.")

models = registry.list_models()
custom = [m for m in models if m["kind"] != "pretrained"]

# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------
st.subheader("Compare models")
summary = registry.read_summary()

if summary.empty:
    st.info("No evaluations yet. Fine-tune a model (it is evaluated automatically when training ends) "
            "or run the Evaluate page on models you already have.")
    cols = st.columns(2)
    with cols[0]:
        page_link("views/fine_tune.py", "Go to Fine-tune")
    with cols[1]:
        page_link("views/evaluate.py", "Go to Evaluate")
else:
    summary["dataset / split"] = summary["dataset"].astype(str) + " / " + summary["split"].astype(str)
    options = summary["dataset / split"].value_counts().index.tolist()
    pick = st.selectbox(
        "Compare on", options,
        help="Models are only comparable when they were scored on the same dataset and split.",
    )
    view = summary[summary["dataset / split"] == pick].copy()
    view = view.sort_values("map50_95", ascending=False)

    table = pd.DataFrame({
        "Model": view["model"],
        "Type": view["type"],
        "Precision %": (view["precision"] * 100).round(1),
        "Recall %": (view["recall"] * 100).round(1),
        "mAP50 %": (view["map50"] * 100).round(1),
        "mAP50-95 %": (view["map50_95"] * 100).round(1),
        "Mask mAP50-95 %": (view["mask_map50_95"] * 100).round(1),
        "ms / image": view["inference_ms"].round(1),
        "Size MB": view["size_mb"],
        "Params M": view["params_m"],
        "Images": view["images"],
        "Evaluated": view["evaluated_at"],
    })
    if table["Mask mAP50-95 %"].isna().all():
        table = table.drop(columns=["Mask mAP50-95 %"])
    st.dataframe(table, hide_index=True)

    best = view.iloc[0]
    st.caption(f"Highest box mAP50-95 on {pick}: **{best['model']}** ({best['map50_95'] * 100:.1f}%). "
               "Accuracy is not everything: a model that is 1–2 points better but several times slower may "
               "not keep up with your conveyor.")

    metric = st.selectbox("Chart", ["map50_95", "map50", "precision", "recall", "inference_ms"],
                          format_func=lambda k: {"map50_95": "mAP50-95", "map50": "mAP50", "precision": "Precision",
                                                 "recall": "Recall", "inference_ms": "Inference ms / image"}[k])
    chart = view.set_index("model")[metric].dropna()
    if not chart.empty:
        st.bar_chart(chart)

    with st.expander("Raw file: metrics/summary.csv"):
        st.dataframe(summary.drop(columns=["dataset / split"]), hide_index=True)

# ---------------------------------------------------------------------------
# One model in detail
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Model details")

if not custom:
    st.info("You have no fine-tuned models yet. They will show up here after training.")
else:
    by_name = {m["name"]: m for m in custom}
    name = st.selectbox("Model", list(by_name), format_func=lambda n: registry.describe(by_name[n]))
    m = by_name[name]
    info = m["info"]

    a, b, c = st.columns(3)
    a.metric("Type", m["kind"])
    b.metric("Task", m["task"] or "?")
    c.metric("File size", f"{m['size_mb']} MB")
    detail = {
        "Base model": info.get("base_model"), "Trained on dataset": info.get("dataset"),
        "Classes": ", ".join(m["classes"] or []) or None,
        "Epochs (run / requested)": f"{info.get('epochs_run')} / {info.get('epochs')}" if info.get("epochs") else None,
        "Image size": info.get("imgsz"), "Training time": f"{info['training_minutes']} min" if info.get("training_minutes") else None,
        "Train / val images": f"{info.get('train_images')} / {info.get('val_images')}" if info.get("train_images") is not None else None,
        "Created": m["created_at"], "Weights file": f"{MODELS_DIR.name}/{m['file']}",
    }
    st.table(pd.DataFrame([(k, str(v)) for k, v in detail.items() if v not in (None, "")],
                          columns=["Item", "Value"]).set_index("Item"))

    evals = m["evals"]
    if not evals:
        st.info("No evaluation recorded for this model yet. Use the Evaluate page.")
    else:
        labels = {e["_file"]: f"{e['dataset']} / {e['split']}  ({e['evaluated_at']})" for e in evals}
        file = st.selectbox("Evaluation", list(labels), format_func=labels.get)
        ev = next(e for e in evals if e["_file"] == file)
        met = ev["metrics"]

        t = st.columns(5)
        for col, (label, key) in zip(t, [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"),
                                         ("mAP50", "map50"), ("mAP50-95", "map50_95")]):
            col.metric(label, f"{met[key] * 100:.1f}%" if met.get(key) is not None else "—")
        if met.get("mask_map50_95") is not None:
            t2 = st.columns(5)
            for col, (label, key) in zip(t2, [("Mask precision", "mask_precision"), ("Mask recall", "mask_recall"),
                                             ("", None), ("Mask mAP50", "mask_map50"), ("Mask mAP50-95", "mask_map50_95")]):
                if key:
                    col.metric(label, f"{met[key] * 100:.1f}%" if met.get(key) is not None else "—")
        st.caption(f"{ev['images']} images, image size {ev['imgsz']}, "
                   f"{(ev.get('speed') or {}).get('inference_ms')} ms inference per image on the machine that ran it.")

        tab_class, tab_plots, tab_train = st.tabs(["Per class", "Plots", "Training curves"])

        with tab_class:
            for kind, rows in (ev.get("per_class") or {}).items():
                if rows:
                    st.markdown(f"**{kind.capitalize()} metrics per class**")
                    df = pd.DataFrame(rows).rename(columns={"map50": "mAP50", "map50_95": "mAP50-95"})
                    for col in ("precision", "recall", "mAP50", "mAP50-95"):
                        df[col] = (df[col] * 100).round(1)
                    st.dataframe(df, hide_index=True)
            if not any((ev.get("per_class") or {}).values()):
                st.info("No per-class numbers were recorded.")

        with tab_plots:
            plots = METRICS_DIR / name / ev.get("plots_dir", "")
            files = sorted(plots.glob("*")) if plots.is_dir() else []
            if not files:
                st.info("No plots were saved for this evaluation.")
            for f in files:
                try:
                    st.image(str(f), caption=f.name)
                except Exception:
                    st.caption(f"Could not display {f.name}")

        with tab_train:
            csv = METRICS_DIR / name / "training" / "results.csv"
            if csv.exists():
                df = pd.read_csv(csv)
                df.columns = [c.strip() for c in df.columns]
                x = df["epoch"] if "epoch" in df else df.index
                maps = [c for c in df.columns if c.startswith("metrics/mAP")]
                losses = [c for c in df.columns if c.startswith("val/") and c.endswith("loss")]
                if maps:
                    st.markdown("**Validation mAP per epoch**")
                    st.line_chart(df.set_index(x)[maps])
                if losses:
                    st.markdown("**Validation loss per epoch**")
                    st.line_chart(df.set_index(x)[losses])
                png = csv.with_name("results.png")
                if png.exists():
                    try:
                        st.image(str(png), caption="Ultralytics training summary")
                    except Exception:
                        st.caption("Could not display results.png")
            else:
                st.info("No training curves stored for this model.")

    st.markdown("**Manage**")
    mc1, mc2 = st.columns(2)
    with mc1:
        weights = MODELS_DIR / m["file"]
        if weights.stat().st_size < 300 * 1024 ** 2:
            st.download_button("Download weights (.pt)", weights.read_bytes(), file_name=m["file"])
    with mc2:
        with st.popover("Delete this model"):
            st.write(f"Removes `{m['file']}`, its details and its metrics folder. This cannot be undone.")
            if st.button("Yes, delete", key=f"del_{name}", type="primary"):
                registry.delete_model(name)
                st.rerun()

# ---------------------------------------------------------------------------
# Pretrained references
# ---------------------------------------------------------------------------
st.divider()
with st.expander("Pretrained base models (COCO benchmark — not accuracy on your fruit)"):
    have = {m["name"] for m in models if m["kind"] == "pretrained"}
    rows = [{"Model": r["title"], "Task": r["task"], "COCO box mAP %": r["box_map"], "COCO mask mAP %": r["mask_map"],
             "Profile": r["profile"], "In models/": "yes" if n in have else "no (downloads on first use)"}
            for n, r in registry.PRETRAINED.items()]
    st.dataframe(rows, hide_index=True)
