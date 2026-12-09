import { useEffect, useMemo, useState } from "react";
import { api, BASE_URL, pct } from "../api";
import { Alert, BarChart, DataTable, LineChart, Section, Stat, Tabs } from "../components/ui";

const r1 = (v) => (v === null || v === undefined ? "—" : (v * 100).toFixed(1));
const METRICS = [
  ["map50_95", "mAP50-95"], ["map50", "mAP50"], ["precision", "Precision"],
  ["recall", "Recall"], ["inference_ms", "Inference ms / image"],
];

function Compare({ goTo }) {
  const [rows, setRows] = useState(null);
  const [pickState, setPick] = useState("");
  const [metric, setMetric] = useState("map50_95");
  const [error, setError] = useState("");

  useEffect(() => {
    api("/metrics/summary").then((d) => {
      setRows(d.rows);
    }).catch((e) => setError(e.message));
  }, []);

  const options = useMemo(() => {
    const counts = {};
    (rows || []).forEach((r) => { const k = `${r.dataset} / ${r.split}`; counts[k] = (counts[k] || 0) + 1; });
    return Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
  }, [rows]);

  const pick = options.includes(pickState) ? pickState : options[0] || "";

  const view = useMemo(
    () => (rows || []).filter((r) => `${r.dataset} / ${r.split}` === pick)
                      .sort((a, b) => (b.map50_95 ?? -1) - (a.map50_95 ?? -1)),
    [rows, pick]
  );

  if (error) return <Alert kind="error">{error}</Alert>;
  if (rows === null) return <p className="muted">Loading...</p>;
  if (!rows.length) {
    return (
      <>
        <Alert kind="info">
          No evaluations yet. Fine-tune a model (it is evaluated automatically when training ends) or run the
          Evaluate page on models you already have.
        </Alert>
        <div className="actions">
          <button onClick={() => goTo("finetune")}>Go to Fine-tune</button>
          <button onClick={() => goTo("evaluate")}>Go to Evaluate</button>
        </div>
      </>
    );
  }

  const hasMask = view.some((r) => r.mask_map50_95 !== null && r.mask_map50_95 !== undefined);
  const columns = [
    { key: "model", label: "Model" }, { key: "type", label: "Type" },
    { key: "precision", label: "Precision %", render: (r) => r1(r.precision) },
    { key: "recall", label: "Recall %", render: (r) => r1(r.recall) },
    { key: "map50", label: "mAP50 %", render: (r) => r1(r.map50) },
    { key: "map50_95", label: "mAP50-95 %", render: (r) => r1(r.map50_95) },
    ...(hasMask ? [{ key: "mask_map50_95", label: "Mask mAP50-95 %", render: (r) => r1(r.mask_map50_95) }] : []),
    { key: "inference_ms", label: "ms / image", render: (r) => r.inference_ms?.toFixed(1) ?? "—" },
    { key: "size_mb", label: "Size MB" }, { key: "params_m", label: "Params M" },
    { key: "images", label: "Images" }, { key: "evaluated_at", label: "Evaluated" },
  ];
  const best = view[0];
  const isPct = metric !== "inference_ms";

  return (
    <>
      <div className="form-row">
        <label className="field">
          <span className="field-label">Compare on</span>
          <select value={pick} onChange={(e) => setPick(e.target.value)}>
            {options.map((o) => <option key={o}>{o}</option>)}
          </select>
          <small>Models are only comparable when they were scored on the same dataset and split.</small>
        </label>
      </div>
      <DataTable columns={columns} rows={view} />
      {best && (
        <p className="muted">
          Highest box mAP50-95 on {pick}: <strong>{best.model}</strong> ({pct(best.map50_95)}). Accuracy is not
          everything: a model that is 1–2 points better but several times slower may not keep up with your conveyor.
        </p>
      )}
      <label className="field">
        <span className="field-label">Chart</span>
        <select value={metric} onChange={(e) => setMetric(e.target.value)}>
          {METRICS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
      </label>
      <BarChart
        data={view.map((r) => ({ label: r.model, value: r[metric] }))}
        format={(v) => (isPct ? pct(v) : `${v.toFixed(1)} ms`)}
      />
    </>
  );
}

function Details({ name, onDeleted }) {
  const [m, setM] = useState(null);
  const [evalFile, setEvalFile] = useState("");
  const [tab, setTab] = useState("class");
  const [training, setTraining] = useState(null);
  const [confirm, setConfirm] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api(`/models/${encodeURIComponent(name)}`).then((d) => {
      setM(d); setEvalFile(d.evals[0]?._file || "");
    }).catch((e) => setError(e.message));
    api(`/models/${encodeURIComponent(name)}/training`).then((d) => setTraining(d.rows)).catch(() => setTraining([]));
  }, [name]);

  const remove = async () => {
    try { await api(`/models/${encodeURIComponent(name)}`, { method: "DELETE" }); onDeleted(); }
    catch (e) { setError(e.message); }
  };

  if (!m) return error ? <Alert kind="error">{error}</Alert> : <p className="muted">Loading...</p>;
  const info = m.info || {};
  const ev = m.evals.find((e) => e._file === evalFile);
  const met = ev?.metrics || {};
  const detail = [
    ["Base model", info.base_model], ["Trained on dataset", info.dataset],
    ["Classes", (m.classes || []).join(", ")],
    ["Epochs (run / requested)", info.epochs ? `${info.epochs_run} / ${info.epochs}` : null],
    ["Image size", info.imgsz], ["Training time", info.training_minutes ? `${info.training_minutes} min` : null],
    ["Train / val images", info.train_images != null ? `${info.train_images} / ${info.val_images}` : null],
    ["Created", m.created_at], ["Weights file", `models/${m.file}`],
  ].filter(([, v]) => v !== null && v !== undefined && v !== "").map(([item, value]) => ({ item, value: String(value) }));

  const epochs = (training || []).map((r, i) => r.epoch ?? i + 1);
  const maps = training?.length ? Object.keys(training[0]).filter((c) => c.startsWith("metrics/mAP")) : [];
  const losses = training?.length ? Object.keys(training[0]).filter((c) => c.startsWith("val/") && c.endsWith("loss")) : [];

  return (
    <>
      <Alert kind="error">{error}</Alert>
      <div className="stock-grid">
        <Stat label="Type" value={m.kind} />
        <Stat label="Task" value={m.task || "?"} />
        <Stat label="File size" value={`${m.size_mb} MB`} />
      </div>
      <DataTable columns={[{ key: "item", label: "Item" }, { key: "value", label: "Value" }]} rows={detail} />

      {!m.evals.length ? (
        <Alert kind="info">No evaluation recorded for this model yet. Use the Evaluate page.</Alert>
      ) : (
        <>
          <label className="field">
            <span className="field-label">Evaluation</span>
            <select value={evalFile} onChange={(e) => setEvalFile(e.target.value)}>
              {m.evals.map((e) => (
                <option key={e._file} value={e._file}>{e.dataset} / {e.split} ({e.evaluated_at})</option>
              ))}
            </select>
          </label>
          <div className="stock-grid">
            {[["Precision", "precision"], ["Recall", "recall"], ["F1", "f1"], ["mAP50", "map50"], ["mAP50-95", "map50_95"]]
              .map(([l, k]) => <Stat key={k} label={l} value={pct(met[k])} />)}
          </div>
          {met.mask_map50_95 != null && (
            <div className="stock-grid">
              {[["Mask precision", "mask_precision"], ["Mask recall", "mask_recall"],
                ["Mask mAP50", "mask_map50"], ["Mask mAP50-95", "mask_map50_95"]]
                .map(([l, k]) => <Stat key={k} label={l} value={pct(met[k])} />)}
            </div>
          )}
          <p className="muted">
            {ev.images} images, image size {ev.imgsz}, {ev.speed?.inference_ms} ms inference per image on the machine that ran it.
          </p>

          <Tabs value={tab} onChange={setTab} tabs={[
            { id: "class", label: "Per class" }, { id: "plots", label: "Plots" }, { id: "train", label: "Training curves" },
          ]} />

          {tab === "class" && (
            Object.values(ev.per_class || {}).some((r) => r?.length) ? (
              Object.entries(ev.per_class).filter(([, rows]) => rows?.length).map(([kind, rows]) => (
                <div key={kind}>
                  <h3 className="sub">{kind[0].toUpperCase() + kind.slice(1)} metrics per class</h3>
                  <DataTable
                    columns={[
                      { key: "class", label: "Class", render: (r) => r.class ?? r.name ?? r.label ?? "—" },
                      { key: "precision", label: "Precision %", render: (r) => r1(r.precision) },
                      { key: "recall", label: "Recall %", render: (r) => r1(r.recall) },
                      { key: "map50", label: "mAP50 %", render: (r) => r1(r.map50) },
                      { key: "map50_95", label: "mAP50-95 %", render: (r) => r1(r.map50_95) },
                    ]}
                    rows={rows}
                  />
                </div>
              ))
            ) : <Alert kind="info">No per-class numbers were recorded.</Alert>
          )}

          {tab === "plots" && (
            (m.plots[evalFile] || []).length ? (
              <div className="plot-grid">
                {m.plots[evalFile].map((f) => (
                  <figure key={f}>
                    <img loading="lazy" alt={f}
                         src={`${BASE_URL}/models/${encodeURIComponent(name)}/plot/${encodeURIComponent(ev.plots_dir)}/${encodeURIComponent(f)}`} />
                    <figcaption>{f}</figcaption>
                  </figure>
                ))}
              </div>
            ) : <Alert kind="info">No plots were saved for this evaluation.</Alert>
          )}

          {tab === "train" && (
            training?.length ? (
              <>
                {maps.length > 0 && <><h3 className="sub">Validation mAP per epoch</h3>
                  <LineChart x={epochs} series={maps.map((c) => ({ name: c.replace("metrics/", ""), values: training.map((r) => r[c]) }))} /></>}
                {losses.length > 0 && <><h3 className="sub">Validation loss per epoch</h3>
                  <LineChart x={epochs} series={losses.map((c) => ({ name: c, values: training.map((r) => r[c]) }))} /></>}
                {m.has_training_png && (
                  <figure><img alt="Ultralytics training summary" src={`${BASE_URL}/models/${encodeURIComponent(name)}/training-image`} />
                    <figcaption>Ultralytics training summary</figcaption></figure>
                )}
              </>
            ) : <Alert kind="info">No training curves stored for this model.</Alert>
          )}
        </>
      )}

      <h3 className="sub">Manage</h3>
      <div className="actions">
        {m.size_mb < 300 && (
          <a className="button" href={`${BASE_URL}/models/${encodeURIComponent(name)}/weights`}>Download weights (.pt)</a>
        )}
        {!confirm ? (
          <button className="danger" onClick={() => setConfirm(true)}>Delete this model</button>
        ) : (
          <>
            <span className="muted">Removes {m.file}, its details and its metrics folder. This cannot be undone.</span>
            <button className="danger" onClick={remove}>Yes, delete</button>
            <button onClick={() => setConfirm(false)}>Cancel</button>
          </>
        )}
      </div>
    </>
  );
}

export default function Models({ goTo }) {
  const [custom, setCustom] = useState(null);
  const [name, setName] = useState("");
  const [pretrained, setPretrained] = useState([]);
  const [error, setError] = useState("");

  const load = () =>
    api("/models").then(({ models }) => {
      const c = models.filter((m) => m.kind !== "pretrained");
      setCustom(c);
      setName((cur) => (c.some((m) => m.name === cur) ? cur : c[0]?.name || ""));
    }).catch((e) => setError(e.message));

  useEffect(() => {
    load();
    api("/models/pretrained").then((d) => setPretrained(d.models)).catch(() => {});
  }, []);

  return (
    <>
      <header className="dashboard-header">
        <div>
          <h1>Models &amp; Metrics</h1>
          <p>Every model lives in models/; its accuracy and speed numbers live in metrics/&lt;model name&gt;/.</p>
        </div>
      </header>
      <Alert kind="error">{error}</Alert>

      <Section title="Compare models"><Compare goTo={goTo} /></Section>

      <Section title="Model details">
        {custom === null ? <p className="muted">Loading...</p> : !custom.length ? (
          <Alert kind="info">You have no fine-tuned models yet. They will show up here after training.</Alert>
        ) : (
          <>
            <label className="field">
              <span className="field-label">Model</span>
              <select value={name} onChange={(e) => setName(e.target.value)}>
                {custom.map((m) => <option key={m.name} value={m.name}>{m.label}</option>)}
              </select>
            </label>
            {name && <Details key={name} name={name} onDeleted={load} />}
          </>
        )}
      </Section>

      <Section title="Pretrained base models" description="COCO benchmark — not accuracy on your fruit.">
        <DataTable
          columns={[
            { key: "title", label: "Model" }, { key: "task", label: "Task" },
            { key: "box_map", label: "COCO box mAP %" }, { key: "mask_map", label: "COCO mask mAP %" },
            { key: "profile", label: "Profile" },
            { key: "downloaded", label: "In models/", render: (r) => (r.downloaded ? "yes" : "no (downloads on first use)") },
          ]}
          rows={pretrained}
        />
      </Section>
    </>
  );
}
