import { useEffect, useState } from "react";
import { api, pct, post } from "../api";
import { Alert, Field, LineChart, LogBox, ProgressBar, Section, Stat } from "../components/ui";
import { usePolling } from "../components/hooks";
import DatasetPicker from "../components/DatasetPicker";

const SIZES = [320, 416, 512, 640, 800, 960, 1280];
const slug = (s) => s.replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "").slice(0, 60);
const fmtTime = (s) => `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;

function Progress({ jobId, goTo, onStop }) {
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const active = !job || job.state === "running";

  usePolling(async () => {
    try { setJob(await api(`/jobs/${jobId}`)); } catch (e) { setError(e.message); }
  }, 2000, active && !!jobId);

  if (!jobId) return <p>No training started in this session.</p>;
  if (error) return <Alert kind="error">{error}</Alert>;
  if (!job) return <p className="muted">Loading...</p>;

  const { name, epochs } = job.meta;
  const ev = job.eval;
  return (
    <>
      {job.state === "running" && (
        <>
          <p><strong>Training {name}</strong> — running for {fmtTime(job.elapsed)}</p>
          <ProgressBar value={job.epochs_done / epochs} text={`Epoch ${job.epochs_done} of ${epochs}`} />
          <button className="danger" onClick={async () => { await post(`/jobs/${jobId}/stop`, {}); onStop?.(); }}>
            ■ Stop training
          </button>
        </>
      )}
      {job.state === "stopped" && <Alert kind="warning">Training was stopped. No model was saved.</Alert>}
      {job.state === "finished" && (
        <>
          <Alert kind="success">Finished in {fmtTime(job.elapsed)}. Saved as models/{job.saved_as}.pt.</Alert>
          {ev ? (
            <>
              <div className="stock-grid">
                <Stat label="mAP50-95" value={pct(ev.metrics.map50_95)} />
                <Stat label="mAP50" value={pct(ev.metrics.map50)} />
                <Stat label="Precision" value={pct(ev.metrics.precision)} />
                <Stat label="Recall" value={pct(ev.metrics.recall)} />
              </div>
              <p className="muted">Measured on the “{ev.split}” split of “{ev.dataset}”.</p>
            </>
          ) : (
            <Alert kind="warning">
              The model was saved, but its automatic evaluation did not finish. Run it from the Evaluate page.
            </Alert>
          )}
          <p><a href="#models" onClick={() => goTo("models")}>See it in Models &amp; Metrics →</a></p>
        </>
      )}
      {job.state === "failed" && <Alert kind="error">Training failed. Last lines of the log:</Alert>}

      {job.curve?.length > 0 && (
        <>
          <h3 className="sub">Validation mAP50-95 per epoch</h3>
          <LineChart x={job.curve.map((c) => c.epoch)} series={[{ name: "mAP50-95", values: job.curve.map((c) => c.map50_95) }]} />
        </>
      )}
      {(job.state === "running" || job.state === "failed") && <LogBox text={job.log} />}
    </>
  );
}

export default function FineTune({ goTo }) {
  const [dataset, setDataset] = useState(null);
  const [models, setModels] = useState([]);
  const [baseChoice, setBase] = useState("");
  const [epochs, setEpochs] = useState(50);
  const [imgsz, setImgsz] = useState(640);
  const [batch, setBatch] = useState(8);
  const [nameEdit, setName] = useState(null);
  const [patience, setPatience] = useState(20);
  const [device, setDevice] = useState("auto");
  const [workers, setWorkers] = useState(2);
  const [freeze, setFreeze] = useState(0);
  const [jobId, setJobId] = useState(() => sessionStorage.getItem("train_job") || "");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api("/models?include_undownloaded=true").then(({ models: all }) => setModels(all)).catch((e) => setError(e.message));
  }, []);

  // a sensible default base model unless the user picked one
  const names = models.map((m) => m.name);
  const defaultBase = names.includes("yolo26s") ? "yolo26s" : names[0] || "";
  const base = names.includes(baseChoice) ? baseChoice : defaultBase;
  const name = nameEdit ?? (dataset ? slug(`${dataset.name}_${base}`) : "");

  // track whether the saved job is still running (so Start is disabled)
  usePolling(async () => {
    try { setRunning((await api(`/jobs/${jobId}`)).state === "running"); } catch { setRunning(false); }
  }, 3000, !!jobId);

  const baseModel = models.find((m) => m.name === base);
  const compat =
    dataset && baseModel?.task === "segment" && dataset.task === "detect"
      ? "This base model is a segmentation model but the dataset only has bounding-box labels. Choose a detection model (names without '-seg')."
      : "";
  const detectWarn = dataset && baseModel?.task === "detect" && dataset.task === "segment";
  const blocked = !dataset || dataset.problems.length > 0 || !!compat || !name.trim() || running;

  const start = async () => {
    setError("");
    try {
      const { id } = await post("/jobs/train", {
        dataset: dataset.name, base: baseModel.file, name, epochs: Number(epochs), imgsz: Number(imgsz),
        batch: Number(batch), patience: Number(patience), workers: Number(workers), device, freeze: Number(freeze),
      });
      sessionStorage.setItem("train_job", id);
      setJobId(id); setRunning(true);
    } catch (e) { setError(e.message); }
  };

  return (
    <>
      <header className="dashboard-header">
        <div>
          <h1>Fine-tune a model</h1>
          <p>Train on your own fruit images. The finished model is saved to models/ and its accuracy to metrics/ automatically.</p>
        </div>
      </header>
      <Alert kind="info">
        Training needs a computer with ultralytics installed, ideally with an NVIDIA GPU. It runs on the machine
        that runs the backend.
      </Alert>
      <Alert kind="error">{error}</Alert>

      <Section title="1. Dataset"><DatasetPicker onSelect={(d) => { setDataset(d); setName(null); }} /></Section>

      <Section title="2. Settings">
        <div className="form-grid">
          <Field label="Start from" hint="A pretrained model, or one you already fine-tuned.">
            <select value={base} onChange={(e) => setBase(e.target.value)}>
              {models.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.name} ({m.kind}, {m.task || "task unknown"}){m.downloaded ? "" : " — downloads on first use"}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Epochs" hint="Training stops earlier if validation stops improving.">
            <input type="number" min="1" max="1000" value={epochs} onChange={(e) => setEpochs(e.target.value)} />
          </Field>
          <Field label="Image size" hint="Bigger helps small fruit but needs much more GPU memory.">
            <select value={imgsz} onChange={(e) => setImgsz(e.target.value)}>{SIZES.map((s) => <option key={s}>{s}</option>)}</select>
          </Field>
          <Field label="Batch size" hint="Lower it if you run out of GPU memory.">
            <input type="number" min="1" max="128" value={batch} onChange={(e) => setBatch(e.target.value)} />
          </Field>
          <Field label="Name for the new model" hint="Saved as models/<name>.pt. If the name exists, _v2, _v3 ... is added.">
            <input value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
        </div>
        <Alert kind="error">{compat}</Alert>
        {detectWarn && <Alert kind="warning">The dataset has polygon labels but this is a detection model: it will learn from the boxes only and will not produce masks.</Alert>}

        <details>
          <summary>Advanced</summary>
          <div className="form-grid">
            <Field label="Patience (epochs)"><input type="number" min="1" max="500" value={patience} onChange={(e) => setPatience(e.target.value)} /></Field>
            <Field label="Device" hint="'0' is the first NVIDIA GPU.">
              <select value={device} onChange={(e) => setDevice(e.target.value)}><option>auto</option><option>cpu</option><option>0</option></select>
            </Field>
            <Field label="Data workers" hint="Set 0 if training crashes on Windows.">
              <input type="number" min="0" max="16" value={workers} onChange={(e) => setWorkers(e.target.value)} />
            </Field>
            <Field label="Freeze first N layers (0 = none)"><input type="number" min="0" max="50" value={freeze} onChange={(e) => setFreeze(e.target.value)} /></Field>
          </div>
        </details>

        {dataset?.problems.length > 0 && <Alert kind="error">Fix the dataset problems above before training.</Alert>}
        <div className="actions">
          <button className="dispatch-btn" onClick={start} disabled={blocked}>▶ Start fine-tuning</button>
        </div>
      </Section>

      <Section title="3. Progress"
               description="You can switch pages or refresh the browser: training keeps running, and the finished model appears on the Models & Metrics page.">
        <Progress jobId={jobId} goTo={goTo} onStop={() => setRunning(false)} />
      </Section>
    </>
  );
}
