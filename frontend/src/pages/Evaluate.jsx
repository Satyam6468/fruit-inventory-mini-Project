import { useEffect, useState } from "react";
import { api, post } from "../api";
import { Alert, DataTable, Field, LogBox, ProgressBar, Section } from "../components/ui";
import { usePolling } from "../components/hooks";
import DatasetPicker from "../components/DatasetPicker";

const SIZES = [320, 416, 512, 640, 800, 960, 1280];
const r1 = (v) => (v === null || v === undefined ? "—" : (v * 100).toFixed(1));

function Results({ jobId, goTo, onStop }) {
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const active = !job || job.state === "running";

  usePolling(async () => {
    try { setJob(await api(`/jobs/${jobId}`)); } catch (e) { setError(e.message); }
  }, 2000, active && !!jobId);

  if (!jobId) return <p>No evaluation started in this session.</p>;
  if (error) return <Alert kind="error">{error}</Alert>;
  if (!job) return <p className="muted">Loading...</p>;

  const total = job.meta.models.length;
  const rows = [...(job.rows || [])].sort((a, b) => (b.map50_95 ?? -1) - (a.map50_95 ?? -1));
  return (
    <>
      {job.state === "running" && (
        <>
          <p><strong>Evaluating</strong> on {job.meta.dataset} / {job.meta.split}</p>
          <ProgressBar value={job.models_done / total} text={`${job.models_done} of ${total} models done`} />
          <button className="danger" onClick={async () => { await post(`/jobs/${jobId}/stop`, {}); onStop?.(); }}>■ Stop</button>
        </>
      )}
      {job.state === "stopped" && <Alert kind="warning">Evaluation was stopped.</Alert>}
      {job.state !== "running" && job.state !== "stopped" && (
        <>
          {job.failed.length > 0 && (
            <Alert kind="warning">
              {job.failed.length} model(s) could not be evaluated:
              <ul>{job.failed.map((f) => <li key={f}>{f}</li>)}</ul>
            </Alert>
          )}
          {job.models_done > 0 && <Alert kind="success">Evaluated {job.models_done} model(s). Saved in metrics/.</Alert>}
        </>
      )}
      <DataTable
        columns={[
          { key: "model", label: "Model" },
          { key: "precision", label: "Precision %", render: (r) => r1(r.precision) },
          { key: "recall", label: "Recall %", render: (r) => r1(r.recall) },
          { key: "map50", label: "mAP50 %", render: (r) => r1(r.map50) },
          { key: "map50_95", label: "mAP50-95 %", render: (r) => r1(r.map50_95) },
          { key: "inference_ms", label: "ms / image" },
        ]}
        rows={rows}
      />
      {rows.length > 0 && job.state !== "running" && (
        <p><a href="#models" onClick={() => goTo("models")}>Open full comparison and plots in Models &amp; Metrics →</a></p>
      )}
      {(job.state === "running" || (job.state === "failed" && !rows.length)) && <LogBox text={job.log} />}
    </>
  );
}

/** Step 2. Rendered with key={dataset.name} so its state resets when the dataset changes. */
function ModelsStep({ dataset, jobId, onStarted }) {
  const splits = ["test", "val", "train"].filter((s) => s in dataset.splits);
  const [split, setSplit] = useState(splits[0] || "");
  const [cands, setCands] = useState({ ok: [], skipped: [] });
  const [selected, setSelected] = useState([]);
  const [ownSize, setOwnSize] = useState(true);
  const [imgsz, setImgsz] = useState(640);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api(`/evaluate/candidates?dataset=${encodeURIComponent(dataset.name)}`)
      .then((c) => { setCands(c); setSelected(c.ok.map((m) => m.name)); })
      .catch((e) => setError(e.message));
  }, [dataset.name]);

  usePolling(async () => {
    try { setRunning((await api(`/jobs/${jobId}`)).state === "running"); } catch { setRunning(false); }
  }, 3000, !!jobId);

  const toggle = (n) => setSelected((cur) => (cur.includes(n) ? cur.filter((x) => x !== n) : [...cur, n]));
  const hasPretrained = cands.ok.some((m) => selected.includes(m.name) && m.kind === "pretrained");

  const run = async () => {
    setError("");
    try {
      const { id } = await post("/jobs/evaluate", {
        dataset: dataset.name, split, models: selected, imgsz: ownSize ? null : Number(imgsz),
      });
      sessionStorage.setItem("eval_job", id);
      setRunning(true);
      onStarted(id);
    } catch (e) { setError(e.message); }
  };

  return (
    <>
      <Alert kind="error">{error}</Alert>
      <Field label="Split" hint="'test' is best. 'train' only shows how well a model memorised its training images.">
        <select value={split} onChange={(e) => setSplit(e.target.value)}>{splits.map((s) => <option key={s}>{s}</option>)}</select>
      </Field>
      {split === "train" && <Alert kind="warning">Scoring on the training split flatters models that were trained on it.</Alert>}
      {!cands.ok.length && (
        <Alert kind="warning">
          No model in models/ can be scored on this dataset yet. Fine-tune one on the Fine-tune page, or download
          pretrained models (python -m ml.download_models).
        </Alert>
      )}
      <div className="checks">
        {cands.ok.map((m) => (
          <label key={m.name} className="check">
            <input type="checkbox" checked={selected.includes(m.name)} onChange={() => toggle(m.name)} />
            {m.name} <span className="muted">({m.kind})</span>
          </label>
        ))}
      </div>
      {hasPretrained && (
        <p className="muted">
          Pretrained COCO models are scored on your classes only: their 80 classes are matched to yours by name
          (apple, banana, ...), and everything else they detect is ignored.
        </p>
      )}
      {cands.skipped.length > 0 && (
        <details>
          <summary>{cands.skipped.length} model(s) can't be scored on this dataset</summary>
          <ul>{cands.skipped.map((s) => <li key={s.name}><code>{s.name}</code> — {s.reason}</li>)}</ul>
        </details>
      )}
      <label className="check">
        <input type="checkbox" checked={ownSize} onChange={(e) => setOwnSize(e.target.checked)} />
        Use each model's own training image size
      </label>
      {!ownSize && (
        <Field label="Image size for all models">
          <select value={imgsz} onChange={(e) => setImgsz(e.target.value)}>{SIZES.map((s) => <option key={s}>{s}</option>)}</select>
        </Field>
      )}
      {dataset.problems.length > 0 && <Alert kind="error">Fix the dataset problems above first.</Alert>}
      <div className="actions">
        <button className="dispatch-btn" onClick={run}
                disabled={!selected.length || running || dataset.problems.length > 0}>▶ Run evaluation</button>
      </div>
    </>
  );
}

export default function Evaluate({ goTo }) {
  const [dataset, setDataset] = useState(null);
  const [jobId, setJobId] = useState(() => sessionStorage.getItem("eval_job") || "");

  return (
    <>
      <header className="dashboard-header">
        <div>
          <h1>Evaluate models</h1>
          <p>Score models on a labelled dataset. Results are saved to metrics/&lt;model name&gt;/ and compared on the Models &amp; Metrics page.</p>
        </div>
      </header>
      <Alert kind="info">
        For an honest comparison, test every model on the same images that none of them were trained on (ideally photos
        from a different session than the training set). Upload that as its own dataset zip, with the images in a test
        (or val) split.
      </Alert>

      <Section title="1. Test dataset"><DatasetPicker label="Test dataset" onSelect={setDataset} /></Section>

      <Section title="2. Models to test">
        {dataset ? <ModelsStep key={dataset.name} dataset={dataset} jobId={jobId} onStarted={setJobId} />
                 : <p>Choose a dataset first.</p>}
      </Section>

      <Section title="3. Results"><Results jobId={jobId} goTo={goTo} onStop={() => {}} /></Section>
    </>
  );
}
