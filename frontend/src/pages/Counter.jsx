import { useEffect, useState } from "react";
import { api, pct, post, postForm, titleCase } from "../api";
import { Alert, Field, LogBox, Section, Stat } from "../components/ui";
import { usePolling } from "../components/hooks";

const STATUS_TEXT = {
  idle: "Counter not started",
  running: "Counter window is open (press Q in it, or use Stop, to close)",
  stopped: "Stopped",
  finished: "Finished",
  failed: "The counter stopped with an error",
};

function ModelMetrics({ model }) {
  if (!model) return null;
  const ev = model.eval;
  if (model.kind === "pretrained") {
    const ref = model.reference || {};
    return (
      <>
        <div className="stock-grid">
          <Stat label="Box mAP (COCO)" value={ref.box_map ? `${ref.box_map.toFixed(1)}%` : "—"} />
          <Stat label="Profile" value={<small>{ref.profile || "—"}</small>} />
          <Stat label="Counts" value={<small>apple, banana, orange</small>} />
        </div>
        <p className="muted">
          COCO scores are generic benchmarks, not accuracy on your conveyor. To count other fruit, or to get a
          measured accuracy, fine-tune on your own images and evaluate.
        </p>
      </>
    );
  }
  if (ev) {
    const m = ev.metrics;
    const h = model.headline;
    const ms = ev.speed?.inference_ms;
    return (
      <>
        <div className="stock-grid">
          <Stat label={h ? titleCase(h.label) : "mAP"} value={h ? pct(h.value) : "—"} />
          <Stat label="Precision" value={pct(m.precision)} />
          <Stat label="Recall" value={pct(m.recall)} />
          <Stat label="Inference" value={ms ? `${ms.toFixed(0)} ms/img` : "—"} />
        </div>
        <p className="muted">
          Measured on dataset “{ev.dataset}” ({ev.split} split, {ev.images} images).
          Classes: {(model.classes || []).join(", ")}.
        </p>
      </>
    );
  }
  return (
    <>
      <Alert kind="info">
        This model has not been evaluated yet. Run it on the Evaluate page to get accuracy numbers.
      </Alert>
      {model.classes && <p className="muted">Classes: {model.classes.join(", ")}</p>}
    </>
  );
}

export default function Counter({ goTo }) {
  const [models, setModels] = useState([]);
  const [modelName, setModelName] = useState("");
  const [source, setSource] = useState("webcam");
  const [camera, setCamera] = useState(0);
  const [video, setVideo] = useState(null);
  const [linePct, setLinePct] = useState(60);
  const [status, setStatus] = useState({ state: "idle", session_id: null, log: "" });
  const [stockData, setStockData] = useState({ stock: [], low_stock_alerts: [] });
  const [session, setSession] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [warning, setWarning] = useState("");
  const [message, setMessage] = useState("");
  const [fruitChoice, setFruitChoice] = useState("");
  const [quantity, setQuantity] = useState(1);

  useEffect(() => {
    api("/models?include_undownloaded=true")
      .then(({ models: all }) => {
        setModels(all);
        setModelName((cur) =>
          cur || (all.some((m) => m.name === "yolo26s") ? "yolo26s" : all[0]?.name || "")
        );
      })
      .catch((e) => setError(e.message));
  }, []);

  const refresh = async () => {
    try {
      const [stk, st] = await Promise.all([api("/stock"), api("/counter/status")]);
      setStockData(stk);
      setStatus(st);
      setSession(st.session_id ? (await api(`/session/counts?session_id=${st.session_id}`)).counts : {});
      setFruitChoice((cur) =>
        stk.stock.some((i) => i.fruit === cur) ? cur : stk.stock[0]?.fruit || ""
      );
      setError((e) => (e.startsWith("Could not connect") ? "" : e));
    } catch (e) {
      setError(e.message);
    }
  };

  const manualRefresh = async () => { setLoading(true); await refresh(); setLoading(false); };
  usePolling(refresh, 1000);

  const model = models.find((m) => m.name === modelName);

  const start = async () => {
    setError(""); setWarning(""); setMessage("");
    if (source === "video" && !video) { setWarning("Choose a video file first."); return; }
    const form = new FormData();
    form.append("source", source);
    form.append("camera", camera);
    form.append("line_pct", linePct);
    form.append("model", model.file);
    if (source === "video") form.append("video", video);
    try { await postForm("/counter/start", form); await refresh(); }
    catch (e) { setError(e.message); }
  };

  const stop = async () => {
    try { await post("/counter/stop", {}); await refresh(); } catch (e) { setError(e.message); }
  };

  const handleDispatch = async (e) => {
    e.preventDefault();
    setMessage(""); setError("");
    try {
      const data = await post("/dispatch", { fruit: fruitChoice, quantity: Number(quantity) });
      setMessage(data.message || "Fruit dispatched successfully!");
      await refresh();
    } catch (err) {
      setError(err.message.startsWith("Could not connect") ? "Could not reach the backend to dispatch." : err.message);
    }
  };

  const running = status.state === "running";

  return (
    <>
      <header className="dashboard-header">
        <div>
          <h1>Fruit Inventory Dashboard</h1>
          <p>Monitor stock, count fruit with a model and manage dispatches.</p>
        </div>
        <button className="refresh-btn" onClick={manualRefresh} disabled={loading}>
          {loading ? "Refreshing..." : "↻ Refresh"}
        </button>
      </header>

      <Alert kind="error">{error}</Alert>
      <Alert kind="warning">{warning}</Alert>
      <Alert kind="success">{message}</Alert>

      <Section
        title="Fruit Counter"
        description="Counting opens in a separate window on the computer running the backend. Counts are saved to the database and shown below."
      >
        <div className="form-grid">
          <Field label="Video source">
            <select value={source} onChange={(e) => setSource(e.target.value)}>
              <option value="webcam">Webcam</option>
              <option value="video">Upload video</option>
            </select>
          </Field>
          {source === "webcam" ? (
            <Field label="Camera index" hint="0 is the default camera. Try 1 or 2 for an external one.">
              <input type="number" min="0" max="10" value={camera} onChange={(e) => setCamera(e.target.value)} />
            </Field>
          ) : (
            <Field label="Video file">
              <input type="file" accept=".mp4,.avi,.mov,.mkv,.webm,.m4v" onChange={(e) => setVideo(e.target.files[0] || null)} />
            </Field>
          )}
          <Field label="Model" hint="Fine-tuned models show accuracy measured on your own dataset.">
            <select value={modelName} onChange={(e) => setModelName(e.target.value)}>
              {models.map((m) => <option key={m.name} value={m.name}>{m.label}</option>)}
            </select>
          </Field>
          <Field label={`Counting line position: ${linePct}% from top`}>
            <input type="range" min="5" max="95" value={linePct} onChange={(e) => setLinePct(Number(e.target.value))} />
          </Field>
        </div>

        <ModelMetrics model={model} />
        <p><a href="#models" onClick={() => goTo("models")}>Open Models &amp; Metrics →</a></p>

        <div className="actions">
          <button className="dispatch-btn" onClick={start} disabled={!model}>▶ Open counter window</button>
          <button onClick={stop} disabled={!running}>■ Stop counter</button>
        </div>
        <p className="status"><strong>Status:</strong> {STATUS_TEXT[status.state]}</p>
        {status.state === "failed" && <LogBox text={status.log || "(no output)"} />}
      </Section>

      <Section title="Current Inventory">
        {stockData.stock.length ? (
          <div className="stock-grid">
            {stockData.stock.map((item) => {
              const n = session[item.fruit] || 0;
              return <Stat key={item.fruit} label={titleCase(item.fruit)} value={item.count}
                           sub={n ? `+${n} this session` : "Units in stock"} />;
            })}
          </div>
        ) : <p>No inventory data available.</p>}
      </Section>

      <Section title="Low Stock Alerts">
        {stockData.low_stock_alerts.length ? (
          stockData.low_stock_alerts.map((alert, i) => {
            const fruitName = alert.split(":")[1]?.split("(")[0]?.trim() || alert;
            return <div className="warning" key={`${alert}-${i}`}>⚠️ Low stock alert: Requisition required for {fruitName}!</div>;
          })
        ) : <p className="no-alerts">No low-stock alerts.</p>}
      </Section>

      <Section title="Dispatch Fruit" className="dispatch-section"
               description="Simulate a sale by dispatching fruit from your inventory.">
        <form onSubmit={handleDispatch}>
          <label htmlFor="fruit">Fruit</label>
          <select id="fruit" value={fruitChoice} onChange={(e) => setFruitChoice(e.target.value)}
                  required disabled={!stockData.stock.length}>
            {stockData.stock.map((i) => <option key={i.fruit} value={i.fruit}>{titleCase(i.fruit)}</option>)}
          </select>
          <label htmlFor="quantity">Quantity</label>
          <input id="quantity" type="number" min="1" step="1" value={quantity}
                 onChange={(e) => setQuantity(e.target.value)} required />
          <button type="submit" className="dispatch-btn" disabled={!fruitChoice}>Dispatch</button>
        </form>
      </Section>
    </>
  );
}
