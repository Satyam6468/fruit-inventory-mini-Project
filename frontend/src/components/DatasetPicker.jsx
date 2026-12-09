import { useEffect, useState } from "react";
import { api, postForm } from "../api";
import { Alert, DataTable, Field, Tabs } from "./ui";

const slug = (s) => s.replace(/\.zip$/i, "").replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "").slice(0, 60);

export function DatasetReport({ info }) {
  const rows = Object.entries(info.splits).map(([split, s]) => ({
    split, images: s.images, labelled: s.labelled, objects: s.objects,
    ...Object.fromEntries(info.classes.map((c) => [`n_${c}`, s.per_class[c] ?? 0])),
  }));
  const columns = [
    { key: "split", label: "Split" }, { key: "images", label: "Images" },
    { key: "labelled", label: "Labelled" }, { key: "objects", label: "Objects" },
    ...info.classes.map((c) => ({ key: `n_${c}`, label: c })),
  ];
  return (
    <div className="report">
      <p>
        <strong>Dataset {info.name}</strong> · task: <strong>{info.task}</strong> ·{" "}
        {info.classes.length} classes: {info.classes.join(", ") || "—"}
      </p>
      <DataTable columns={columns} rows={rows} />
      {info.problems.map((p) => <Alert key={p} kind="error">{p}</Alert>)}
      {info.warnings.map((w) => <Alert key={w} kind="warning">{w}</Alert>)}
    </div>
  );
}

/** Pick a dataset already on the server or upload a zip. Calls onSelect(info | null). */
export default function DatasetPicker({ label = "Dataset", onSelect }) {
  const [tab, setTab] = useState("existing");
  const [existing, setExisting] = useState([]);
  const [choice, setChoice] = useState("");
  const [file, setFile] = useState(null);
  const [name, setName] = useState("");
  const [overwrite, setOverwrite] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [info, setInfo] = useState(null);

  const loadList = async () => {
    try {
      const { datasets } = await api("/datasets");
      setExisting(datasets);
      setChoice((c) => c || datasets[0] || "");
    } catch (e) {
      setError(e.message);
    }
  };
  useEffect(() => {
    api("/datasets")
      .then(({ datasets }) => {
        setExisting(datasets);
        setChoice((c) => c || datasets[0] || "");
      })
      .catch((e) => setError(e.message));
  }, []);
  const choose = (i) => { setInfo(i); onSelect(i); };

  const useExisting = async () => {
    setError(""); setBusy(true);
    try { choose(await api(`/datasets/${encodeURIComponent(choice)}`)); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  };

  const upload = async () => {
    setError(""); setBusy(true);
    const form = new FormData();
    form.append("file", file);
    form.append("name", name);
    form.append("overwrite", overwrite);
    try {
      choose(await postForm("/datasets/upload", form));
      await loadList();
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  };

  return (
    <div>
      <Tabs
        value={tab} onChange={setTab}
        tabs={[
          { id: "existing", label: `Use a dataset already on the server (${existing.length})` },
          { id: "upload", label: "Upload a .zip" },
        ]}
      />
      {tab === "existing" ? (
        existing.length ? (
          <div className="form-row">
            <Field label={label}>
              <select value={choice} onChange={(e) => setChoice(e.target.value)}>
                {existing.map((d) => <option key={d}>{d}</option>)}
              </select>
            </Field>
            <button onClick={useExisting} disabled={busy || !choice}>Use this dataset</button>
          </div>
        ) : <p className="muted">No datasets yet. Upload a .zip in the next tab.</p>
      ) : (
        <div>
          <p className="section-description">
            YOLO format: a data.yaml plus images/ and labels/ folders (train, val, optional test).
            Roboflow “YOLO” exports work as they are.
          </p>
          <div className="form-row">
            <Field label="Dataset zip">
              <input
                type="file" accept=".zip"
                onChange={(e) => {
                  const f = e.target.files[0] || null;
                  setFile(f); setName(f ? slug(f.name) : "");
                }}
              />
            </Field>
            <Field label="Save as">
              <input value={name} onChange={(e) => setName(e.target.value)} />
            </Field>
          </div>
          <label className="check">
            <input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />
            Replace it if a dataset with this name already exists
          </label>
          <button onClick={upload} disabled={busy || !file || !name.trim()}>
            {busy ? "Extracting..." : "Extract and check"}
          </button>
        </div>
      )}
      <Alert kind="error">{error}</Alert>
      {info && <DatasetReport info={info} />}
    </div>
  );
}
