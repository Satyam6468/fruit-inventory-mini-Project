import { useState } from "react";

export function Section({ title, description, children, className = "" }) {
  return (
    <section className={`section ${className}`}>
      {title && <h2>{title}</h2>}
      {description && <p className="section-description">{description}</p>}
      {children}
    </section>
  );
}

export function Alert({ kind = "info", children }) {
  if (!children) return null;
  return <div className={kind}>{children}</div>;
}

export function Stat({ label, value, sub }) {
  return (
    <div className="stock-card">
      <p className="fruit-name">{label}</p>
      <h3>{value}</h3>
      {sub && <span>{sub}</span>}
    </div>
  );
}

export function Field({ label, hint, children }) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
      {hint && <small>{hint}</small>}
    </label>
  );
}

export function ProgressBar({ value, text }) {
  const width = `${Math.round(Math.min(Math.max(value, 0), 1) * 100)}%`;
  return (
    <div className="progress">
      <div className="progress-track">
        <div className="progress-fill" style={{ width }} />
      </div>
      {text && <span>{text}</span>}
    </div>
  );
}

export function Tabs({ tabs, value, onChange }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button
          key={t.id}
          role="tab"
          aria-selected={value === t.id}
          className={value === t.id ? "tab active" : "tab"}
          onClick={() => onChange(t.id)}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

/** Simple table. columns: [{ key, label, render? }] */
export function DataTable({ columns, rows }) {
  if (!rows?.length) return null;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.key}>{c.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {columns.map((c) => (
                <td key={c.key}>
                  {c.render ? c.render(row) : (row[c.key] ?? "—")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function LogBox({ text }) {
  if (!text) return null;
  return <pre className="log">{text}</pre>;
}

/** Horizontal bar chart. data: [{ label, value }] */
export function BarChart({ data, format = (v) => v }) {
  const items = data.filter((d) => d.value !== null && d.value !== undefined);
  if (!items.length) return null;
  const max = Math.max(...items.map((d) => d.value)) || 1;
  return (
    <div className="bars">
      {items.map((d) => (
        <div className="bar-row" key={d.label}>
          <span className="bar-label">{d.label}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(d.value / max) * 100}%` }} />
          </div>
          <span className="bar-value">{format(d.value)}</span>
        </div>
      ))}
    </div>
  );
}

const COLORS = ["#646cff", "#61dafb", "#ffb347", "#ff6b81", "#7bed9f", "#a29bfe"];

/** Line chart in plain SVG. series: [{ name, values: [number|null] }], x: labels */
export function LineChart({ series, x }) {
  const [hover, setHover] = useState(null);
  const usable = series.filter((s) => s.values.some((v) => v !== null && v !== undefined));
  if (!usable.length || x.length < 1) return null;

  const W = 640, H = 220, L = 44, R = 12, T = 12, B = 28;
  const all = usable.flatMap((s) => s.values).filter((v) => v !== null && v !== undefined);
  let lo = Math.min(...all), hi = Math.max(...all);
  if (lo === hi) { lo -= 1; hi += 1; }
  const px = (i) => L + (x.length === 1 ? (W - L - R) / 2 : (i / (x.length - 1)) * (W - L - R));
  const py = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const ticks = [lo, (lo + hi) / 2, hi];
  const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(3).replace(/0+$/, "").replace(/\.$/, ""));

  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" onMouseLeave={() => setHover(null)}>
        {ticks.map((t, i) => (
          <g key={i}>
            <line x1={L} x2={W - R} y1={py(t)} y2={py(t)} className="grid" />
            <text x={L - 6} y={py(t) + 4} textAnchor="end" className="axis">{fmt(t)}</text>
          </g>
        ))}
        {x.map((label, i) =>
          x.length <= 12 || i % Math.ceil(x.length / 10) === 0 ? (
            <text key={i} x={px(i)} y={H - 8} textAnchor="middle" className="axis">{label}</text>
          ) : null
        )}
        {usable.map((s, si) => (
          <g key={s.name}>
            <polyline
              fill="none"
              stroke={COLORS[si % COLORS.length]}
              strokeWidth="2"
              points={s.values
                .map((v, i) => (v === null || v === undefined ? null : `${px(i)},${py(v)}`))
                .filter(Boolean)
                .join(" ")}
            />
            {s.values.map((v, i) =>
              v === null || v === undefined ? null : (
                <circle
                  key={i} cx={px(i)} cy={py(v)} r={hover === i ? 5 : 3}
                  fill={COLORS[si % COLORS.length]}
                  onMouseEnter={() => setHover(i)}
                >
                  <title>{`${s.name}, ${x[i]}: ${fmt(v)}`}</title>
                </circle>
              )
            )}
          </g>
        ))}
      </svg>
      {usable.length > 1 && (
        <div className="legend">
          {usable.map((s, si) => (
            <span key={s.name}>
              <i style={{ background: COLORS[si % COLORS.length] }} />
              {s.name}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
