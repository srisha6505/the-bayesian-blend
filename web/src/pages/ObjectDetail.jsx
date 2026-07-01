import { useParams, useNavigate } from "react-router-dom";
import { LineChart, Line, ScatterChart, Scatter, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from "recharts";
import { useData, badgeClass } from "../data.js";
import { PageHead, Stat, Card } from "../components/ui.jsx";

const mk = (xs, ys) => xs.map((x, i) => ({ x, y: ys[i] }));

function LC({ title, data, kind, color, xl, yl }) {
  return (
    <Card title={title}>
      <ResponsiveContainer width="100%" height={220}>
        {kind === "scatter" ? (
          <ScatterChart margin={{ top: 6, right: 10, left: -6, bottom: 4 }}>
            <CartesianGrid stroke="var(--border)" />
            <XAxis type="number" dataKey="x" tick={{ fill: "var(--muted)", fontSize: 11 }} label={{ value: xl, fill: "var(--muted)", fontSize: 11, dy: 12 }} />
            <YAxis type="number" dataKey="y" domain={["auto", "auto"]} tick={{ fill: "var(--muted)", fontSize: 11 }} />
            <Tooltip contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
            <Scatter data={data} fill={color} />
          </ScatterChart>
        ) : (
          <LineChart data={data} margin={{ top: 6, right: 10, left: -6, bottom: 4 }}>
            <CartesianGrid stroke="var(--border)" />
            <XAxis dataKey="x" tick={{ fill: "var(--muted)", fontSize: 11 }} label={{ value: xl, fill: "var(--muted)", fontSize: 11, dy: 12 }} />
            <YAxis domain={["auto", "auto"]} tick={{ fill: "var(--muted)", fontSize: 11 }} />
            <Tooltip contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
            <Line dataKey="y" stroke={color} dot={false} strokeWidth={1.4} />
          </LineChart>
        )}
      </ResponsiveContainer>
    </Card>
  );
}

export default function ObjectDetail() {
  const { id } = useParams();
  const nav = useNavigate();
  const { data } = useData();
  const r = data.catalog.find((x) => x.id === id);
  const lc = data.lcs[id];
  if (!r) return <div className="loading">Object {id} not found.</div>;

  return (
    <div>
      <button className="btn" style={{ marginBottom: 16 }} onClick={() => nav(-1)}>← back</button>
      <PageHead kick={`Vetting sheet · ${r.sv}`} title={`Object ${id}`}>
        <span>
          true <span className={"badge " + badgeClass(r.y)}>{r.y}</span> &nbsp; predicted{" "}
          <span className={"badge " + badgeClass(r.pred)}>{r.pred}</span> &nbsp; P(planet) = {r.pp.toFixed(3)}
        </span>
      </PageHead>

      <div className="grid g4" style={{ marginBottom: 18 }}>
        <Stat k="Period" v={r.P || "-"} unit="d" />
        <Stat k="Depth" v={r.dep || "-"} unit="ppm" />
        <Stat k="Duration" v={r.dur || "-"} unit="h" />
        <Stat k="SDE" v={r.sde || "-"} d="significance" />
      </div>

      {lc ? (
        <div className="grid g2">
          <LC title="Detrended light curve" kind="line" color="#7a6ea8" data={mk(lc.raw_t, lc.det_f)} xl="time (days)" />
          <LC title={`BLS periodogram · P = ${lc.P} d`} kind="line" color="#5c8a5c" data={mk(lc.pg_p, lc.pg_pw)} xl="period (days)" />
          <LC title="Phase-folded transit" kind="scatter" color="#b5654a" data={mk(lc.ph, lc.phf)} xl="hours from mid-transit" />
          <LC title="Raw light curve" kind="line" color="#6d829e" data={mk(lc.raw_t, lc.raw_f)} xl="time (days)" />
        </div>
      ) : (
        <Card>
          <p className="note">
            Full light-curve arrays for this object are served on demand by the backend. This static build bundles a
            sample of precomputed curves. Recovered parameters and probability are shown above.
          </p>
        </Card>
      )}
    </div>
  );
}
