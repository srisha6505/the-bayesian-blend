import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from "recharts";
import { useData, CLASS_COLOR } from "../data.js";
import { PageHead, Card } from "../components/ui.jsx";

const BASE = [
  ["Kepler", "~33 days (1 quarter)", "29.4 min", "~2.2%"],
  ["TESS", "~27 days (1 sector)", "2 min", "single sector"],
  ["K2", "~77 days (1 campaign)", "29.4 min", "single campaign"],
];

export default function Dataset() {
  const { data } = useData();
  const agg = {};
  Object.values(data.dist).forEach((o) => Object.entries(o).forEach(([k, v]) => (agg[k] = (agg[k] || 0) + v)));
  const pie = Object.entries(agg).map(([name, value]) => ({ name, value }));
  const surveyTotals = Object.entries(data.dist).map(([sv, o]) => [sv, Object.values(o).reduce((a, b) => a + b, 0)]);

  return (
    <div>
      <PageHead kick="Reference" title="Dataset">
        {data.meta.stars.toLocaleString()} real, labelled stars across {data.meta.surveys.length} surveys.
        Single-quarter or single-sector baseline, {data.features.length} flux-only features.
      </PageHead>

      <div className="grid g2" style={{ marginBottom: 18 }}>
        <Card title="Class distribution">
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie data={pie} dataKey="value" nameKey="name" innerRadius={55} outerRadius={95} paddingAngle={2}>
                {pie.map((e) => <Cell key={e.name} fill={CLASS_COLOR[e.name]} />)}
              </Pie>
              <Tooltip contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
            </PieChart>
          </ResponsiveContainer>
        </Card>

        <Card title="Baseline and cadence by survey">
          <div className="tbl-wrap">
            <table>
              <thead><tr><th>Survey</th><th>Baseline / star</th><th>Cadence</th><th className="n">Total stars</th></tr></thead>
              <tbody>
                {BASE.map(([s, b, c]) => (
                  <tr key={s}>
                    <td>{s}</td><td>{b}</td><td className="mono">{c}</td>
                    <td className="n">{(surveyTotals.find((t) => t[0] === s.toLowerCase()) || [0, 0])[1].toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      <Card title={`The ${data.features.length} flux-derived features`}>
        <div>
          {data.features.map((f) => <span className="pill" key={f}>{f}</span>)}
        </div>
        <p className="note" style={{ marginTop: 12 }}>
          All interpretable: transit shape, U-vs-V geometry, odd/even depth, secondary-eclipse strength, periodogram
          and model-comparison diagnostics. No external feature library, no pixel data.
        </p>
      </Card>

      <Card title="Download" style={{ marginTop: 18 }}>
        <p className="note">Dataset and reproducible notebooks are published alongside the pipeline. Backend endpoints will serve them directly.</p>
      </Card>
    </div>
  );
}
