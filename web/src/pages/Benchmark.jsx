import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Cell } from "recharts";
import { useData } from "../data.js";
import { PageHead, Card } from "../components/ui.jsx";

const DIFF = [
  ["Starting point", "pre-detected candidates", "raw light curves, we detect and classify"],
  ["Data per star", "~4 years", "~33 days (~2.5%)"],
  ["Surveys", "Kepler only", "Kepler, TESS, K2"],
  ["Task", "binary", "4-class"],
  ["Model", "789 features or a deep network", "28 features, gradient-boosted trees, CPU"],
];

export default function Benchmark() {
  const { data } = useData();
  const chart = data.sota.map((r) => ({ name: r[0], roc: r[5], ours: r[0].includes("Chhaya") || r[0].includes("Ours") }));

  return (
    <div>
      <PageHead kick="Benchmark" title="Comparison with published methods">
        Like-for-like ROC-AUC. The published classifiers use about 4 years of pre-detected Kepler candidates. We detect
        and classify from raw light curves on about 2.5% of the per-star data, on a harder 4-class task.
      </PageHead>

      <Card title="Data and performance" style={{ marginBottom: 18 }}>
        <div className="tbl-wrap">
          <table>
            <thead>
              <tr><th>Method</th><th>Data</th><th className="n">Samples</th><th>Baseline</th><th>Task</th><th className="n">ROC-AUC</th></tr>
            </thead>
            <tbody>
              {data.sota.map((r) => (
                <tr key={r[0]} className={r[0].includes("Chhaya") || r[0].includes("Ours") ? "hi" : ""}>
                  <td>{r[0].replace("Ours (Stargaze)", "Project Chhaya")}</td>
                  <td>{r[1]}</td><td className="n">{r[2]}</td><td>{r[3]}</td><td>{r[4]}</td>
                  <td className="n">{r[5].toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid g2">
        <Card title="ROC-AUC">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={chart} margin={{ top: 6, right: 6, left: -12, bottom: 30 }}>
              <CartesianGrid stroke="var(--border)" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: "var(--muted)", fontSize: 10 }} angle={-15} textAnchor="end" height={40} />
              <YAxis domain={[0.85, 1]} tick={{ fill: "var(--muted)", fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Bar dataKey="roc" radius={[3, 3, 0, 0]}>
                {chart.map((e, i) => <Cell key={i} fill={e.ours ? "var(--accent)" : "#c3bfb2"} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>

        <Card title="How we differ">
          <div className="tbl-wrap">
            <table>
              <thead><tr><th>Aspect</th><th>Published</th><th>Chhaya</th></tr></thead>
              <tbody>
                {DIFF.map(([a, b, c]) => (
                  <tr key={a}><td>{a}</td><td className="note">{b}</td><td>{c}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      <p className="note" style={{ marginTop: 16 }}>
        ExoMiner's 1.000 is on saturated, imbalanced data; the authors report recall 0.936 at precision 0.99 instead.
        We are 0.037 behind the non-network state of the art, expected given about 40x less data per star, and the gap
        closes as baseline is added. References: Shallue and Vanderburg 2018, Malik et al. 2022, Valizadegan et al. 2022.
      </p>
    </div>
  );
}
