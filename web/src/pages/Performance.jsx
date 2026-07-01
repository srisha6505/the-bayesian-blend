import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Cell } from "recharts";
import { useData } from "../data.js";
import { PageHead, Card, Num } from "../components/ui.jsx";

export default function Performance() {
  const { data } = useData();
  const m = data.metrics;
  const imp = data.importance.map(([name, v]) => ({ name, v })).reverse();
  const conf = data.conf;

  return (
    <div>
      <PageHead kick="Model" title="Performance">
        Group-aware 5-fold cross-validation, split by star so no star appears in both training and test. Flux only,
        no neural networks.
      </PageHead>

      <div className="grid g2" style={{ marginBottom: 18 }}>
        <Card title="Confusion matrix (row-normalized recall)">
          <div className="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>true \ pred</th>
                  {conf.labels.map((l) => <th key={l} className="n">{l}</th>)}
                </tr>
              </thead>
              <tbody>
                {conf.m.map((row, i) => (
                  <tr key={i}>
                    <td>{conf.labels[i]}</td>
                    {row.map((v, j) => (
                      <td key={j} className="n" style={{ background: `rgba(109,130,158,${v * 0.55})`, color: v > 0.6 ? "#fff" : "var(--text)" }}>
                        {v.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="Top feature importances (gain)">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={imp} layout="vertical" margin={{ top: 4, right: 12, left: 30, bottom: 0 }}>
              <CartesianGrid stroke="var(--border)" horizontal={false} />
              <XAxis type="number" tick={{ fill: "var(--muted)", fontSize: 11 }} />
              <YAxis type="category" dataKey="name" width={90} tick={{ fill: "var(--muted)", fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Bar dataKey="v" fill="var(--accent)" radius={[0, 3, 3, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card title="All metrics">
        <table>
          <tbody>
            <tr><td>Stage 1 detection PR-AUC</td><td className="n"><Num>{m.stage1.pr_auc}</Num></td></tr>
            <tr><td>Stage 1 precision at 7.1σ</td><td className="n">{m.stage1.precision}</td></tr>
            <tr><td>Stage 1 recall (single quarter / full baseline)</td><td className="n">{m.stage1.recall_single} / {m.stage1.recall_full}</td></tr>
            <tr><td>Stage 2 planet vs rest ROC-AUC</td><td className="n"><Num>{m.stage2.roc}</Num></td></tr>
            <tr><td>Stage 2 macro 4-class ROC-AUC</td><td className="n"><Num>{m.stage2.macro}</Num></td></tr>
            <tr><td>Stage 2 planet vs false positive ROC-AUC</td><td className="n">{m.stage2.planet_fp}</td></tr>
            <tr><td>Stage 2 PR-AUC / macro F1</td><td className="n">{m.stage2.pr_auc} / {m.stage2.f1}</td></tr>
            <tr><td>Cross-survey Kepler+K2 → TESS (ROC / PR)</td><td className="n">{m.xsurvey.kep_to_tess_roc} / {m.xsurvey.kep_to_tess_pr}</td></tr>
          </tbody>
        </table>
      </Card>
    </div>
  );
}
