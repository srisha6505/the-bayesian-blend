import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, CartesianGrid } from "recharts";
import { useData, CLASS_COLOR } from "../data.js";
import { PageHead, Stat, Card, LiveBar, Num } from "../components/ui.jsx";

const CLASSES = ["planet", "false pos", "ecl. binary", "non-transit"];

export default function Overview() {
  const { data } = useData();
  const m = data.metrics;
  const dist = Object.entries(data.dist).map(([sv, o]) => ({ survey: sv, ...o }));

  return (
    <div>
      <PageHead kick="Discovery engine" title="Overview">
        Detection and classification of exoplanet transits across Kepler, TESS and K2. Flux only, 28 features,
        gradient-boosted trees, no neural networks. Every number is computed from the pipeline.
      </PageHead>

      <LiveBar>
        <b>exo.solar-is.app</b> runs 24/7, streaming light curves and flagging transit candidates.
      </LiveBar>

      <div className="grid g4" style={{ marginBottom: 18 }}>
        <Stat k="Stars processed" v={data.meta.stars.toLocaleString()} />
        <Stat k="Planet candidates" v={data.meta.candidates.toLocaleString()} d="probability > 0.5" />
        <Stat k="Classification ROC-AUC" v={m.stage2.roc} />
        <Stat k="Kepler to TESS" v={m.xsurvey.kep_to_tess_roc} d="cross-survey ROC-AUC" />
      </div>

      <div className="grid g2">
        <Card title="Class distribution by survey">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={dist} margin={{ top: 6, right: 6, left: -10, bottom: 0 }}>
              <CartesianGrid stroke="var(--border)" vertical={false} />
              <XAxis dataKey="survey" tick={{ fill: "var(--muted)", fontSize: 12 }} />
              <YAxis tick={{ fill: "var(--muted)", fontSize: 12 }} />
              <Tooltip contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {CLASSES.map((c) => (
                <Bar key={c} dataKey={c} stackId="a" fill={CLASS_COLOR[c]} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </Card>

        <Card title="Headline metrics">
          <table>
            <tbody>
              <tr><td>Detection PR-AUC / precision at 7.1σ</td><td className="n"><Num>{m.stage1.pr_auc}</Num> / <Num>{m.stage1.precision}</Num></td></tr>
              <tr><td>Detection recall (single / full baseline)</td><td className="n">{m.stage1.recall_single} / {m.stage1.recall_full}</td></tr>
              <tr><td>Macro 4-class ROC-AUC</td><td className="n"><Num>{m.stage2.macro}</Num></td></tr>
              <tr><td>Planet vs false positive ROC-AUC</td><td className="n">{m.stage2.planet_fp}</td></tr>
              <tr><td>Period recovered within 2% (confident)</td><td className="n"><Num>{m.characterize.period_within2pct}</Num></td></tr>
              <tr><td>Depth log-correlation vs catalog</td><td className="n">{m.characterize.depth_corr}</td></tr>
            </tbody>
          </table>
          <p className="note" style={{ marginTop: 12 }}>
            ROC-AUC is discrimination quality, not planet yield. End-to-end yield is gated by detection recall.
          </p>
        </Card>
      </div>
    </div>
  );
}
