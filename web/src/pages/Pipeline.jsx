import { PageHead, Card, LiveBar } from "../components/ui.jsx";

const STEPS = [
  ["Objective 1", "Detrend", "flatten detector systematics"],
  ["Objective 2", "Identify (BLS)", "period search, then period, depth, duration, SDE"],
  ["Objective 4", "Significance", "SDE and SNR vs 7.1σ"],
  ["Objective 5", "Characterize", "fit parameters, validate vs catalog"],
  ["Objective 3", "Classify", "28 features, gradient-boosted trees, 4 classes"],
];

const ARCH = [
  ["Sources", "Kepler, TESS, K2 from public S3", "MAST, AWS stpubdata, free egress"],
  ["Preprocess", "detrend and Box Least Squares", "astropy, polars, the real compute cost"],
  ["Stage 1", "detection and significance", "SDE, period, depth, duration"],
  ["Stage 2", "classification", "XGBoost, LightGBM, CatBoost"],
  ["Output", "class, parameters, significance", "live catalog"],
];

export default function Pipeline() {
  return (
    <div>
      <PageHead kick="Reference" title="Pipeline and architecture">
        Two stages mapped to the five required objectives. Stage 1 is a training-free matched filter, Stage 2 is a
        learned classifier.
      </PageHead>

      <div className="flow" style={{ marginBottom: 20 }}>
        {STEPS.map(([s, b, d]) => (
          <div className="step" key={b}>
            <div className="s">{s}</div>
            <b>{b}</b>
            <span>{d}</span>
          </div>
        ))}
      </div>

      <Card title="System architecture" style={{ marginBottom: 18 }}>
        <div className="tbl-wrap">
          <table>
            <thead><tr><th>Stage</th><th>Function</th><th>Tools</th></tr></thead>
            <tbody>
              {ARCH.map(([a, b, c]) => (
                <tr key={a}><td><b style={{ color: "var(--text)" }}>{a}</b></td><td>{b}</td><td className="note">{c}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note" style={{ marginTop: 12 }}>
          Train once, score forever. The cost is the Box Least Squares preprocessing, not inference. Resumable and
          scalable by adding CPU time. Marginal cost per star is effectively zero: no data cost, no GPU, no egress.
        </p>
      </Card>

      <LiveBar>
        <b>exo.solar-is.app</b> is live 24/7, continuously scoring new light curves and flagging candidates.
      </LiveBar>
    </div>
  );
}
