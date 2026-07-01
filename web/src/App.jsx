import { NavLink, Routes, Route, useLocation } from "react-router-dom";
import { DataProvider, useData } from "./data.js";
import Overview from "./pages/Overview.jsx";
import Candidates from "./pages/Candidates.jsx";
import ObjectDetail from "./pages/ObjectDetail.jsx";
import Performance from "./pages/Performance.jsx";
import Dataset from "./pages/Dataset.jsx";
import Benchmark from "./pages/Benchmark.jsx";
import Pipeline from "./pages/Pipeline.jsx";

const NAV = [
  { grp: "Engine" },
  { to: "/", label: "Overview", end: true },
  { to: "/candidates", label: "Candidate catalog" },
  { grp: "Model" },
  { to: "/performance", label: "Performance" },
  { to: "/benchmark", label: "Benchmark" },
  { grp: "Reference" },
  { to: "/dataset", label: "Dataset" },
  { to: "/pipeline", label: "Pipeline" },
];

function Sidebar() {
  return (
    <aside className="side">
      <div className="brand">
        <div className="logo">
          <span className="dot" />
          <h1>Chhaya</h1>
        </div>
        <div className="sub">The Bayesian Blend</div>
        <a className="live" href="https://exo.solar-is.app">
          <span className="pulse" /> live 24/7
        </a>
      </div>
      <nav>
        {NAV.map((n, i) =>
          n.grp ? (
            <div className="grp" key={i}>
              {n.grp}
            </div>
          ) : (
            <NavLink key={i} to={n.to} end={n.end} className={({ isActive }) => "navlink" + (isActive ? " on" : "")}>
              {n.label}
            </NavLink>
          )
        )}
      </nav>
      <div style={{ padding: "16px 22px", color: "var(--dim)", fontSize: 11 }}>
        ISRO BAH 2026 &middot; PS-7
        <br />
        exo.solar-is.app
      </div>
    </aside>
  );
}

function Shell() {
  const { data, err } = useData();
  const loc = useLocation();
  return (
    <div className="app">
      <Sidebar />
      <main>
        {err && <div className="loading">Failed to load data ({String(err)}).</div>}
        {!data && !err && <div className="loading">Loading pipeline data...</div>}
        {data && (
          <Routes location={loc}>
            <Route path="/" element={<Overview />} />
            <Route path="/candidates" element={<Candidates />} />
            <Route path="/object/:id" element={<ObjectDetail />} />
            <Route path="/performance" element={<Performance />} />
            <Route path="/benchmark" element={<Benchmark />} />
            <Route path="/dataset" element={<Dataset />} />
            <Route path="/pipeline" element={<Pipeline />} />
          </Routes>
        )}
      </main>
    </div>
  );
}

export default function App() {
  return (
    <DataProvider>
      <Shell />
    </DataProvider>
  );
}
