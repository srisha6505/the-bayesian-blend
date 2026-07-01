import { useState, useMemo } from "react";
import { useNavigate } from "react-router-dom";
import { useData, badgeClass } from "../data.js";
import { PageHead } from "../components/ui.jsx";

const COLS = [
  ["id", "ID", 0], ["sv", "survey", 0], ["y", "true", 0], ["pred", "predicted", 0],
  ["pp", "P(planet)", 1], ["P", "period d", 1], ["dep", "depth ppm", 1], ["dur", "dur h", 1], ["sde", "SDE", 1],
];
const PER = 60;

export default function Candidates() {
  const { data } = useData();
  const nav = useNavigate();
  const [q, setQ] = useState("");
  const [sv, setSv] = useState("");
  const [cl, setCl] = useState("");
  const [mn, setMn] = useState(0);
  const [sort, setSort] = useState("pp");
  const [dir, setDir] = useState(-1);
  const [page, setPage] = useState(0);

  const rows = useMemo(() => {
    let r = data.catalog.filter(
      (x) => (!q || x.id.includes(q)) && (!sv || x.sv === sv) && (!cl || x.y === cl) && x.pp >= mn
    );
    r = [...r].sort((a, b) => (a[sort] > b[sort] ? 1 : a[sort] < b[sort] ? -1 : 0) * dir);
    return r;
  }, [data, q, sv, cl, mn, sort, dir]);

  const pages = Math.max(1, Math.ceil(rows.length / PER));
  const view = rows.slice(page * PER, page * PER + PER);
  const onSort = (k) => { if (sort === k) setDir(-dir); else { setSort(k); setDir(-1); } setPage(0); };

  return (
    <div>
      <PageHead kick="Catalog" title="Candidate catalog">
        Every processed object with its out-of-fold planet probability and recovered parameters. Click a row for the
        full vetting sheet.
      </PageHead>

      <div className="controls">
        <input placeholder="search ID" value={q} onChange={(e) => { setQ(e.target.value); setPage(0); }} />
        <select value={sv} onChange={(e) => { setSv(e.target.value); setPage(0); }}>
          <option value="">all surveys</option>
          {data.meta.surveys.map((s) => <option key={s}>{s}</option>)}
        </select>
        <select value={cl} onChange={(e) => { setCl(e.target.value); setPage(0); }}>
          <option value="">all true classes</option>
          {["planet", "false pos", "ecl. binary", "non-transit"].map((c) => <option key={c}>{c}</option>)}
        </select>
        <label className="note">
          min P(planet){" "}
          <input type="number" min="0" max="1" step="0.05" value={mn} style={{ width: 74 }}
            onChange={(e) => { setMn(parseFloat(e.target.value) || 0); setPage(0); }} />
        </label>
        <span className="note">{rows.length.toLocaleString()} objects</span>
      </div>

      <div className="tbl-wrap">
        <div className="tbl-scroll">
          <table>
            <thead>
              <tr>
                {COLS.map(([k, l, n]) => (
                  <th key={k} className={n ? "n" : ""} style={{ cursor: "pointer" }} onClick={() => onSort(k)}>
                    {l}{sort === k ? (dir > 0 ? " ↑" : " ↓") : ""}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {view.map((r) => (
                <tr key={r.id + r.sv} style={{ cursor: "pointer" }} onClick={() => nav(`/object/${r.id}`)}>
                  <td className="mono">{r.id}</td>
                  <td>{r.sv}</td>
                  <td><span className={"badge " + badgeClass(r.y)}>{r.y}</span></td>
                  <td><span className={"badge " + badgeClass(r.pred)}>{r.pred}</span></td>
                  <td className="n">
                    <span className="bar"><i style={{ width: Math.round(r.pp * 100) + "%" }} /></span>
                    {r.pp.toFixed(2)}
                  </td>
                  <td className="n">{r.P || "-"}</td>
                  <td className="n">{r.dep || "-"}</td>
                  <td className="n">{r.dur || "-"}</td>
                  <td className="n">{r.sde || "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="pager">
        <button className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>Prev</button>
        <span>page {page + 1} / {pages}</span>
        <button className="btn" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next</button>
      </div>
    </div>
  );
}
