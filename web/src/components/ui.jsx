export function PageHead({ kick, title, children }) {
  return (
    <div className="page-h">
      {kick && <div className="kick">{kick}</div>}
      <h2>{title}</h2>
      {children && <p>{children}</p>}
    </div>
  );
}

export function Stat({ k, v, unit, d }) {
  return (
    <div className="card stat">
      <div className="k">{k}</div>
      <div className="v">
        {v} {unit && <small>{unit}</small>}
      </div>
      {d && <div className="d">{d}</div>}
    </div>
  );
}

export function Card({ title, children, style }) {
  return (
    <div className="card" style={style}>
      {title && <h3>{title}</h3>}
      {children}
    </div>
  );
}

export function Table({ head, rows }) {
  return (
    <div className="tbl-wrap">
      <table>
        <thead>
          <tr>
            {head.map((h, i) => (
              <th key={i} className={h.n ? "n" : ""}>
                {h.label ?? h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={r.hi ? "hi" : ""}>
              {r.cells.map((c, j) => (
                <td key={j} className={head[j]?.n ? "n" : ""}>
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function LiveBar({ children }) {
  return (
    <div className="livecard">
      <span className="pulse" />
      <div>{children}</div>
    </div>
  );
}

export const Num = ({ children }) => <span className="hlnum mono">{children}</span>;
