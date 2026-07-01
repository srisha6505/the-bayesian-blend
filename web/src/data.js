import { useEffect, useState, createContext, useContext, createElement } from "react";

// Data source. Swap this URL for the backend endpoint when it is ready.
const DATA_URL = "/chhaya.json";

const Ctx = createContext(null);

export function DataProvider({ children }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    fetch(DATA_URL)
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then(setData)
      .catch(setErr);
  }, []);
  return createElement(Ctx.Provider, { value: { data, err } }, children);
}

export const useData = () => useContext(Ctx);

// ---- shared formatting + palette helpers ----
export const CLASS_COLOR = {
  planet: "#5c8a5c",
  "false pos": "#b98a3e",
  "ecl. binary": "#b5654a",
  "non-transit": "#6d829e",
};
export const badgeClass = (c) =>
  ({ planet: "b-planet", "ecl. binary": "b-ecl", "false pos": "b-false", "non-transit": "b-non" }[c] || "");
export const fmt = (v, d = 3) => (v == null || v === "" ? "-" : Number(v).toFixed(d));
