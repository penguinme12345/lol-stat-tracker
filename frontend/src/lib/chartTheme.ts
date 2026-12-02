// Shared look for every chart, matching the tokens in index.css.
export const C = {
  text: "#ebe5d8",
  muted: "#948d7f",
  faint: "#625c51",
  grid: "#2a2721",
  surface: "#151411",
  surface2: "#1c1a16",
  accent: "#d4f26a",
  win: "#b5d95a",
  loss: "#f2785c",
  objective: "#c9b27c",
};

export const MONO = '"IBM Plex Mono", ui-monospace, monospace';

export const axisTick = { fontSize: 11, fontFamily: MONO, fill: C.muted };

export const gridProps = { stroke: C.grid, strokeDasharray: "2 4", vertical: false } as const;

export const tooltipStyle = {
  contentStyle: {
    background: C.surface2,
    border: `1px solid #3b372f`,
    borderRadius: 3,
    color: C.text,
    fontFamily: MONO,
    fontSize: 12,
    padding: "6px 10px",
  },
  labelStyle: { color: C.muted, marginBottom: 2 },
  itemStyle: { color: C.text, padding: 0 },
} as const;
