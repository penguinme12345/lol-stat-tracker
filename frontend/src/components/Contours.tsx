import { useMemo } from "react";

/**
 * Decorative topographic lines (a nod to the Rift's terrain). Deterministic, so the
 * picture is the same on every load; purely visual and hidden from screen readers.
 */
const PEAKS = [
  { x: 0.78, y: 0.3, rings: 11, step: 26, wobble: [0.11, 0.06], phase: 0.4 },
  { x: 0.12, y: 0.95, rings: 8, step: 30, wobble: [0.08, 0.09], phase: 2.1 },
];

function ring(cx: number, cy: number, r: number, wobble: number[], phase: number, k: number) {
  const pts: string[] = [];
  const n = 96;
  for (let i = 0; i <= n; i++) {
    const t = (i / n) * Math.PI * 2;
    const d =
      1 +
      wobble[0] * Math.sin(3 * t + phase + k * 0.18) +
      wobble[1] * Math.sin(5 * t - phase * 1.7 + k * 0.11) +
      0.03 * Math.sin(9 * t + k);
    pts.push(`${(cx + Math.cos(t) * r * d * 1.35).toFixed(1)},${(cy + Math.sin(t) * r * d).toFixed(1)}`);
  }
  return `M${pts.join("L")}Z`;
}

export function Contours({ width = 1200, height = 600, className }: { width?: number; height?: number; className?: string }) {
  const paths = useMemo(
    () =>
      PEAKS.flatMap((p) =>
        Array.from({ length: p.rings }, (_, k) => ring(p.x * width, p.y * height, 18 + k * p.step, p.wobble, p.phase, k)),
      ),
    [width, height],
  );
  return (
    <svg
      aria-hidden
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="xMidYMid slice"
      className={className}
      fill="none"
      stroke="currentColor"
      strokeWidth={1}
    >
      {paths.map((d, i) => (
        <path key={i} d={d} vectorEffect="non-scaling-stroke" />
      ))}
    </svg>
  );
}
