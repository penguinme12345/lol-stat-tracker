import { Area, AreaChart, CartesianGrid, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { KeyMoment } from "../lib/api";

const AHEAD = "#3fb68b";
const BEHIND = "#e5534b";
const GRID = "#263042";
const AXIS = "#8a94a8";
const SURFACE = "#121722";

export function pct(p: number) {
  return `${Math.round(p * 100)}%`;
}

export function points(delta: number) {
  const v = Math.round(delta * 100);
  return `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v)} pts`;
}

/** Win chance (0-100%) per minute; green above 50%, red below, with the key moments marked on the curve. */
export function WinChanceChart({
  series,
  moments,
}: {
  series: { minute: number; win_prob: number }[];
  moments: KeyMoment[];
}) {
  const data = series.map((p) => ({ minute: p.minute, chance: p.win_prob * 100 }));
  const max = Math.max(...data.map((d) => d.chance), 50);
  const min = Math.min(...data.map((d) => d.chance), 50);
  // Where 50% falls inside the gradient (0 = top, 1 = bottom) for the chart's 0..100 domain.
  const split = 0.5;
  const at = (minute: number) => {
    // Chance at a moment's time, interpolated between the surrounding minutes.
    const i = data.findIndex((d) => d.minute >= minute);
    if (i <= 0) return data[Math.max(i, 0)]?.chance ?? 50;
    const a = data[i - 1];
    const b = data[i];
    return a.chance + ((b.chance - a.chance) * (minute - a.minute)) / (b.minute - a.minute || 1);
  };

  return (
    <div className="h-56 w-full sm:h-64" role="img" aria-label={`Win chance over time, from ${Math.round(min)}% to ${Math.round(max)}%`}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <defs>
            <linearGradient id="fill-winchance" x1="0" y1="0" x2="0" y2="1">
              <stop offset={0} stopColor={AHEAD} stopOpacity={0.35} />
              <stop offset={split} stopColor={AHEAD} stopOpacity={0.04} />
              <stop offset={split} stopColor={BEHIND} stopOpacity={0.04} />
              <stop offset={1} stopColor={BEHIND} stopOpacity={0.35} />
            </linearGradient>
            <linearGradient id="line-winchance" x1="0" y1="0" x2="0" y2="1">
              <stop offset={split} stopColor={AHEAD} />
              <stop offset={split} stopColor={BEHIND} />
            </linearGradient>
          </defs>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="minute"
            type="number"
            domain={[0, "dataMax"]}
            tickFormatter={(m: number) => `${Math.round(m)}m`}
            stroke={AXIS}
            tick={{ fontSize: 12 }}
            tickLine={false}
          />
          <YAxis
            domain={[0, 100]}
            ticks={[0, 25, 50, 75, 100]}
            stroke={AXIS}
            tick={{ fontSize: 12 }}
            tickLine={false}
            axisLine={false}
            width={40}
            tickFormatter={(v: number) => `${v}%`}
          />
          <ReferenceLine y={50} stroke={AXIS} />
          <Tooltip
            cursor={{ stroke: AXIS, strokeWidth: 1 }}
            contentStyle={{ background: "#182030", border: `1px solid ${GRID}`, borderRadius: 8, color: "#e6eaf2" }}
            labelFormatter={(m) => `Minute ${Math.round(Number(m))}`}
            formatter={(v) => [`${Math.round(Number(v))}%`, "Win chance"]}
          />
          {/* Chart is a fixed 0..100 domain, so the 50% split is always the vertical middle. */}
          <Area
            type="monotone"
            dataKey="chance"
            stroke="url(#line-winchance)"
            strokeWidth={2}
            fill="url(#fill-winchance)"
            baseValue={50}
            isAnimationActive={false}
            activeDot={{ r: 4, strokeWidth: 2, stroke: SURFACE }}
          />
          {moments.map((m) => (
            <ReferenceDot
              key={`${m.minute}-${m.text}`}
              x={m.minute}
              y={at(m.minute)}
              r={5}
              fill={m.impact >= 0 ? AHEAD : BEHIND}
              stroke={SURFACE}
              strokeWidth={2}
              ifOverflow="visible"
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
