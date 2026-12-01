import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { StatFormat } from "../lib/api";
import { statValue } from "../lib/format";

const LINE = "#e3c77a";
const GOAL = "#3fb68b";
const GRID = "#263042";
const AXIS = "#8a94a8";

/** Rolling 5-game average of the focus stat, with the goal marked. */
export function FocusChart({
  series,
  goal,
  label,
  fmt,
}: {
  series: { game: number; value: number | null }[];
  goal: number;
  label: string;
  fmt: StatFormat;
}) {
  const shown = series.slice(-40);
  const values = shown.map((p) => p.value).filter((v): v is number => v != null);
  if (values.length < 2) return null;
  const lo = Math.min(...values, goal);
  const hi = Math.max(...values, goal);
  const pad = (hi - lo) * 0.15 || 1;
  return (
    <div className="h-44 w-full" role="img" aria-label={`${label}, 5-game average, with your goal of ${statValue(goal, fmt)}`}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={shown} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="game" stroke={AXIS} tick={{ fontSize: 12 }} tickLine={false} tickFormatter={(g: number) => `#${g}`} />
          <YAxis
            domain={[lo - pad, hi + pad]}
            stroke={AXIS}
            tick={{ fontSize: 12 }}
            tickLine={false}
            axisLine={false}
            width={44}
            tickFormatter={(v: number) => statValue(v, fmt)}
          />
          <ReferenceLine
            y={goal}
            stroke={GOAL}
            strokeDasharray="5 4"
            label={{ value: "Goal", position: "insideTopRight", fill: GOAL, fontSize: 12 }}
          />
          <Tooltip
            cursor={{ stroke: AXIS, strokeWidth: 1 }}
            contentStyle={{ background: "#182030", border: `1px solid ${GRID}`, borderRadius: 8, color: "#e6eaf2" }}
            labelFormatter={(g) => `Game ${g}`}
            formatter={(v) => [statValue(Number(v), fmt), "5-game average"]}
          />
          <Line type="monotone" dataKey="value" stroke={LINE} strokeWidth={2} dot={false} connectNulls activeDot={{ r: 4 }} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
