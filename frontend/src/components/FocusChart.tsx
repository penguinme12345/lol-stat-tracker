import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { StatFormat } from "../lib/api";
import { statValue } from "../lib/format";

import { C, axisTick, gridProps, tooltipStyle } from "../lib/chartTheme";

const LINE = C.text;
const GOAL = C.accent;
const AXIS = C.faint;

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
          <CartesianGrid {...gridProps} />
          <XAxis dataKey="game" stroke={AXIS} tick={axisTick} tickLine={false} tickFormatter={(g: number) => `#${g}`} />
          <YAxis
            domain={[lo - pad, hi + pad]}
            stroke={AXIS}
            tick={axisTick}
            tickLine={false}
            axisLine={false}
            width={44}
            tickFormatter={(v: number) => statValue(v, fmt)}
          />
          <ReferenceLine
            y={goal}
            stroke={GOAL}
            strokeDasharray="5 4"
            label={{ value: "goal", position: "insideTopRight", fill: GOAL, fontSize: 11, fontFamily: axisTick.fontFamily }}
          />
          <Tooltip
            cursor={{ stroke: AXIS, strokeWidth: 1 }}
            {...tooltipStyle}
            labelFormatter={(g) => `Game ${g}`}
            formatter={(v) => [statValue(Number(v), fmt), "5-game average"]}
          />
          <Line type="monotone" dataKey="value" stroke={LINE} strokeWidth={1.5} dot={false} connectNulls activeDot={{ r: 3.5, fill: GOAL, stroke: C.surface }} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
