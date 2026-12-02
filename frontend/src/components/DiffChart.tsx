import { Area, AreaChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { C, axisTick, gridProps, tooltipStyle } from "../lib/chartTheme";
import type { TimelineEvent, TimelinePoint } from "../lib/api";
import { signed } from "../lib/format";

// Diverging single series: above zero = ahead (win green), below = behind (loss red), split at 0 with a gradient.
const AHEAD = C.win;
const BEHIND = C.loss;
const AXIS = C.faint;

const EVENT_STYLE: Record<string, { label: string; color: string }> = {
  kill: { label: "Kill", color: AHEAD },
  death: { label: "Death", color: BEHIND },
  dragon: { label: "Dragon", color: C.objective },
  baron_nashor: { label: "Baron", color: C.objective },
  riftherald: { label: "Herald", color: C.objective },
  horde: { label: "Grubs", color: C.objective },
  tower: { label: "Tower", color: AXIS },
};

export function DiffChart({
  series,
  dataKey,
  label,
  events = [],
  id,
}: {
  series: TimelinePoint[];
  dataKey: "gold_diff" | "xp_diff" | "cs_diff" | "team_gold_diff";
  label: string;
  events?: TimelineEvent[];
  id: string;
}) {
  const values = series.map((p) => (p[dataKey] as number | null) ?? 0);
  const max = Math.max(...values, 0);
  const min = Math.min(...values, 0);
  // Where zero falls inside the gradient (0 = top, 1 = bottom).
  const zero = max === min ? 0.5 : max / (max - min);

  if (series.every((p) => p[dataKey] == null)) {
    return <p className="py-10 text-center text-sm text-muted">No lane opponent data for this game.</p>;
  }
  if (max === 0 && min === 0) {
    return <p className="py-10 text-center text-sm text-muted">Dead even with your opponent the whole game.</p>;
  }

  return (
    <div className="h-56 w-full sm:h-64" role="img" aria-label={`${label} over time`}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={series} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <defs>
            <linearGradient id={`fill-${id}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset={0} stopColor={AHEAD} stopOpacity={0.22} />
              <stop offset={zero} stopColor={AHEAD} stopOpacity={0.05} />
              <stop offset={zero} stopColor={BEHIND} stopOpacity={0.05} />
              <stop offset={1} stopColor={BEHIND} stopOpacity={0.22} />
            </linearGradient>
            <linearGradient id={`line-${id}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset={zero} stopColor={AHEAD} />
              <stop offset={zero} stopColor={BEHIND} />
            </linearGradient>
          </defs>
          <CartesianGrid {...gridProps} />
          <XAxis
            dataKey="minute"
            type="number"
            domain={[0, "dataMax"]}
            tickFormatter={(m: number) => `${Math.round(m)}m`}
            stroke={AXIS}
            tick={axisTick}
            tickLine={false}
          />
          <YAxis
            stroke={AXIS}
            tick={axisTick}
            tickLine={false}
            axisLine={false}
            width={48}
            tickFormatter={(v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : String(v))}
          />
          <ReferenceLine y={0} stroke={C.muted} strokeOpacity={0.6} />
          {events
            .filter((e) => EVENT_STYLE[e.type])
            .map((e, i) => (
              <ReferenceLine
                key={`${e.type}-${i}`}
                x={e.minute}
                stroke={EVENT_STYLE[e.type].color}
                strokeOpacity={e.ally === false ? 0.35 : 0.7}
                strokeDasharray={e.type === "death" ? "4 3" : undefined}
              />
            ))}
          <Tooltip
            cursor={{ stroke: AXIS, strokeWidth: 1 }}
            {...tooltipStyle}
            labelFormatter={(m) => `Minute ${Math.round(Number(m))}`}
            formatter={(v) => [signed(Number(v)), label]}
          />
          <Area
            type="monotone"
            dataKey={dataKey}
            stroke={`url(#line-${id})`}
            strokeWidth={1.75}
            fill={`url(#fill-${id})`}
            isAnimationActive={false}
            activeDot={{ r: 4, strokeWidth: 2, stroke: C.surface }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

export function EventLegend({ events }: { events: TimelineEvent[] }) {
  const present = [...new Set(events.map((e) => e.type))].filter((t) => EVENT_STYLE[t]);
  if (!present.length) return null;
  return (
    <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
      {present.map((t) => (
        <li key={t} className="flex items-center gap-1.5">
          <span
            className="inline-block h-3 w-0 border-l-2"
            style={{ borderColor: EVENT_STYLE[t].color, borderStyle: t === "death" ? "dashed" : "solid" }}
          />
          {EVENT_STYLE[t].label}
        </li>
      ))}
      <li>Faded lines: enemy objectives</li>
    </ul>
  );
}
