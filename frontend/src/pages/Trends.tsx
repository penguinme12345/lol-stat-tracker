import { CartesianGrid, ComposedChart, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import { Card, EmptyState, ErrorState, Skeleton, Stat, StatStrip } from "../components/ui";
import type { MatchRow } from "../lib/api";
import { C, axisTick, gridProps, tooltipStyle } from "../lib/chartTheme";
import { pct } from "../lib/format";
import { useMatches, useMode, useReport } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

const LINE = C.accent;
const DOT = C.muted;
const WINDOW = 5;

interface Metric {
  key: keyof MatchRow;
  title: string;
  format: (v: number) => string;
  better: "higher" | "lower";
}

const METRICS: Metric[] = [
  { key: "cs_per_min", title: "CS per minute", format: (v) => v.toFixed(1), better: "higher" },
  { key: "deaths", title: "Deaths", format: (v) => v.toFixed(1), better: "lower" },
  { key: "gold_diff_10", title: "Gold vs lane @10", format: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`, better: "higher" },
  { key: "kill_participation", title: "Kill participation", format: (v) => `${Math.round(v * 100)}%`, better: "higher" },
  { key: "vision_per_min", title: "Vision per minute", format: (v) => v.toFixed(2), better: "higher" },
  { key: "damage_per_min", title: "Damage per minute", format: (v) => String(Math.round(v)), better: "higher" },
];

function rolling(values: number[], window: number) {
  return values.map((_, i) => {
    const slice = values.slice(Math.max(0, i - window + 1), i + 1);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });
}

export function Trends() {
  const { player } = usePlayer();
  const [mode] = useMode();
  const matches = useMatches(player.puuid, 100, mode);
  const report = useReport(player.puuid, mode);

  if (matches.isPending) return <Skeleton className="h-96" />;
  if (matches.isError) return <ErrorState error={matches.error} />;
  const games = [...(matches.data ?? [])].reverse(); // oldest first
  if (games.length < 3) return <EmptyState title="Not enough games for trends">Trends need at least 3 Summoner's Rift games.</EmptyState>;

  const winRolling = rolling(games.map((g) => g.win), 10);
  const winState = report.data?.report.weekly?.win_state;

  return (
    <div className="space-y-5">
      <StatStrip>
        <Stat label="Win rate, last 10" value={pct(winRolling.at(-1))} tone={(winRolling.at(-1) ?? 0) >= 0.5 ? "win" : "loss"} />
        <Stat label="Lead conversion" value={pct(winState?.lead_conversion_rate)} hint="Wins when ahead at 15" />
        <Stat label="Comeback rate" value={pct(winState?.comeback_rate)} hint="Wins when behind at 15" />
        <Stat label="Throw rate" value={pct(winState?.throw_rate)} hint="Losses when ahead at 15" />
      </StatStrip>

      <p className="text-sm text-muted">
        Dots are single games. The green line is your {WINDOW}-game average, oldest game on the left.
      </p>

      <div className="grid gap-5 md:grid-cols-2">
        {METRICS.map((m) => {
          const raw = games.map((g) => Number(g[m.key] ?? 0));
          const avg = rolling(raw, WINDOW);
          const data = games.map((g, i) => ({ game: i + 1, value: raw[i], avg: avg[i], champion: g.champion }));
          const first = avg[Math.min(WINDOW - 1, avg.length - 1)];
          const last = avg.at(-1) ?? 0;
          const improving = m.better === "higher" ? last > first : last < first;
          return (
            <Card
              key={m.key}
              title={m.title}
              action={
                <span className="tabular font-mono text-xs">
                  {m.format(last)}{" "}
                  <span className={improving ? "text-win" : "text-loss"}>{improving ? "↑ improving" : "↓ slipping"}</span>
                </span>
              }
            >
              <div className="h-48" role="img" aria-label={`${m.title} per game with ${WINDOW}-game average`}>
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
                    <CartesianGrid {...gridProps} />
                    <XAxis dataKey="game" stroke={C.faint} tick={axisTick} tickLine={false} />
                    <YAxis stroke={C.faint} tick={axisTick} tickLine={false} axisLine={false} width={44} tickFormatter={(v: number) => m.format(v)} />
                    <Tooltip
                      {...tooltipStyle}
                      labelFormatter={(g) => `Game ${g}`}
                      formatter={(v, name) => [m.format(Number(v)), name === "avg" ? `${WINDOW}-game average` : "This game"]}
                    />
                    <Scatter dataKey="value" fill={DOT} fillOpacity={0.45} shape={(p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={2.25} fill={DOT} fillOpacity={0.5} />} isAnimationActive={false} />
                    <Line type="monotone" dataKey="avg" stroke={LINE} strokeWidth={1.75} dot={false} isAnimationActive={false} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </Card>
          );
        })}
      </div>
    </div>
  );
}
