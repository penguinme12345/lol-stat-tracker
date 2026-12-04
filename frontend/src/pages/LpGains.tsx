import { useMemo, useState } from "react";
import { Link, useLocation, useParams } from "react-router";
import { CartesianGrid, ComposedChart, Line, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, ChampionIcon, EmptyState, ErrorState, Skeleton, Stat, StatStrip, cx } from "../components/ui";
import type { LpPoint } from "../lib/api";
import { C, axisTick } from "../lib/chartTheme";
import { num, pct, rankLabel, roleLabel, signed, tierLabel } from "../lib/format";
import { useLp } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

const TIERS = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND", "MASTER"];
const TIER_COLOR: Record<string, string> = {
  IRON: "#7d7368",
  BRONZE: "#a8775a",
  SILVER: "#9aa3ad",
  GOLD: "#d0ad5f",
  PLATINUM: "#5fb8a8",
  EMERALD: "#4fbf7a",
  DIAMOND: "#7e9cf0",
  MASTER: "#c27ee0",
};
const SHORT: Record<string, string> = { I: "1", II: "2", III: "3", IV: "4" };
const DIVS = ["IV", "III", "II", "I"];

/** "G2" for the division a ladder value (100 per division, 400 per tier) starts in. */
function divisionTick(value: number) {
  const tier = TIERS[Math.min(7, Math.floor(value / 400))];
  if (tier === "MASTER") return `M ${value - 2800}`;
  return `${tier[0]}${SHORT[DIVS[Math.floor((value % 400) / 100)]]}`;
}

const KIND_TEXT = {
  exact: "Exact: the only game between two updates, so the whole LP change is this game's.",
  split: "Split: several games fell between two updates. Their total is exact; this game's share is estimated.",
  estimated: "Estimated: before we started tracking you, walked back from your first tracked rank.",
} as const;

export function LpGains() {
  const { player } = usePlayer();
  const lp = useLp(player.puuid);
  const [selected, setSelected] = useState<number | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);

  const chart = useMemo(() => {
    if (!lp.data?.available) return null;
    const pts = lp.data.points;
    // Estimated stretches get their own dashed line; the shared point joins the two.
    const rows = pts.map((p, i) => {
      const est = p.kind === "estimated";
      const nextEst = pts[i + 1]?.kind === "estimated";
      const prevEst = pts[i - 1]?.kind === "estimated";
      return {
        i,
        value: p.value,
        tracked: est ? null : p.value,
        estimated: est || nextEst || (prevEst && !est) ? p.value : null,
      };
    });
    const values = pts.map((p) => p.value);
    const lo = Math.max(0, Math.floor((Math.min(...values) - 30) / 100) * 100);
    const hi = Math.ceil((Math.max(...values) + 30) / 100) * 100;
    const ticks = [];
    for (let v = lo; v <= hi; v += 100) ticks.push(v);
    const bands = TIERS.map((t, i) => ({ tier: t, from: i * 400, to: t === "MASTER" ? 4000 : (i + 1) * 400 })).filter(
      (b) => b.to > lo && b.from < hi,
    );
    return { rows, lo, hi, ticks, bands };
  }, [lp.data]);

  if (lp.isPending) return <Skeleton className="h-[480px]" />;
  if (lp.isError) return <ErrorState error={lp.error} />;
  if (!lp.data.available || !chart) {
    return (
      <EmptyState title="No Ranked Solo/Duo rank yet">
        The LP graph starts once you're ranked in Solo/Duo. Each “Update games” saves your rank, and the LP of the games in between
        is worked out from it.
      </EmptyState>
    );
  }
  if (!lp.data.points.length) {
    return <EmptyState title="No Ranked Solo/Duo games yet">Play a ranked game and press “Update games”.</EmptyState>;
  }

  const { points, summary, current } = lp.data;
  const focus = points[hovered ?? selected ?? points.length - 1];
  const trackedShare = summary.games ? (summary.exact_games + summary.split_games) / summary.games : 0;

  return (
    <div className="space-y-5">
      <StatStrip>
        {current ? (
          <Stat label="Current rank" value={rankLabel(current).replace(" · ", " ")} hint={`${current.wins}W ${current.losses}L this season`} tone="gold" />
        ) : (
          <Stat label="Current rank" value="Unranked" hint="Riot shows no Solo/Duo rank right now (placements or a new season)" />
        )}
        <Stat
          label={summary.net_tracked != null ? "LP since tracking" : "LP, last games (est.)"}
          value={signed(summary.net_tracked ?? summary.net)}
          tone={(summary.net_tracked ?? summary.net) >= 0 ? "win" : "loss"}
          hint={`over ${summary.exact_games + summary.split_games || summary.games} games`}
        />
        <Stat
          label="Avg win / loss"
          value={
            <span>
              <span className="text-win">+{num(summary.avg_gain, 0)}</span> <span className="text-faint">/</span>{" "}
              <span className="text-loss">−{num(summary.avg_loss, 0)}</span>
            </span>
          }
          hint={summary.measured ? `measured from ${summary.exact_games} exact games` : "typical ±20 until 2+ exact wins and losses"}
        />
        <Stat label="Tracked games" value={pct(trackedShare)} hint={`${summary.exact_games} exact · ${summary.split_games} split · ${summary.estimated_games} est.`} />
      </StatStrip>

      <Card title="LP over time" action={<Legend />}>
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_260px]">
          <div className="h-[340px] sm:h-[400px]">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart
                data={chart.rows}
                margin={{ top: 8, right: 24, bottom: 0, left: -12 }}
                onMouseMove={(s) => setHovered(typeof s?.activeTooltipIndex === "number" ? s.activeTooltipIndex : null)}
                onMouseLeave={() => setHovered(null)}
                onClick={(s) => typeof s?.activeTooltipIndex === "number" && setSelected(s.activeTooltipIndex)}
              >
                {chart.bands.map((b) => (
                  <ReferenceArea
                    key={b.tier}
                    y1={Math.max(b.from, chart.lo)}
                    y2={Math.min(b.to, chart.hi)}
                    fill={TIER_COLOR[b.tier]}
                    fillOpacity={0.07}
                    stroke="none"
                    ifOverflow="hidden"
                  />
                ))}
                <CartesianGrid stroke={C.grid} strokeDasharray="2 4" vertical={false} />
                <XAxis
                  dataKey="i"
                  type="number"
                  domain={[0, Math.max(1, points.length - 1)]}
                  tick={axisTick}
                  tickLine={false}
                  axisLine={{ stroke: C.grid }}
                  ticks={xTicks(points.length)}
                  tickFormatter={(i: number) => shortDate(points[i]?.game_end_ms)}
                />
                <YAxis
                  domain={[chart.lo, chart.hi]}
                  ticks={chart.ticks}
                  tickFormatter={divisionTick}
                  tick={{ ...axisTick, fontSize: 10 }}
                  tickLine={false}
                  axisLine={false}
                  width={52}
                />
                <Tooltip cursor={{ stroke: C.muted, strokeDasharray: "3 3" }} content={() => null} />
                <Line dataKey="estimated" stroke={C.muted} strokeDasharray="4 4" strokeWidth={1.5} dot={false} connectNulls={false} isAnimationActive={false} />
                <Line
                  dataKey="tracked"
                  stroke={C.accent}
                  strokeWidth={2}
                  connectNulls={false}
                  isAnimationActive={false}
                  dot={(props: { cx?: number; cy?: number; index?: number }) => {
                    const p = points[props.index ?? 0];
                    if (props.cx == null || props.cy == null || !p || p.kind === "estimated") return <g key={props.index} />;
                    return <circle key={props.index} cx={props.cx} cy={props.cy} r={3} fill={p.win ? C.win : C.loss} stroke={C.surface} strokeWidth={1} />;
                  }}
                  activeDot={{ r: 5, fill: C.text }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <GameDetail p={focus} index={points.indexOf(focus)} total={points.length} />
        </div>
      </Card>

      <p className="text-sm text-muted">
        Riot doesn't publish the LP each game gave. Every “Update games” saves your rank, and the change between two saves is shared by
        the games in between: <span className="text-text">exact</span> when there was one game, <span className="text-text">split</span>{" "}
        when there were several. Games from before your first update are walked back from it at your average gain and loss and drawn
        dashed. Updating after every game or two keeps the graph exact. Tracking since {new Date(lp.data.tracking_since).toLocaleDateString()}.
      </p>
    </div>
  );
}

function Legend() {
  return (
    <span className="flex items-center gap-3 font-mono text-[10px] text-faint">
      <span className="flex items-center gap-1">
        <span className="h-0.5 w-4 bg-accent" /> tracked
      </span>
      <span className="flex items-center gap-1">
        <span className="w-4 border-t border-dashed border-muted" /> estimated
      </span>
    </span>
  );
}

function GameDetail({ p, index, total }: { p: LpPoint; index: number; total: number }) {
  const { server, slug } = useParams();
  const { search } = useLocation();
  return (
    <div className="flex flex-col rounded-sm border border-border bg-bg/40 p-4">
      <div className="flex items-center justify-between font-mono text-[11px]">
        <span className={cx("rounded-sm px-1.5 py-0.5 lowercase", p.win ? "bg-win text-bg" : "border border-loss/50 text-loss")}>
          {p.win ? "Victory" : "Defeat"}
        </span>
        <span className="text-muted">
          {new Date(p.game_end_ms).toLocaleDateString(undefined, { day: "numeric", month: "short" })} · game {index + 1}/{total}
        </span>
      </div>
      <div className="mt-4 flex items-center justify-center gap-3">
        <div className="text-center">
          <ChampionIcon champion={p.champion} size={44} className="mx-auto" />
          <div className="mt-1 text-xs">{p.champion}</div>
        </div>
        <span className="font-mono text-[11px] text-faint">vs</span>
        <div className="text-center">
          {p.opponent ? <ChampionIcon champion={p.opponent} size={44} className="mx-auto" /> : <div className="size-11" />}
          <div className="mt-1 text-xs text-muted">{p.opponent ?? "?"}</div>
        </div>
      </div>
      <div className={cx("tabular mt-4 text-4xl font-medium tracking-tight", p.lp_change >= 0 ? "text-win" : "text-loss")}>
        {p.kind !== "exact" && <span className="text-2xl text-muted">~</span>}
        {signed(p.lp_change)}
        <span className="ml-1 font-mono text-sm text-muted">LP</span>
      </div>
      <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
        <dt className="font-mono text-[11px] text-muted">rank after</dt>
        <dd className="tabular">
          {tierLabel(p.rank.tier)} {p.rank.division ?? ""} · {p.rank.lp} LP
        </dd>
        <dt className="font-mono text-[11px] text-muted">kda</dt>
        <dd className="tabular">
          {p.kills} / <span className="text-loss">{p.deaths}</span> / {p.assists}
        </dd>
        <dt className="font-mono text-[11px] text-muted">cs</dt>
        <dd className="tabular">
          {p.cs} ({num(p.cs_per_min)}/m)
        </dd>
        <dt className="font-mono text-[11px] text-muted">kill part.</dt>
        <dd className="tabular">{pct(p.kill_participation)}</dd>
        <dt className="font-mono text-[11px] text-muted">role</dt>
        <dd>{roleLabel(p.role)}</dd>
      </dl>
      <p className="mt-3 text-xs text-muted">{KIND_TEXT[p.kind]}</p>
      <Link to={`/p/${server}/${encodeURIComponent(slug ?? "")}/matches/${p.match_id}${search}`} className="mt-auto pt-3 font-mono text-xs text-accent hover:underline">
        open game →
      </Link>
    </div>
  );
}

function xTicks(n: number) {
  if (n <= 1) return [0];
  const count = Math.min(5, n);
  return Array.from({ length: count }, (_, k) => Math.round((k * (n - 1)) / (count - 1)));
}

const shortDate = (ms?: number) => (ms ? new Date(ms).toLocaleDateString(undefined, { day: "numeric", month: "short" }) : "");

