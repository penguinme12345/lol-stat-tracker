import { ChevronDown, Search } from "lucide-react";
import { Fragment, useMemo, useState } from "react";
import { Link, useLocation, useParams } from "react-router";
import { ChampionIcon, EmptyState, ErrorState, Skeleton, cx } from "../components/ui";
import type { Matchup } from "../lib/api";
import { num, pct, roleLabel, signed } from "../lib/format";
import { useMatchups, useMode } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

/** A label for how a lane matchup has gone, with the rule spelled out in the legend. Needs 3+ games. */
export function verdict(m: Matchup): { label: string; tone: string; rule: string } {
  if (m.games < 3) return { label: "Scouting", tone: "border-border text-faint", rule: "Fewer than 3 games: too few to call" };
  if (m.win_rate >= 0.65) return { label: "Prey", tone: "border-win/35 text-win", rule: "You win 65%+ of 3+ games" };
  if (m.win_rate <= 0.35) return { label: "Nemesis", tone: "border-loss/35 text-loss", rule: "You win 35% or less of 3+ games" };
  return { label: "Rival", tone: "border-border-strong text-muted", rule: "3+ games, between 35% and 65%" };
}

type SortKey = "games" | "win_rate" | "kda" | "cs_per_min" | "damage_per_min" | "kill_participation" | "cs_diff_15" | "gold_diff_15" | "lp";

const COLUMNS: { key: SortKey; label: string; title: string; className?: string }[] = [
  { key: "games", label: "Games", title: "Games against this champion in your lane" },
  { key: "lp", label: "LP", title: "Total LP from tracked Ranked Solo games (~ when partly estimated)" },
  { key: "win_rate", label: "Win rate", title: "Your win rate" },
  { key: "kda", label: "KDA", title: "Average kills / deaths / assists, and KDA ratio" },
  { key: "cs_per_min", label: "CS/m", title: "Your CS per minute" },
  { key: "damage_per_min", label: "Dmg/m", title: "Your damage to champions per minute" },
  { key: "kill_participation", label: "KP", title: "Kill participation" },
  { key: "cs_diff_15", label: "CS @15", title: "CS lead over this opponent at 15 minutes" },
  { key: "gold_diff_15", label: "Gold @15", title: "Gold lead over this opponent at 15 minutes" },
];

/** Phones show games and win rate; the rest is in each row's detail. */
const colVisibility = (key: SortKey) =>
  key === "games" || key === "win_rate" ? "" : key === "lp" ? "hidden sm:table-cell" : "hidden md:table-cell";

const ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"];

export function Matchups() {
  const { player } = usePlayer();
  const [mode] = useMode();
  const [role, setRole] = useState("");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean }>({ key: "games", desc: true });
  const [open, setOpen] = useState<string | null>(null);
  const data = useMatchups(player.puuid, mode, role);
  const { server, slug } = useParams();
  const { search } = useLocation();
  const base = `/p/${server}/${encodeURIComponent(slug ?? "")}`;

  const rows = useMemo(() => {
    const list = (data.data?.matchups ?? []).filter((m) => m.opponent.toLowerCase().includes(query.trim().toLowerCase()));
    const value = (m: Matchup) => (m[sort.key] as number | null) ?? -Infinity;
    return [...list].sort((a, b) => (sort.desc ? value(b) - value(a) : value(a) - value(b)) || b.games - a.games);
  }, [data.data, query, sort]);

  if (data.isPending) return <Skeleton className="h-96" />;
  if (data.isError) return <ErrorState error={data.error} />;

  const roleCounts = Object.fromEntries((data.data.roles ?? []).map((r) => [r.role, r.games]));
  const hasLp = rows.some((m) => m.lp != null);
  const columns = COLUMNS.filter((c) => c.key !== "lp" || hasLp);
  const toggle = (key: SortKey) => setSort((s) => (s.key === key ? { key, desc: !s.desc } : { key, desc: true }));
  const prey = rows.filter((m) => verdict(m).label === "Prey").length;
  const nemesis = rows.filter((m) => verdict(m).label === "Nemesis").length;

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
        <div className="flex overflow-hidden rounded-sm border border-border-strong" role="group" aria-label="Your role">
          {["", ...ROLES].map((r) => (
            <button
              key={r || "all"}
              onClick={() => setRole(r)}
              disabled={!!r && !roleCounts[r] && role !== r}
              className={cx(
                "flex-1 border-r border-border-strong px-2.5 py-1.5 font-mono text-[11px] lowercase last:border-r-0 disabled:text-faint/60 sm:flex-none",
                role === r ? "bg-accent text-bg" : "text-muted hover:text-text",
              )}
            >
              {r ? roleLabel(r) : "all"}
            </button>
          ))}
        </div>
        <label className="flex h-8 items-center gap-2 rounded-sm border border-border-strong px-2.5 sm:w-64">
          <Search className="size-3.5 text-faint" aria-hidden />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Find an opponent…"
            className="w-full bg-transparent text-sm placeholder:text-faint focus:outline-none"
            aria-label="Filter by opponent champion"
          />
        </label>
        <span className="font-mono text-[11px] text-muted sm:ml-auto">
          {data.data.games} games · <span className="text-win">{prey} prey</span> · <span className="text-loss">{nemesis} nemesis</span>
        </span>
      </div>

      {!rows.length ? (
        <EmptyState title="No matchups here">
          {query ? "No opponent matches that name." : "Play some Summoner's Rift games in this role and they show up here."}
        </EmptyState>
      ) : (
        <div className="overflow-hidden rounded-sm border border-border">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border text-left font-mono text-[11px] lowercase text-muted">
                <th className="w-8 py-3 pl-3 font-medium sm:pl-4">#</th>
                <th className="px-2 py-3 font-medium">Opponent</th>
                {columns.map((c) => (
                  <th
                    key={c.key}
                    title={c.title}
                    className={cx("px-2 py-3 text-right font-medium", colVisibility(c.key))}
                  >
                    <button onClick={() => toggle(c.key)} className={cx("lowercase hover:text-text", sort.key === c.key && "text-accent")}>
                      {c.label}
                      {sort.key === c.key ? (sort.desc ? " ↓" : " ↑") : ""}
                    </button>
                  </th>
                ))}
                <th className="w-8" />
              </tr>
            </thead>
            <tbody>
              {rows.map((m, index) => {
                const v = verdict(m);
                const expanded = open === m.opponent;
                return (
                  <Fragment key={m.opponent}>
                    <tr
                      className={cx("cursor-pointer border-b border-border last:border-0 hover:bg-surface", expanded && "bg-surface")}
                      onClick={() => setOpen(expanded ? null : m.opponent)}
                    >
                      <td className="tabular py-2 pl-3 font-mono text-xs text-faint sm:pl-4">{index + 1}</td>
                      <td className="px-2 py-2">
                        <div className="flex items-center gap-2.5">
                          <span className="font-mono text-[11px] text-faint">vs</span>
                          <ChampionIcon champion={m.opponent} size={32} />
                          <div className="min-w-0">
                            <div className="truncate font-medium">{m.opponent}</div>
                            <span title={v.rule} className={cx("inline-block rounded-sm border px-1 font-mono text-[10px] lowercase", v.tone)}>
                              {v.label}
                            </span>
                          </div>
                        </div>
                      </td>
                      {columns.map((c) => (
                        <td
                          key={c.key}
                          className={cx("tabular px-2 py-2 text-right", colVisibility(c.key))}
                        >
                          <Cell m={m} k={c.key} />
                        </td>
                      ))}
                      <td className="pr-3 text-right">
                        <ChevronDown className={cx("inline size-4 text-muted transition-transform", expanded && "rotate-180 text-accent")} aria-hidden />
                      </td>
                    </tr>
                    {expanded && (
                      <tr className="border-b border-border bg-surface">
                        <td colSpan={columns.length + 3} className="px-3 pb-4 sm:px-4">
                          <MatchupDetail m={m} base={base} search={search} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <p className="font-mono text-[11px] text-faint">
        Opponent = the enemy in your role. Prey: you win 65%+ (3+ games). Nemesis: 35% or less. Rival: in between. Scouting:
        under 3 games. LP comes from tracked Ranked Solo games only.
      </p>
    </div>
  );
}

function Cell({ m, k }: { m: Matchup; k: SortKey }) {
  switch (k) {
    case "games":
      return (
        <span>
          {m.games} <span className="text-xs text-muted">({m.wins}-{m.games - m.wins})</span>
        </span>
      );
    case "lp":
      return m.lp == null ? (
        <span className="text-faint">–</span>
      ) : (
        <span className={m.lp >= 0 ? "text-win" : "text-loss"} title={`${m.lp_games} tracked game${m.lp_games === 1 ? "" : "s"}`}>
          {m.lp_estimated ? "~" : ""}
          {signed(m.lp)}
        </span>
      );
    case "win_rate":
      return <span className={cx("font-medium", m.win_rate >= 0.5 ? "text-win" : "text-loss")}>{pct(m.win_rate, 1)}</span>;
    case "kda":
      return (
        <span className="whitespace-nowrap">
          {num(m.kills)} / <span className="text-loss">{num(m.deaths)}</span> / {num(m.assists)}{" "}
          <span className={cx(m.kda >= 3 ? "text-win" : m.kda < 2 ? "text-loss" : "text-muted")}>({num(m.kda)})</span>
        </span>
      );
    case "cs_per_min":
      return <>{num(m.cs_per_min)}</>;
    case "damage_per_min":
      return <>{m.damage_per_min == null ? "–" : Math.round(m.damage_per_min).toLocaleString()}</>;
    case "kill_participation":
      return <>{pct(m.kill_participation, 1)}</>;
    case "cs_diff_15":
      return <span className={(m.cs_diff_15 ?? 0) >= 0 ? "text-win" : "text-loss"}>{signed(m.cs_diff_15, 1)}</span>;
    case "gold_diff_15":
      return <span className={(m.gold_diff_15 ?? 0) >= 0 ? "text-win" : "text-loss"}>{signed(m.gold_diff_15)}</span>;
  }
}

function MatchupDetail({ m, base, search }: { m: Matchup; base: string; search: string }) {
  const stats: [string, React.ReactNode][] = [
    ["KDA", <Cell m={m} k="kda" />],
    ["CS/min", <Cell m={m} k="cs_per_min" />],
    ["Dmg/min", <Cell m={m} k="damage_per_min" />],
    ["Kill part.", <Cell m={m} k="kill_participation" />],
    ["CS @15", <Cell m={m} k="cs_diff_15" />],
    ["Gold @15", <Cell m={m} k="gold_diff_15" />],
  ];
  return (
    <div className="grid gap-4 pt-1 md:grid-cols-2">
      {/* On phones the table hides these columns, so the detail repeats them. */}
      <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm md:hidden">
        {stats.map(([label, value]) => (
          <Fragment key={label}>
            <dt className="font-mono text-[11px] lowercase text-muted">{label}</dt>
            <dd className="tabular text-right">{value}</dd>
          </Fragment>
        ))}
      </dl>
      <div>
        <div className="mb-1.5 font-mono text-[11px] lowercase text-muted">you played</div>
        <div className="flex flex-wrap gap-2">
          {Object.entries(m.your_champions).map(([champ, games]) => (
            <span key={champ} className="flex items-center gap-1.5 text-sm">
              <ChampionIcon champion={champ} size={24} />
              {champ} <span className="font-mono text-xs text-muted">×{games}</span>
            </span>
          ))}
        </div>
        {m.estimated_games > 0 && (
          <p className="mt-2 text-xs text-muted">
            In {m.estimated_games} of these games nobody on the enemy team was listed in your role, so the opponent is our best
            guess (closest CS at 10 minutes).
          </p>
        )}
      </div>
      <div>
        <div className="mb-1.5 font-mono text-[11px] lowercase text-muted">recent games</div>
        <div className="flex flex-wrap gap-1.5">
          {m.match_ids.map((id, i) => (
            <Link key={id} to={`${base}/matches/${id}${search}`} className="rounded-sm border border-border-strong px-2 py-0.5 font-mono text-[11px] text-muted hover:border-accent hover:text-accent">
              game {i + 1} →
            </Link>
          ))}
        </div>
      </div>
    </div>
  );
}
