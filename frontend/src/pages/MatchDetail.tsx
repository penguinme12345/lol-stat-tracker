import { ArrowLeft } from "lucide-react";
import { Link, useLocation, useParams } from "react-router";
import { DiffChart, EventLegend } from "../components/DiffChart";
import { WinChanceChart, pct, points } from "../components/WinChanceChart";
import { Badge, Card, ChampionBackdrop, ChampionIcon, EmptyState, ErrorState, ItemIcon, Label, Skeleton, Stat, StatStrip, cx } from "../components/ui";
import type { ExplanationFactor, GameExplanation, ScoreboardRow, TurningPoint, TurningPoints, WinProbability } from "../lib/api";
import { duration, kda, num, queueLabel, roleLabel, signed, timeAgo } from "../lib/format";
import { useMatchDetail } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

export function MatchDetail() {
  const { player } = usePlayer();
  const { matchId = "", server, slug } = useParams();
  const detail = useMatchDetail(player.puuid, matchId);
  const { search } = useLocation();
  const back = `/p/${server}/${encodeURIComponent(slug ?? "")}/matches${search}`;

  if (detail.isPending) return <Skeleton className="h-[600px]" />;
  if (detail.isError) return <ErrorState error={detail.error} />;

  const d = detail.data;
  const me = d.scoreboard.find((p) => p.is_player);
  const win = me?.win ?? false;
  const allies = d.scoreboard.filter((p) => p.team_id === d.team_id);
  const enemies = d.scoreboard.filter((p) => p.team_id !== d.team_id);
  const f = d.player;
  const timeline = d.timeline;
  const opponentLabel = d.opponent_estimated ? "likely lane opponent" : "lane opponent";

  return (
    <div className="space-y-5">
      <Link to={back} className="inline-flex items-center gap-1 font-mono text-xs text-muted hover:text-text">
        <ArrowLeft className="size-3.5" aria-hidden /> all matches
      </Link>

      <div className="relative -mx-4 overflow-hidden border-y border-border sm:mx-0 sm:rounded-sm sm:border">
        <ChampionBackdrop champion={me?.champion} />
        <div className="relative flex min-h-[150px] items-end gap-4 p-4 sm:min-h-[170px] sm:p-6">
          {me && <ChampionIcon champion={me.champion} size={56} className="border border-border-strong" />}
          <div>
            <div className={cx("font-mono text-xs lowercase", win ? "text-win" : "text-loss")}>{win ? "Victory" : "Defeat"}</div>
            <div className="text-2xl font-medium tracking-tight sm:text-3xl">{me?.champion}</div>
            <div className="mt-1 font-mono text-[11px] text-muted">
              {roleLabel(me?.role).toLowerCase()} · {queueLabel(d.queue_id).toLowerCase()} · {duration(d.duration_min)} ·{" "}
              {timeAgo(d.game_end_ms)}
            </div>
          </div>
        </div>
      </div>

      <StatStrip>
        <Stat label="K / D / A" value={me ? `${me.kills}/${me.deaths}/${me.assists}` : "–"} hint={me ? `${kda(me.kills, me.deaths, me.assists)} KDA` : undefined} />
        <Stat label="CS per minute" value={num(f.cs_per_min as number)} />
        <Stat
          label="Gold vs lane @10"
          value={signed(f.gold_diff_10 as number)}
          tone={((f.gold_diff_10 as number) ?? 0) >= 0 ? "win" : "loss"}
        />
        <Stat label="Kill participation" value={`${Math.round(((f.kill_participation as number) ?? 0) * 100)}%`} />
      </StatStrip>

      {d.win_probability?.available && d.win_probability.turning_points && (
        <WhyCard tp={d.win_probability.turning_points} win={win} />
      )}

      <WinChanceCard wp={d.win_probability} />

      {d.explanation && <ExplanationCard explanation={d.explanation} win={win} />}

      {timeline ? (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card title={timeline.has_opponent ? `Gold vs ${opponentLabel}` : "Gold vs enemy team average"}>
            <DiffChart id="lane" series={timeline.series} dataKey="gold_diff" label="Gold diff" events={timeline.events} />
            <EventLegend events={timeline.events} />
          </Card>
          <Card title="Team gold lead">
            <DiffChart
              id="team"
              series={timeline.series}
              dataKey="team_gold_diff"
              label="Team gold diff"
              events={timeline.events.filter((e) => e.type !== "kill" && e.type !== "death" && e.type !== "assist")}
            />
            <p className="mt-2 text-xs text-muted">Above the line: your team is ahead in total gold.</p>
          </Card>
          <Card title={`CS vs ${opponentLabel}`}>
            <DiffChart id="cs" series={timeline.series} dataKey="cs_diff" label="CS diff" />
          </Card>
          <Card title={`XP vs ${opponentLabel}`}>
            <DiffChart id="xp" series={timeline.series} dataKey="xp_diff" label="XP diff" />
          </Card>
        </div>
      ) : (
        <EmptyState title="No timeline for this game">Riot didn't return minute-by-minute data for this match.</EmptyState>
      )}

      <div className="space-y-5">
        <TeamTable title="Your team" rows={allies} win={win} />
        <TeamTable title="Enemy team" rows={enemies} win={!win} estimated={d.opponent_estimated} />
      </div>
    </div>
  );
}

function TeamTable({
  title,
  rows,
  win,
  estimated = false,
}: {
  title: string;
  rows: ScoreboardRow[];
  win: boolean;
  estimated?: boolean;
}) {
  return (
    <Card title={title} action={<Badge tone={win ? "win" : "loss"}>{win ? "Victory" : "Defeat"}</Badge>}>
      <div className="-mx-4 overflow-x-auto px-4 sm:-mx-5 sm:px-5">
        <table className="w-full min-w-[560px] text-sm">
          <thead>
            <tr className="text-left font-mono text-[11px] lowercase text-muted">
              <th className="pb-2 font-medium">Player</th>
              <th className="pb-2 font-medium">KDA</th>
              <th className="pb-2 font-medium">CS</th>
              <th className="pb-2 font-medium">Damage</th>
              <th className="pb-2 font-medium">Items</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((p) => (
              <tr key={p.participant_id} className={cx("border-t border-border", p.is_player && "bg-accent/[0.04]")}>
                <td className="py-2 pr-3">
                  <div className="flex items-center gap-2">
                    <ChampionIcon champion={p.champion} size={28} />
                    <div className="min-w-0">
                      <div className={cx("max-w-36 truncate", p.is_player && "font-medium text-accent")}>{p.riot_id}</div>
                      <div className="text-xs text-muted">
                        {roleLabel(p.role)}
                        {p.is_opponent && (estimated ? " · likely lane opponent" : " · lane opponent")}
                      </div>
                    </div>
                  </div>
                </td>
                <td className="tabular py-2 pr-3">
                  {p.kills}/{p.deaths}/{p.assists}
                </td>
                <td className="tabular py-2 pr-3">{p.cs}</td>
                <td className="tabular py-2 pr-3">{(p.damage / 1000).toFixed(1)}k</td>
                <td className="py-2">
                  <div className="flex gap-0.5">
                    {p.items.map((item, i) => (
                      <ItemIcon key={i} itemId={item} size={22} />
                    ))}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function clock(minute: number) {
  const total = Math.round(minute * 60);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

function WinChanceCard({ wp }: { wp: WinProbability | undefined }) {
  if (!wp) return null;
  if (!wp.available) {
    if (wp.reason === "no_timeline" || wp.games_needed == null) return null;
    return (
      <Card title="Win chance">
        <p className="text-sm text-muted">
          The minute-by-minute win chance appears once the site has learned from {wp.games_needed} games (
          {wp.games_cached ?? 0} so far). Every player who looks themselves up adds their games.
        </p>
      </Card>
    );
  }
  const start = wp.series[0]?.win_prob ?? 0.5;
  const end = wp.series[wp.series.length - 1]?.win_prob ?? 0.5;
  const yours = wp.your_events_total_impact;
  return (
    <Card title="Win chance">
      <div className="grid gap-5 lg:grid-cols-[1fr_320px]">
        <div>
          <WinChanceChart series={wp.series} moments={wp.moments} />
          <p className="mt-2 text-xs text-muted">
            Your team's chance of winning at each minute, from {pct(start)} to {pct(end)}. Dots mark the moments
            below. Estimated from {wp.model.games.toLocaleString()} games the site has analyzed.
          </p>
        </div>
        <div>
          <Label className="mb-3">Moments that swung it</Label>
          {wp.moments.length ? (
            <ol className="space-y-2">
              {wp.moments.map((m) => (
                <li key={`${m.minute}-${m.text}`} className="flex items-start gap-3 text-sm">
                  <span className="tabular w-11 shrink-0 font-mono text-xs leading-5 text-muted">{clock(m.minute)}</span>
                  <span className="min-w-0 flex-1">
                    {m.text}
                    <span className="block text-xs text-muted">at {pct(m.win_prob_before)} win chance</span>
                  </span>
                  <Badge tone={m.impact >= 0 ? "win" : "loss"}>{points(m.impact)}</Badge>
                </li>
              ))}
            </ol>
          ) : (
            <p className="text-sm text-muted">No single event moved this game much.</p>
          )}
          {yours != null && (
            <p className="mt-3 border-t border-border pt-3 text-xs text-muted">
              Your own kills and deaths added up to <span className="text-text">{points(yours)}</span> of win chance.
            </p>
          )}
        </div>
      </div>
    </Card>
  );
}

/** Which of the player's stats pushed this game's predicted result up or down, from a model that passed its tests. */
function ExplanationCard({ explanation, win }: { explanation: GameExplanation; win: boolean }) {
  const { helped, hurt, source } = explanation;
  if (!helped.length && !hurt.length) return null;
  const biggest = Math.max(...[...helped, ...hurt].map((f) => Math.abs(f.impact)), 0.01);
  const who = source === "population" ? "games from players across ranks" : "your own games";
  return (
    <Card title={win ? "What won this game" : "What decided this game"}>
      <div className="grid gap-5 md:grid-cols-2">
        <FactorList title="Helped you" factors={helped} biggest={biggest} tone="win" empty="Nothing stood out in your favor." />
        <FactorList title="Hurt you" factors={hurt} biggest={biggest} tone="loss" empty="Nothing stood out against you." />
      </div>
      <p className="mt-4 text-xs text-muted">
        From a model trained on {who}, compared with a typical game at your rank (or your own typical game when the site lacks rank data). It shows what usually goes
        with winning or losing, not the only reason.
      </p>
    </Card>
  );
}

function FactorList({
  title,
  factors,
  biggest,
  tone,
  empty,
}: {
  title: string;
  factors: ExplanationFactor[];
  biggest: number;
  tone: "win" | "loss";
  empty: string;
}) {
  return (
    <div>
      <Label className="mb-2">{title}</Label>
      {factors.length ? (
        <ul className="space-y-3">
          {factors.map((f) => (
            <li key={f.feature}>
              <div className="flex items-baseline justify-between gap-3 text-sm">
                <span className="font-medium">{f.label}</span>
                <span className="tabular text-muted">
                  <span className="text-text">{f.value_text}</span> vs {f.typical_text} typical
                </span>
              </div>
              <div className="mt-1 h-1.5 bg-surface-2">
                <div
                  className={cx("h-full", tone === "win" ? "bg-win" : "bg-loss")}
                  style={{ width: `${Math.max(6, (Math.abs(f.impact) / biggest) * 100)}%` }}
                />
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-sm text-muted">{empty}</p>
      )}
    </div>
  );
}

const FAULT: Record<TurningPoint["fault"], { label: string; tone: "loss" | "gold" | "neutral"; title: string }> = {
  you: { label: "on you", tone: "loss", title: "You died first, were caught alone, or were already dead when it started" },
  shared: { label: "partly you", tone: "gold", title: "You died, but after the fight had already turned" },
  team: { label: "team", tone: "neutral", title: "You didn't die in this one" },
};

/** "Why did I lose": the two or three plays that cost the most win chance, whose they were, and how much. */
function WhyCard({ tp, win }: { tp: TurningPoints; win: boolean }) {
  const top = tp.costly.slice(0, 3);
  if (win && !top.length) return null;
  const peak = tp.peak;
  const total = top.reduce((a, p) => a + p.swing, 0);
  const yours = top.filter((p) => p.fault === "you").reduce((a, p) => a + p.swing, 0);
  const partly = top.filter((p) => p.fault === "shared").length;
  const biggest = Math.max(...top.map((p) => Math.abs(p.swing)), 0.01);

  let headline: string;
  if (win) headline = top.length === 1 ? "You won, but one play nearly let them back in." : `You won, but these ${top.length} plays cost your team the most.`;
  else if (!top.length) headline = "No single play lost this one. It slipped away a little at a time.";
  else if (peak && peak.win_prob >= 0.6)
    headline = `You were ${pct(peak.win_prob)} to win at ${clock(peak.minute)}. ${top.length === 1 ? "This play" : `These ${top.length} plays`} took it away.`;
  else headline = `Your team never got above ${pct(peak?.win_prob ?? 0.5)}. ${top.length === 1 ? "This play" : `These ${top.length} plays`} cost the most.`;

  return (
    <Card title={win ? "Where it slipped" : "Why you lost"}>
      <p className="border-l-2 border-accent pl-4 text-xl leading-snug font-medium tracking-tight sm:text-2xl">{headline}</p>
      {top.length > 0 && (
        <ol className="mt-5 divide-y divide-border border-y border-border">
          {top.map((p, i) => {
            const fault = FAULT[p.fault];
            return (
              <li key={`${p.minute}-${p.title}`} className="grid grid-cols-[auto_1fr_auto] items-start gap-x-3 gap-y-2 py-3 sm:gap-x-5">
                <span className="tabular pt-0.5 font-mono text-[11px] text-faint">{String(i + 1).padStart(2, "0")}</span>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
                    <span className="tabular font-mono text-xs text-muted">{clock(p.minute)}</span>
                    <span className="font-medium">{p.title}</span>
                  </div>
                  {p.detail && <p className="mt-1 text-sm text-muted">{p.detail}</p>}
                  <div className="mt-2 flex items-center gap-2">
                    <Badge tone={fault.tone} title={fault.title}>
                      {fault.label}
                    </Badge>
                    <span className="tabular font-mono text-[11px] text-faint">
                      {pct(p.win_prob_before)} → {pct(p.win_prob_after)}
                    </span>
                  </div>
                  <div className="mt-2 h-1 max-w-sm bg-surface-2">
                    <div className="h-full bg-loss" style={{ width: `${Math.max(6, (Math.abs(p.swing) / biggest) * 100)}%` }} />
                  </div>
                </div>
                <div className="text-right">
                  <div className="tabular font-mono text-xl leading-none text-loss sm:text-2xl">{points(p.swing)}</div>
                  <div className="mt-1 font-mono text-[10px] text-faint">win chance</div>
                </div>
              </li>
            );
          })}
        </ol>
      )}
      {top.length > 0 && (
        <p className="mt-3 text-xs text-muted">
          {yours < 0 ? (
            <>
              <span className="text-text">{points(yours)}</span> of the {points(total)} came from plays that started with you.
            </>
          ) : partly ? (
            <>You died in {partly === 1 ? "one of these" : `${partly} of these`}, but only after the fight had already turned.</>
          ) : (
            <>You weren't the one who died in any of these.</>
          )}{" "}
          A play is a fight and whatever it led to within 30 seconds. Points are the change in your team's win chance.
        </p>
      )}
    </Card>
  );
}
