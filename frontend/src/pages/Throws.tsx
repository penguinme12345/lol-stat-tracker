import { Link, useLocation, useParams } from "react-router";
import { points } from "../components/WinChanceChart";
import { Badge, Card, ChampionIcon, EmptyState, ErrorState, Label, ResultChip, Skeleton, Stat, StatStrip, cx } from "../components/ui";
import type { Throws as ThrowsData } from "../lib/api";
import { pct, queueLabel, timeAgo } from "../lib/format";
import { useMode, useThrows } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

function clock(minute: number) {
  const total = Math.round(minute * 60);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

const PATTERN_TIP: Record<string, string> = {
  caught_alone: "Two or more enemies and no teammate in the fight. Before moving alone, check how many enemies are missing.",
  before_objective: "Your death left your team a player short right before the enemy took a dragon, Herald or Baron.",
  first_down: "You were the first one your team lost, and the fight fell apart from there.",
  other: "You died in a fight that was already going badly.",
};

/** Your throws: across recent games, the plays that cost your team the most win chance and started with you. */
export function Throws() {
  const { player } = usePlayer();
  const [mode] = useMode();
  const throws = useThrows(player.puuid, mode);

  if (throws.isPending) return <Skeleton className="h-[600px]" />;
  if (throws.isError) return <ErrorState error={throws.error} />;
  const t = throws.data;
  if (!t.available) {
    return (
      <EmptyState title="Not ready yet">
        Throws use the site's win-chance model, which appears once it has learned from {t.games_needed ?? 150} games (
        {t.games_cached ?? 0} so far).
      </EmptyState>
    );
  }
  if (!t.games) return <EmptyState title="No games with a timeline in this mode">Pick another mode above.</EmptyState>;
  return <ThrowsView t={t} />;
}

function ThrowsView({ t }: { t: Extract<ThrowsData, { available: true }> }) {
  const { server, slug } = useParams();
  const { search } = useLocation();
  const match = (id: string) => `/p/${server}/${encodeURIComponent(slug ?? "")}/matches/${id}${search}`;
  const top = t.patterns[0];
  const biggestPattern = Math.max(...t.patterns.map((p) => Math.abs(p.cost)), 0.01);
  const games = [...t.per_game].reverse(); // oldest first
  const biggestGame = Math.max(...games.map((g) => Math.abs(g.your_cost)), 0.05);

  let headline: string;
  if (!t.your_plays) headline = `In your last ${t.games} games, none of the costliest plays started with you.`;
  else if (top)
    headline = `Your costliest habit: ${top.label.toLowerCase()}. It happened ${top.count} time${top.count === 1 ? "" : "s"} in your last ${t.games} games and cost your team about ${points(top.cost / top.count)} of win chance each time.`;
  else headline = "";

  return (
    <div className="space-y-5">
      <StatStrip>
        <Stat label="Games checked" value={t.games} hint={`${t.losses} losses`} />
        <Stat label="Thrown games" value={t.thrown} tone={t.thrown ? "loss" : undefined} hint={`Lost after reaching ${pct(t.thrown_peak)}`} />
        <Stat
          label="Your plays per game"
          value={t.your_cost_per_game != null ? points(t.your_cost_per_game) : "–"}
          tone={(t.your_cost_per_game ?? 0) < 0 ? "loss" : undefined}
          hint="Win chance lost to plays that started with you"
        />
        <Stat label="Share on you" value={pct(t.your_share)} hint="Of the win chance lost in big plays" />
      </StatStrip>

      {headline && (
        <Card title="In short">
          <p className="border-l-2 border-accent pl-4 text-xl leading-snug font-medium tracking-tight sm:text-2xl">{headline}</p>
          {top && <p className="mt-3 max-w-3xl text-sm text-muted">{PATTERN_TIP[top.key]}</p>}
        </Card>
      )}

      <div className="grid gap-5 lg:grid-cols-[1fr_1.4fr]">
        <Card title="How it happens">
          {t.patterns.length ? (
            <ul className="space-y-4">
              {t.patterns.map((p) => (
                <li key={p.key}>
                  <div className="flex items-baseline justify-between gap-3 text-sm">
                    <span className="font-medium">{p.label}</span>
                    <span className="tabular font-mono text-xs text-muted">
                      {p.count}× · <span className="text-loss">{points(p.cost)}</span>
                    </span>
                  </div>
                  <div className="mt-1.5 h-1.5 bg-surface-2">
                    <div className="h-full bg-loss" style={{ width: `${Math.max(4, (Math.abs(p.cost) / biggestPattern) * 100)}%` }} />
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-muted">Nothing that started with you cost much.</p>
          )}
          <p className="mt-4 text-xs text-muted">
            A play is a fight and whatever it led to within 30 seconds. It counts as yours when you died first, were
            caught alone, or were already dead when it started.
          </p>
        </Card>

        <Card title="Your costliest plays">
          {t.worst.length ? (
            <ol className="divide-y divide-border">
              {t.worst.map((p, i) => (
                <li key={`${p.match_id}-${p.minute}`}>
                  <Link to={match(p.match_id)} className="group grid grid-cols-[auto_auto_1fr_auto] items-center gap-3 py-2.5">
                    <span className="tabular font-mono text-[11px] text-faint">{String(i + 1).padStart(2, "0")}</span>
                    <ChampionIcon champion={p.champion} size={32} />
                    <div className="min-w-0">
                      <div className="truncate text-sm group-hover:text-accent">{p.title}</div>
                      <div className="tabular font-mono text-[11px] text-muted">
                        {clock(p.minute)} · {p.champion.toLowerCase()} · {timeAgo(p.game_end_ms)}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <ResultChip win={p.win} />
                      <span className="tabular w-16 text-right font-mono text-sm text-loss">{points(p.swing)}</span>
                    </div>
                  </Link>
                </li>
              ))}
            </ol>
          ) : (
            <p className="text-sm text-muted">No costly plays started with you.</p>
          )}
        </Card>
      </div>

      <Card title="Game by game" action={<span className="font-mono text-[11px] text-faint">oldest → newest</span>}>
        <div className="flex h-36 items-end gap-1 sm:gap-1.5" role="img" aria-label="Win chance lost to your plays, per game">
          {games.map((g) => {
            const h = (Math.abs(g.your_cost) / biggestGame) * 100;
            return (
              <Link
                key={g.match_id}
                to={match(g.match_id)}
                title={`${g.champion} · ${g.win ? "win" : "loss"} · ${queueLabel(g.queue_id)} · your plays ${points(g.your_cost)}${g.thrown ? " · thrown" : ""}`}
                className="group flex h-full flex-1 flex-col items-center justify-end gap-1.5"
              >
                <div
                  className={cx("w-full max-w-6 rounded-t-[1px] group-hover:opacity-80", g.your_cost < 0 ? "bg-loss" : "bg-border-strong")}
                  style={{ height: `${Math.max(2, h)}%` }}
                />
                <span className={cx("h-1.5 w-1.5 rounded-full", g.win ? "bg-win" : g.thrown ? "bg-loss" : "border border-loss/70")} />
              </Link>
            );
          })}
        </div>
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-muted">
          <span>bar: win chance lost to your plays</span>
          <span className="flex items-center gap-1.5"><span className="h-1.5 w-1.5 rounded-full bg-win" /> win</span>
          <span className="flex items-center gap-1.5"><span className="h-1.5 w-1.5 rounded-full border border-loss/70" /> loss</span>
          <span className="flex items-center gap-1.5"><span className="h-1.5 w-1.5 rounded-full bg-loss" /> thrown (lost from {pct(t.thrown_peak)}+)</span>
        </div>
      </Card>

      {t.thrown > 0 && (
        <Card title="Games you threw">
          <ul className="divide-y divide-border">
            {t.per_game
              .filter((g) => g.thrown)
              .map((g) => (
                <li key={g.match_id}>
                  <Link to={match(g.match_id)} className="group flex items-center gap-3 py-2.5">
                    <ChampionIcon champion={g.champion} size={32} />
                    <div className="min-w-0 flex-1">
                      <div className="text-sm group-hover:text-accent">
                        {pct(g.peak?.win_prob)} to win at {clock(g.peak?.minute ?? 0)}, then lost
                      </div>
                      <div className="truncate font-mono text-[11px] text-muted">
                        {g.worst ? `${clock(g.worst.minute)} ${g.worst.title.toLowerCase()}` : "no single play"} ·{" "}
                        {queueLabel(g.queue_id).toLowerCase()} · {timeAgo(g.game_end_ms)}
                      </div>
                    </div>
                    {g.worst && <Badge tone={g.worst.fault === "you" ? "loss" : g.worst.fault === "shared" ? "gold" : "neutral"}>{g.worst.fault === "you" ? "on you" : g.worst.fault === "shared" ? "partly you" : "team"}</Badge>}
                  </Link>
                </li>
              ))}
          </ul>
        </Card>
      )}
      <Label className="text-faint">Win chance comes from the site's model trained on cached games; plays are measured with everything else held still.</Label>
    </div>
  );
}
