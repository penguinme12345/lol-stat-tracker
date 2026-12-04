import { Link, useLocation } from "react-router";
import { UnlockRow, latestUnlocks } from "../components/Achievements";
import { MatchList } from "../components/MatchList";
import { HeroCard } from "../components/Playstyle";
import { Card, ChampionIcon, EmptyState, ErrorState, ResultChip, Skeleton } from "../components/ui";
import { isActive, type Coaching, type Matchup, type Title, type Wheel } from "../lib/api";
import { useAchievements, useMatches, useMatchups, useMode, useReport } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

export interface Move {
  kicker: string;
  title: string;
  detail?: string;
  to?: string;
}

const firstSentence = (text: string) => text.match(/^.*?[.!?](\s|$)/)?.[0].trim() ?? text;

/** Up to three short, concrete things to do next: the coaching focus, the weakest wheel spoke, and a nemesis pick. */
export function nextMoves(coaching: Coaching | null | undefined, wheel: Wheel | undefined, matchups: Matchup[] | undefined): Move[] {
  const moves: Move[] = [];
  if (coaching?.focus) {
    moves.push({ kicker: "biggest win", title: coaching.focus.headline, detail: firstSentence(coaching.focus.tip), to: "coaching" });
  }
  const weakest = wheel?.axes.find((a) => a.key === wheel.class.weakest);
  if (weakest && wheel?.class.fix && (weakest.score ?? 100) < 50) {
    moves.push({ kicker: `weak spot: ${weakest.label.toLowerCase()}`, title: wheel.class.fix, to: "stats" });
  }
  const nemesis = (matchups ?? [])
    .filter((m) => m.games >= 3 && m.win_rate <= 0.35)
    .sort((a, b) => b.games - a.games || a.win_rate - b.win_rate)[0];
  if (nemesis) {
    moves.push({
      kicker: "nemesis",
      title: `Ban ${nemesis.opponent}, or learn the matchup.`,
      detail: `You're ${nemesis.wins}–${nemesis.games - nemesis.wins} against them.`,
      to: "matchups",
    });
  }
  for (const habit of coaching?.next_up ?? []) {
    if (moves.length >= 3) break;
    moves.push({ kicker: "next habit", title: habit.headline, detail: firstSentence(habit.tip), to: "coaching" });
  }
  return moves.slice(0, 3);
}

function formLine(results: boolean[]) {
  if (!results.length) return "";
  const wins = results.filter(Boolean).length;
  const streak = results.findIndex((r) => r !== results[0]);
  const run = streak === -1 ? results.length : streak;
  if (run >= 3) return results[0] ? `${run} wins in a row. Don't change a thing.` : `${run} losses in a row. Maybe take a break.`;
  if (wins / results.length >= 0.6) return `Won ${wins} of your last ${results.length}. You're heating up.`;
  if (wins / results.length <= 0.4) return `Won ${wins} of your last ${results.length}. Rough patch, it happens.`;
  return `Won ${wins} of your last ${results.length}. Holding steady.`;
}

export function Overview() {
  const { player, job } = usePlayer();
  const [mode] = useMode();
  const { search } = useLocation();
  const report = useReport(player.puuid, mode);
  const matches = useMatches(player.puuid, 10, mode);
  const matchups = useMatchups(player.puuid, mode);
  const achievements = useAchievements(player.puuid);

  if (report.isPending || matches.isPending) return <OverviewSkeleton />;
  if (report.isError) return <ErrorState error={report.error} />;
  if (matches.isError) return <ErrorState error={matches.error} />;

  if (!report.data) {
    return isActive(job) ? (
      <OverviewSkeleton />
    ) : (
      <EmptyState title="No games yet">Press “Update games” to download your recent matches.</EmptyState>
    );
  }

  const { basics, coaching, playstyle } = report.data.report;
  const recent = matches.data;
  const mostPlayed = Object.entries(basics.most_played ?? {}).slice(0, 3);
  const wearing = (playstyle?.earned ?? [])
    .map((key) => playstyle?.titles.find((t) => t.key === key))
    .filter((t): t is Title => !!t)
    .slice(0, 6);
  const moves = nextMoves(coaching, playstyle?.wheels[0], matchups.data?.matchups);
  const unlocks = latestUnlocks(achievements.data);

  return (
    <div className="space-y-5">
      {playstyle && (
        <Card
          title="Your class"
          action={
            <Link to={{ pathname: "stats", search }} className="font-mono text-[11px] text-accent hover:underline">
              the numbers behind it →
            </Link>
          }
        >
          <HeroCard playstyle={playstyle} titles={wearing} />
        </Card>
      )}

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="Your next 3 moves" className="lg:col-span-2">
          {moves.length ? (
            <ol className="space-y-4">
              {moves.map((m, i) => (
                <li key={m.title} className="flex gap-4">
                  <span className="tabular font-mono text-2xl leading-none text-accent">{i + 1}</span>
                  <div className="min-w-0">
                    <div className="font-mono text-[10px] lowercase text-faint">{m.kicker}</div>
                    <p className="text-lg leading-snug font-medium">{m.title}</p>
                    {m.detail && <p className="mt-0.5 text-sm text-muted">{m.detail}</p>}
                    {m.to && (
                      <Link to={{ pathname: m.to, search }} className="mt-1 inline-block font-mono text-[11px] text-accent hover:underline">
                        why →
                      </Link>
                    )}
                  </div>
                </li>
              ))}
            </ol>
          ) : (
            <p className="text-sm text-muted">
              Moves show up after 5 Summoner's Rift games. You have {report.data.games_analyzed} so far.
            </p>
          )}
        </Card>

        <Card title="Recent form">
          <div className="flex flex-wrap gap-1.5" aria-label="Last 10 results">
            {recent.map((m) => (
              <ResultChip key={m.match_id} win={m.win === 1} />
            ))}
          </div>
          <p className="mt-3 text-sm">{formLine(recent.map((m) => m.win === 1))}</p>
          {mostPlayed.length > 0 && (
            <ul className="mt-4 space-y-2">
              {mostPlayed.map(([champ, games]) => (
                <li key={champ} className="flex items-center gap-2 text-sm">
                  <ChampionIcon champion={champ} size={28} />
                  <span className="flex-1">{champ}</span>
                  <span className="tabular font-mono text-xs text-muted">{games} games</span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card
          title="Fresh unlocks"
          action={
            <Link to={{ pathname: "trophies", search }} className="font-mono text-[11px] text-accent hover:underline">
              all trophies →
            </Link>
          }
        >
          {achievements.data && unlocks.length ? (
            <div className="divide-y divide-border">
              {unlocks.map((a) => (
                <UnlockRow key={a.key} a={a} data={achievements.data} />
              ))}
            </div>
          ) : (
            <p className="text-sm text-muted">
              {achievements.isPending ? "Checking your games…" : "No achievements yet. Go get a first blood."}
            </p>
          )}
        </Card>

        <div className="lg:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="card-label font-mono text-xs lowercase tracking-wide text-muted">Recent games</h2>
            <Link to={{ pathname: "matches", search }} className="font-mono text-xs text-accent hover:underline">
              all matches →
            </Link>
          </div>
          {recent.length ? <MatchList matches={recent.slice(0, 5)} /> : <EmptyState title="No Summoner's Rift games yet" />}
        </div>
      </div>
    </div>
  );
}

function OverviewSkeleton() {
  return (
    <div className="space-y-5">
      <Skeleton className="h-72" />
      <Skeleton className="h-48" />
      <Skeleton className="h-64" />
    </div>
  );
}
