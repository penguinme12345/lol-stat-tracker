import { Link } from "react-router";
import { MatchList } from "../components/MatchList";
import { Badge, Card, ChampionIcon, EmptyState, ErrorState, ProgressBar, ResultChip, Skeleton, Stat } from "../components/ui";
import { isActive } from "../lib/api";
import { num, pct } from "../lib/format";
import { useMatches, useReport } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

export function Overview() {
  const { player, job } = usePlayer();
  const report = useReport(player.puuid);
  const matches = useMatches(player.puuid, 10);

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

  const { basics, intelligence } = report.data.report;
  const recent = matches.data;
  const mostPlayed = Object.entries(basics.most_played ?? {});

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Games analyzed" value={basics.games} />
        <Stat
          label="Win rate"
          value={pct(basics.win_rate)}
          tone={(basics.win_rate ?? 0) >= 0.5 ? "win" : "loss"}
        />
        <Stat label="Average KDA" value={num(basics.avg_kda, 2)} />
        <Stat label="CS per minute" value={num(basics.avg_cs_per_min)} />
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="Focus for your next game" className="lg:col-span-2">
          {intelligence ? (
            <div className="space-y-4">
              <p className="text-xl font-semibold text-gold-soft">{intelligence.focus_goal}</p>
              <div className="flex flex-wrap gap-2">
                <Badge tone="gold">{intelligence.primary_archetype}</Badge>
                <Badge>{intelligence.momentum.label}</Badge>
                <Badge title="How much to trust these numbers, based on sample size and model agreement">
                  Confidence: {intelligence.confidence}
                </Badge>
              </div>
              <div>
                <div className="mb-1 flex justify-between text-sm">
                  <span className="text-muted">Performance index</span>
                  <span className="tabular font-semibold">{intelligence.performance_index}/100</span>
                </div>
                <ProgressBar value={intelligence.performance_index} max={100} />
              </div>
              <Link to="coaching" className="inline-block text-sm text-gold-soft hover:underline">
                See full coaching →
              </Link>
            </div>
          ) : (
            <p className="text-sm text-muted">
              Coaching starts at {report.data.report.games_needed ?? 20} Summoner's Rift games. You have{" "}
              {report.data.games_analyzed} so far.
            </p>
          )}
        </Card>

        <Card title="Recent form">
          <div className="flex flex-wrap gap-1.5" aria-label="Last 10 results">
            {recent.map((m) => (
              <ResultChip key={m.match_id} win={m.win === 1} />
            ))}
          </div>
          {mostPlayed.length > 0 && (
            <div className="mt-5">
              <div className="mb-2 text-xs text-muted">Most played</div>
              <ul className="space-y-2">
                {mostPlayed.map(([champ, games]) => (
                  <li key={champ} className="flex items-center gap-2 text-sm">
                    <ChampionIcon champion={champ} size={28} />
                    <span className="flex-1">{champ}</span>
                    <span className="tabular text-muted">{games} games</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Card>
      </div>

      {intelligence && intelligence.quests.length > 0 && (
        <Card title="Quests">
          <ul className="grid gap-3 sm:grid-cols-3">
            {intelligence.quests.map((q) => (
              <li key={q.title} className="rounded-lg border border-border bg-surface-2 p-3">
                <div className="text-sm font-medium">{q.title}</div>
                <ProgressBar value={q.current} max={q.target} className="mt-3" />
                <div className="tabular mt-1 text-xs text-muted">
                  {q.current} / {q.target} {q.unit} {q.completed && "· done"}
                </div>
              </li>
            ))}
          </ul>
        </Card>
      )}

      <div>
        <div className="mb-2 flex items-center justify-between">
          <h2 className="text-base font-semibold">Recent games</h2>
          <Link to="matches" className="text-sm text-gold-soft hover:underline">
            All matches →
          </Link>
        </div>
        {recent.length ? <MatchList matches={recent} /> : <EmptyState title="No Summoner's Rift games yet" />}
      </div>
    </div>
  );
}

function OverviewSkeleton() {
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-20" />
        ))}
      </div>
      <Skeleton className="h-48" />
      <Skeleton className="h-64" />
    </div>
  );
}
