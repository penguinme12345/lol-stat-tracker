import { Link, useLocation } from "react-router";
import { MatchList } from "../components/MatchList";
import { PlaystyleCard, TitleCodex } from "../components/Playstyle";
import { Badge, Card, ChampionIcon, EmptyState, ErrorState, Label, ProgressBar, ResultChip, Skeleton, Stat, StatStrip } from "../components/ui";
import { isActive } from "../lib/api";
import { num, pct } from "../lib/format";
import { useMatches, useMode, useReport } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

export function Overview() {
  const { player, job } = usePlayer();
  const [mode] = useMode();
  const { search } = useLocation();
  const report = useReport(player.puuid, mode);
  const matches = useMatches(player.puuid, 10, mode);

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

  const { basics, coaching } = report.data.report;
  const recent = matches.data;
  const mostPlayed = Object.entries(basics.most_played ?? {});

  return (
    <div className="space-y-5">
      <StatStrip>
        <Stat label="Games analyzed" value={basics.games} />
        <Stat
          label="Win rate"
          value={pct(basics.win_rate)}
          tone={(basics.win_rate ?? 0) >= 0.5 ? "win" : "loss"}
        />
        <Stat label="Average KDA" value={num(basics.avg_kda, 2)} />
        <Stat label="CS per minute" value={num(basics.avg_cs_per_min)} />
      </StatStrip>

      {report.data.report.playstyle && (
        <Card title="Playstyle" action={<span className="hidden font-mono text-[11px] text-faint sm:inline">every grade is a real percentile</span>}>
          <PlaystyleCard playstyle={report.data.report.playstyle} />
        </Card>
      )}

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="Focus for your next game" className="lg:col-span-2">
          {coaching ? (
            <div className="space-y-4">
              <p className="border-l-2 border-accent pl-4 text-2xl leading-snug font-medium tracking-tight">
                {coaching.focus?.headline ?? "Nothing stands out yet. Keep playing and this fills in."}
              </p>
              {coaching.focus && <p className="text-sm text-muted">{coaching.focus.why}</p>}
              <div className="flex flex-wrap gap-2">
                {coaching.focus?.progress.trend && (
                  <Badge tone={coaching.focus.progress.trend === "improving" ? "win" : coaching.focus.progress.trend === "slipping" ? "loss" : "neutral"}>
                    {coaching.focus.progress.trend === "improving" ? "Improving" : coaching.focus.progress.trend === "slipping" ? "Slipping" : "Steady"}
                  </Badge>
                )}
                <Badge title="How much to trust the model-based numbers">
                  Confidence: {{ high: "High", moderate: "Moderate", low: "Low" }[coaching.evidence.reliability]}
                </Badge>
              </div>
              {coaching.performance.value != null && (
                <div>
                  <div className="mb-1 flex justify-between text-sm">
                    <span className="text-muted">Performance score (50 is typical for your rank)</span>
                    <span className="tabular font-mono">{coaching.performance.value}/100</span>
                  </div>
                  <ProgressBar value={coaching.performance.value} max={100} />
                </div>
              )}
              <Link to={{ pathname: "coaching", search }} className="inline-block font-mono text-xs text-accent hover:underline">
                see full coaching →
              </Link>
            </div>
          ) : (
            <p className="text-sm text-muted">
              Coaching starts at 5 Summoner's Rift games. You have{" "}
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
              <Label className="mb-2">Most played</Label>
              <ul className="space-y-2">
                {mostPlayed.map(([champ, games]) => (
                  <li key={champ} className="flex items-center gap-2 text-sm">
                    <ChampionIcon champion={champ} size={28} />
                    <span className="flex-1">{champ}</span>
                    <span className="tabular font-mono text-xs text-muted">{games} games</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Card>
      </div>

      {report.data.report.playstyle && (
        <Card title="Titles">
          <TitleCodex titles={report.data.report.playstyle.titles} />
        </Card>
      )}

      <div>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="card-label font-mono text-xs lowercase tracking-wide text-muted">Recent games</h2>
          <Link to={{ pathname: "matches", search }} className="font-mono text-xs text-accent hover:underline">
            all matches →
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
      <div className="grid grid-cols-2 gap-px md:grid-cols-4">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-20" />
        ))}
      </div>
      <Skeleton className="h-48" />
      <Skeleton className="h-64" />
    </div>
  );
}
