import { PlaystyleCard } from "../components/Playstyle";
import { RankComparison } from "../components/RankComparison";
import { Card, EmptyState, ErrorState, ProgressBar, Skeleton, Stat, StatStrip } from "../components/ui";
import { num, pct } from "../lib/format";
import { useMode, useReport } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

/** The raw numbers behind the overview: averages, every wheel spoke's percentiles, and the rank comparison. */
export function Stats() {
  const { player } = usePlayer();
  const [mode] = useMode();
  const report = useReport(player.puuid, mode);

  if (report.isPending) return <Skeleton className="h-[600px]" />;
  if (report.isError) return <ErrorState error={report.error} />;
  if (!report.data) return <EmptyState title="No stats yet">They appear after your first update finishes.</EmptyState>;

  const { basics, coaching, playstyle, population } = report.data.report;
  return (
    <div className="space-y-5">
      <p className="text-sm text-muted">
        For the stat nerds: every number the overview is built from. Hover any label for what it means.
      </p>
      <StatStrip>
        <Stat label="Games analyzed" value={basics.games} />
        <Stat label="Win rate" value={pct(basics.win_rate)} tone={(basics.win_rate ?? 0) >= 0.5 ? "win" : "loss"} />
        <Stat label="Average KDA" value={num(basics.avg_kda, 2)} />
        <Stat label="CS per minute" value={num(basics.avg_cs_per_min)} />
      </StatStrip>

      {playstyle && (
        <Card title="Playstyle breakdown" action={<span className="hidden font-mono text-[11px] text-faint sm:inline">every grade is a real percentile</span>}>
          <PlaystyleCard playstyle={playstyle} />
        </Card>
      )}

      {coaching?.performance.value != null && (
        <Card title="Performance score">
          <div className="mb-1 flex justify-between text-sm">
            <span className="text-muted">{coaching.performance.text || "50 is typical for your rank"}</span>
            <span className="tabular font-mono">{coaching.performance.value}/100</span>
          </div>
          <ProgressBar value={coaching.performance.value} max={100} />
        </Card>
      )}

      {population && <RankComparison data={population} />}
    </div>
  );
}
