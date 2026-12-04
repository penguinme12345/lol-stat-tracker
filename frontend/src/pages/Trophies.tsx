import { AchievementGrid } from "../components/Achievements";
import { TitleCodex } from "../components/Playstyle";
import { Card, EmptyState, ErrorState, Skeleton } from "../components/ui";
import { useAchievements, useMode, useReport } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

/** The trophy room: achievement badges from single games, and titles earned from your averages. */
export function Trophies() {
  const { player } = usePlayer();
  const [mode] = useMode();
  const achievements = useAchievements(player.puuid);
  const report = useReport(player.puuid, mode);
  const titles = report.data?.report.playstyle?.titles ?? [];

  return (
    <div className="space-y-5">
      <Card title="Achievements" action={<span className="hidden font-mono text-[11px] text-faint sm:inline">feats from a single game · kept for good</span>}>
        {achievements.isPending ? (
          <Skeleton className="h-64" />
        ) : achievements.isError ? (
          <ErrorState error={achievements.error} />
        ) : (
          <AchievementGrid data={achievements.data} />
        )}
      </Card>
      <Card title="Titles" action={<span className="hidden font-mono text-[11px] text-faint sm:inline">earned from your averages · hover for the rule</span>}>
        {report.isPending ? (
          <Skeleton className="h-64" />
        ) : titles.length ? (
          <TitleCodex titles={titles} />
        ) : (
          <EmptyState title="No titles yet">Update your games and they show up here.</EmptyState>
        )}
      </Card>
    </div>
  );
}
