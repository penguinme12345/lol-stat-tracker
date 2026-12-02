import { Badge, ChampionIcon, EmptyState, ErrorState, Skeleton, cx } from "../components/ui";
import { num, pct, roleLabel, signed } from "../lib/format";
import { useChampions, useMode } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

export function Champions() {
  const { player } = usePlayer();
  const [mode] = useMode();
  const champions = useChampions(player.puuid, mode);

  if (champions.isPending) return <Skeleton className="h-96" />;
  if (champions.isError) return <ErrorState error={champions.error} />;
  if (!champions.data.length) return <EmptyState title="No champions yet" />;

  return (
    <div className="space-y-3">
      <p className="text-sm text-muted">
        Comfort picks win at least 10 points more often than your average; needs-practice picks win 10 points less. Tags
        need 3+ games.
      </p>
      <div className="overflow-x-auto rounded-sm border border-border">
        <table className="w-full min-w-[640px] text-sm">
          <thead>
            <tr className="border-b border-border text-left font-mono text-[11px] lowercase text-muted">
              <th className="px-4 py-3 font-medium">Champion</th>
              <th className="px-3 py-3 font-medium">Games</th>
              <th className="px-3 py-3 font-medium">Win rate</th>
              <th className="px-3 py-3 font-medium">KDA</th>
              <th className="px-3 py-3 font-medium">CS/min</th>
              <th className="px-3 py-3 font-medium">Dmg/min</th>
              <th className="px-3 py-3 font-medium">Gold @10</th>
            </tr>
          </thead>
          <tbody>
            {champions.data.map((c) => (
              <tr key={c.champion} className="border-b border-border last:border-0">
                <td className="px-4 py-2">
                  <div className="flex items-center gap-3">
                    <ChampionIcon champion={c.champion} size={36} />
                    <div>
                      <div className="font-medium">{c.champion}</div>
                      <div className="flex items-center gap-2 text-xs text-muted">
                        {roleLabel(c.main_role)}
                        {c.tag === "comfort" && <Badge tone="win">Comfort pick</Badge>}
                        {c.tag === "needs_practice" && <Badge tone="loss">Needs practice</Badge>}
                      </div>
                    </div>
                  </div>
                </td>
                <td className="tabular px-3 py-2">
                  {c.games} <span className="text-muted">({c.wins}W {c.games - c.wins}L)</span>
                </td>
                <td className={cx("tabular px-3 py-2 font-medium", c.win_rate >= 0.5 ? "text-win" : "text-loss")}>{pct(c.win_rate)}</td>
                <td className="tabular px-3 py-2">{num(c.avg_kda, 2)}</td>
                <td className="tabular px-3 py-2">{num(c.avg_cs_per_min)}</td>
                <td className="tabular px-3 py-2">{Math.round(c.avg_damage_per_min)}</td>
                <td className="tabular px-3 py-2">{signed(c.avg_gold_diff_10)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
