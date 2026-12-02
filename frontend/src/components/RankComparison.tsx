import type { PopulationComparison } from "../lib/api";
import { featureLabel, num, ordinal, pct, roleLabel, signed, tierLabel } from "../lib/format";
import { Card, cx } from "./ui";

const ROLE_PLURAL: Record<string, string> = {
  TOP: "top laners",
  JUNGLE: "junglers",
  MIDDLE: "mid laners",
  BOTTOM: "bot laners",
  UTILITY: "supports",
};

function formatStat(stat: string, value: number) {
  if (stat.endsWith("_rate") || stat === "kill_participation") return pct(value);
  if (stat.includes("_diff_")) return signed(value);
  if (stat === "damage_per_min") return num(value, 0);
  if (stat === "cs_10") return num(value, 0);
  return num(value, 1);
}

/** "You vs. players at your rank": where the player's averages sit among the population's games. */
export function RankComparison({ data }: { data: PopulationComparison }) {
  const who = `${data.tier === "ALL" ? "all" : tierLabel(data.tier)} ${ROLE_PLURAL[data.role] ?? roleLabel(data.role)}`;
  const model = data.role_model;
  return (
    <Card title={`You vs. ${who}`}>
      <p className="mb-4 text-sm text-muted">
        Your averages over {data.your_games} {roleLabel(data.role)} games, against {data.population_games.toLocaleString()}{" "}
        games from {who}.
        {!data.exact_tier && " There aren't enough games at your rank yet, so this compares with every rank."}
      </p>
      <ul className="space-y-3">
        {data.stats.map((s) => {
          const good = s.better_than_pct >= 50;
          return (
            <li key={s.stat} className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-3 gap-y-1 text-sm sm:grid-cols-[180px_minmax(0,1fr)_150px]">
              <span>{featureLabel(s.stat)}</span>
              <span className="tabular text-right sm:order-last">
                {formatStat(s.stat, s.you)}
                <span className="text-muted"> vs {formatStat(s.stat, s.median)}</span>
              </span>
              <div className="col-span-2 flex items-center gap-2 sm:col-span-1">
                <div
                  className="relative h-1.5 flex-1 bg-surface-2"
                  role="img"
                  aria-label={`Better than ${Math.round(s.better_than_pct)}% of games`}
                >
                  <div className="absolute -inset-y-1 left-1/2 w-px bg-muted/60" />
                  <div
                    className={cx("absolute top-1/2 h-3.5 w-1 -translate-x-1/2 -translate-y-1/2", good ? "bg-win" : "bg-loss")}
                    style={{ left: `${Math.min(98, Math.max(2, s.better_than_pct))}%` }}
                  />
                </div>
                <span className={cx("tabular w-12 text-right font-mono text-[11px]", good ? "text-win" : "text-loss")}>
                  {ordinal(s.better_than_pct)}
                </span>
              </div>
            </li>
          );
        })}
      </ul>
      <p className="mt-3 text-xs text-muted">
        Bars show your percentile, where right is better: 50th is a typical game, and 80th beats 80% of games. "vs" is
        the typical value.
      </p>
      {model && model.drivers.length > 0 && (
        <div className="mt-5 border-t border-border pt-4">
          <h3 className="font-mono text-xs lowercase text-muted">What decides games for {ROLE_PLURAL[data.role] ?? data.role}</h3>
          <p className="mt-1 text-xs text-muted">
            From a model trained on {model.games.toLocaleString()} games
            {model.auc?.value != null && `, which picks the winner ${Math.round(model.auc.value * 100)}% of the time when shown a win and a loss`}
            .
          </p>
          <ol className="mt-2 flex flex-wrap gap-2">
            {model.drivers.slice(0, 6).map((d, i) => (
              <li key={d.feature} className="rounded-sm border border-border-strong px-2 py-1 text-xs">
                <span className="font-mono text-faint">{String(i + 1).padStart(2, "0")}</span> {featureLabel(d.feature)}
              </li>
            ))}
          </ol>
        </div>
      )}
    </Card>
  );
}
