import { Link, useLocation, useParams } from "react-router";
import type { MatchRow } from "../lib/api";
import { duration, kda, num, queueLabel, roleLabel, signed, timeAgo } from "../lib/format";
import { BadgePips } from "./Achievements";
import { GameTags } from "./Playstyle";
import { ChampionIcon, cx } from "./ui";

export function MatchList({ matches }: { matches: MatchRow[] }) {
  const { server, slug } = useParams();
  const { search } = useLocation();
  const base = `/p/${server}/${encodeURIComponent(slug ?? "")}`;
  return (
    <ul className="divide-y divide-border overflow-hidden rounded-sm border border-border">
      {matches.map((m) => {
        const win = m.win === 1;
        return (
          <li key={m.match_id}>
            <Link
              to={`${base}/matches/${m.match_id}${search}`}
              className={cx(
                "group block border-l-2 px-3 py-2.5 transition-colors hover:bg-surface sm:px-4",
                win ? "border-l-win" : "border-l-loss/70",
              )}
            >
              <div className="flex items-center gap-3 sm:gap-5">
                <ChampionIcon champion={m.champion} size={40} />
                <div className="w-24 shrink-0 sm:w-32">
                  <div className={cx("font-mono text-xs lowercase", win ? "text-win" : "text-loss")}>{win ? "Victory" : "Defeat"}</div>
                  <div className="truncate text-xs text-muted">
                    {queueLabel(m.queue_id)} · {roleLabel(m.role)}
                  </div>
                </div>
                <div className="w-24 shrink-0">
                  <div className="tabular text-sm font-medium">
                    {m.kills} <span className="text-faint">/</span> <span className="text-loss">{m.deaths}</span>{" "}
                    <span className="text-faint">/</span> {m.assists}
                  </div>
                  <div className="text-xs text-muted">{kda(m.kills, m.deaths, m.assists)} KDA</div>
                </div>
                <div className="hidden w-24 shrink-0 sm:block">
                  <div className="tabular text-sm">{num(m.cs_per_min)} CS/m</div>
                  <div className="text-xs text-muted">{num(m.vision_per_min, 2)} vis/m</div>
                </div>
                <div className="hidden w-28 shrink-0 md:block">
                  <div className={cx("tabular text-sm", (m.gold_diff_10 ?? 0) >= 0 ? "text-win" : "text-loss")}>
                    {signed(m.gold_diff_10)} gold
                  </div>
                  <div className="text-xs text-muted">vs lane @10</div>
                </div>
                {m.lp && (
                  <div
                    className="hidden w-20 shrink-0 sm:block"
                    title={m.lp.estimated ? "Several games fell between two updates; the total is exact, this game's share is estimated." : "Exact: the only game between two updates."}
                  >
                    <div className={cx("tabular text-sm", m.lp.lp >= 0 ? "text-win" : "text-loss")}>
                      {m.lp.estimated ? "~" : ""}
                      {signed(m.lp.lp)} LP
                    </div>
                    <div className="text-xs text-muted">{m.lp.estimated ? "estimated" : "tracked"}</div>
                  </div>
                )}
                <div className="tabular ml-auto text-right font-mono text-[11px] text-muted">
                  <div>{timeAgo(m.timestamp)}</div>
                  <div>{duration(m.duration_min)}</div>
                </div>
              </div>
              {(!!m.tags?.length || !!m.achievements?.length) && (
                <div className="mt-2 flex flex-wrap gap-1.5 sm:pl-[60px]">
                  <BadgePips badges={m.achievements ?? []} />
                  <GameTags tags={m.tags ?? []} />
                </div>
              )}
            </Link>
          </li>
        );
      })}
    </ul>
  );
}
