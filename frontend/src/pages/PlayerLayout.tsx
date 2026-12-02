import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { useEffect, useRef } from "react";
import { NavLink, Outlet, useOutletContext, useParams } from "react-router";
import { ApiError, api, isActive, type Job, type Player } from "../lib/api";
import { fromSlug, rankLabel, serverLabel, timeAgo } from "../lib/format";
import { Badge, ChampionBackdrop, ErrorState, ProgressBar, Skeleton, cx } from "../components/ui";
import { useReport } from "../lib/queries";

export interface PlayerContext {
  player: Player;
  job: Job | null;
}

export const usePlayer = () => useOutletContext<PlayerContext>();

const TABS = [
  { to: "", label: "Overview", end: true },
  { to: "matches", label: "Matches" },
  { to: "trends", label: "Trends" },
  { to: "champions", label: "Champions" },
  { to: "coaching", label: "Coaching" },
];

export function PlayerLayout() {
  const { server = "", slug = "", matchId } = useParams();
  const queryClient = useQueryClient();

  // Open from a shared link: use the cached player if we have one, otherwise look them up (which queues a sync).
  const playerQuery = useQuery({
    queryKey: ["player-by-slug", server, slug],
    queryFn: async () => {
      try {
        return (await api.findCached(server, slug)).player;
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) return (await api.lookup(fromSlug(slug), server)).player;
        throw err;
      }
    },
    retry: false,
  });
  const puuid = playerQuery.data?.puuid;

  const stateQuery = useQuery({
    queryKey: ["player-state", puuid],
    queryFn: () => api.player(puuid!),
    enabled: !!puuid,
    refetchInterval: (q) => (isActive(q.state.data?.job) ? 1500 : false),
  });
  const job = stateQuery.data?.job ?? null;
  // Report is also used by the Overview tab, so this shares the same cached request.
  const report = useReport(puuid ?? "");

  // When a sync finishes, reload everything that depends on the player's games.
  const wasActive = useRef(false);
  useEffect(() => {
    if (isActive(job)) wasActive.current = true;
    else if (wasActive.current && job?.status === "done") {
      wasActive.current = false;
      queryClient.invalidateQueries({ queryKey: ["p", puuid] });
    }
  }, [job, puuid, queryClient]);

  const refresh = useMutation({
    mutationFn: () => api.refresh(puuid!),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["player-state", puuid] }),
  });

  if (playerQuery.isPending) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-52 w-full" />
        <Skeleton className="h-10 w-full" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }
  if (playerQuery.isError) return <ErrorState error={playerQuery.error} />;

  const player = stateQuery.data?.player ?? playerQuery.data;
  const mostPlayed = Object.keys(report.data?.report.basics.most_played ?? {})[0] ?? null;

  return (
    <div className="space-y-6">
      <div className="relative -mx-4 overflow-hidden border-y border-border sm:mx-0 sm:rounded-sm sm:border">
        {/* A single game has its own art below, so the player header stays plain there. */}
        {!matchId && <ChampionBackdrop champion={mostPlayed} />}
        <div className={cx("relative flex flex-col justify-end gap-5 p-4 sm:flex-row sm:items-end sm:justify-between sm:p-6", !matchId && "min-h-[180px] sm:min-h-[220px]")}>
          <div>
            <div className="font-mono text-[11px] text-muted">
              {serverLabel(player.platform).toLowerCase()}
              {mostPlayed && <span className="text-faint"> · mostly {mostPlayed.toLowerCase()}</span>}
            </div>
            <h1 className="mt-2 text-3xl font-medium tracking-tight sm:text-5xl">
              {player.game_name}
              <span className="text-muted/70">#{player.tag_line}</span>
            </h1>
            <div className="mt-3 flex flex-wrap items-center gap-2 font-mono text-[11px] text-muted">
              {player.rank && <Badge tone="gold">{rankLabel(player.rank)}</Badge>}
              <span>updated {timeAgo(player.last_synced_at)}</span>
            </div>
          </div>
          <div className="flex flex-col items-start gap-1 sm:items-end">
            <button
              onClick={() => refresh.mutate()}
              disabled={refresh.isPending || isActive(job)}
              className="inline-flex h-9 items-center gap-2 rounded-sm border border-border-strong bg-bg/70 px-3 text-sm backdrop-blur-sm hover:border-muted disabled:opacity-50"
            >
              <RefreshCw className={cx("size-3.5", isActive(job) && "animate-spin")} aria-hidden />
              {isActive(job) ? "Updating…" : "Update games"}
            </button>
            {refresh.isError && <span className="text-xs text-loss">{(refresh.error as Error).message}</span>}
          </div>
        </div>
      </div>

      <SyncBanner job={job} />

      <nav className="-mx-4 overflow-x-auto px-4 sm:mx-0 sm:px-0" aria-label="Player sections">
        <div className="flex min-w-max gap-5 border-b border-border sm:gap-7">
          {TABS.map((t, i) => (
            <NavLink
              key={t.label}
              to={t.to}
              end={t.end}
              className={({ isActive: active }) =>
                cx(
                  "-mb-px flex items-baseline gap-1.5 border-b py-2.5 text-sm lowercase",
                  active ? "border-accent text-text" : "border-transparent text-muted hover:text-text",
                )
              }
            >
              <span className="font-mono text-[10px] text-faint">{String(i + 1).padStart(2, "0")}</span>
              {t.label}
            </NavLink>
          ))}
        </div>
      </nav>

      <div className="indexed">
        <Outlet context={{ player, job } satisfies PlayerContext} />
      </div>
    </div>
  );
}

function SyncBanner({ job }: { job: Job | null }) {
  if (!job) return null;
  if (job.status === "failed") {
    return <ErrorState error={new Error(job.error ?? "The last update failed. Try again in a minute.")} />;
  }
  if (!isActive(job)) return null;
  const waiting = job.status === "queued" && job.queue_position > 1;
  return (
    <div className="rounded-sm border border-border p-4" role="status">
      <div className="flex items-center justify-between gap-3 font-mono text-xs">
        <span className="text-text">
          {waiting ? `You're #${job.queue_position} in line` : job.message || "Updating your games"}
        </span>
        {job.total > 0 && (
          <span className="tabular text-muted">
            {job.done} / {job.total}
          </span>
        )}
      </div>
      <ProgressBar value={job.done} max={Math.max(job.total, 1)} className="mt-3" />
      {waiting && <p className="mt-2 text-xs text-muted">Riot limits how fast games can be downloaded, so lookups take turns.</p>}
    </div>
  );
}
