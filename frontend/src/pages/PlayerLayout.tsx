import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { useEffect, useRef } from "react";
import { NavLink, Outlet, useOutletContext, useParams } from "react-router";
import { ApiError, api, isActive, type Job, type Player } from "../lib/api";
import { fromSlug, rankLabel, serverLabel, timeAgo } from "../lib/format";
import { Badge, ErrorState, ProgressBar, Skeleton, cx } from "../components/ui";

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
  const { server = "", slug = "" } = useParams();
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
        <Skeleton className="h-16 w-72" />
        <Skeleton className="h-10 w-full" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }
  if (playerQuery.isError) return <ErrorState error={playerQuery.error} />;

  const player = stateQuery.data?.player ?? playerQuery.data;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold sm:text-3xl">
            {player.game_name}
            <span className="text-muted">#{player.tag_line}</span>
          </h1>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-sm text-muted">
            <Badge>{serverLabel(player.platform)}</Badge>
            {player.rank && <Badge tone="gold">{rankLabel(player.rank)}</Badge>}
            <span>Updated {timeAgo(player.last_synced_at)}</span>
          </div>
        </div>
        <div className="flex flex-col items-end gap-1">
          <button
            onClick={() => refresh.mutate()}
            disabled={refresh.isPending || isActive(job)}
            className="inline-flex h-9 items-center gap-2 rounded-lg border border-border bg-surface px-3 text-sm font-medium hover:bg-surface-2 disabled:opacity-50"
          >
            <RefreshCw className={cx("size-4", isActive(job) && "animate-spin")} aria-hidden />
            {isActive(job) ? "Updating…" : "Update games"}
          </button>
          {refresh.isError && <span className="text-xs text-loss">{(refresh.error as Error).message}</span>}
        </div>
      </div>

      <SyncBanner job={job} />

      <nav className="-mx-4 overflow-x-auto px-4" aria-label="Player sections">
        <div className="flex min-w-max gap-1 border-b border-border">
          {TABS.map((t) => (
            <NavLink
              key={t.label}
              to={t.to}
              end={t.end}
              className={({ isActive: active }) =>
                cx(
                  "-mb-px border-b-2 px-3 py-2 text-sm font-medium",
                  active ? "border-gold text-text" : "border-transparent text-muted hover:text-text",
                )
              }
            >
              {t.label}
            </NavLink>
          ))}
        </div>
      </nav>

      <Outlet context={{ player, job } satisfies PlayerContext} />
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
    <div className="rounded-xl border border-gold/30 bg-gold/5 p-4" role="status">
      <div className="flex items-center justify-between gap-3 text-sm">
        <span className="font-medium">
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
