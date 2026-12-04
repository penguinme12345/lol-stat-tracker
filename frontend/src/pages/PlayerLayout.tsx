import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { Fragment, useEffect, useRef } from "react";
import { NavLink, Outlet, useLocation, useOutletContext, useParams } from "react-router";
import { ApiError, api, isActive, type Job, type Player, type Title } from "../lib/api";
import { fromSlug, rankLabel, roleLabel, serverLabel, timeAgo } from "../lib/format";
import { ClassTip, TitleChip } from "../components/Playstyle";
import { Tip } from "../components/Tip";
import { Badge, ChampionBackdrop, ErrorState, ProgressBar, Skeleton, cx } from "../components/ui";
import { useMode, useQueues, useReport } from "../lib/queries";

export interface PlayerContext {
  player: Player;
  job: Job | null;
}

export const usePlayer = () => useOutletContext<PlayerContext>();

// Quick reads first; the deep-dive pages for stat nerds come after the divider.
const TABS = [
  { to: "", label: "Overview", end: true },
  { to: "trophies", label: "Trophies" },
  { to: "matches", label: "Matches" },
  { to: "coaching", label: "Coaching" },
  { to: "lp", label: "LP" },
  { to: "matchups", label: "Matchups", deep: true },
  { to: "champions", label: "Champions", deep: true },
  { to: "trends", label: "Trends", deep: true },
  { to: "throws", label: "Throws", deep: true },
  { to: "stats", label: "Stats", deep: true },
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

  // The player was moved to a new ID (the site's Riot key changed and their ID had to be looked up again):
  // find them by Riot ID once more instead of showing an error.
  const moved = stateQuery.error instanceof ApiError && stateQuery.error.status === 404;
  useEffect(() => {
    if (moved) queryClient.invalidateQueries({ queryKey: ["player-by-slug", server, slug] });
  }, [moved, queryClient, server, slug]);
  // Report is also used by the Overview tab, so this shares the same cached request.
  const report = useReport(puuid ?? "");
  const { search } = useLocation();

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
  const style = report.data?.report.playstyle;
  const mainWheel = style?.wheels[0];
  const headerTitles = (style?.earned ?? [])
    .map((key) => style?.titles.find((t) => t.key === key))
    .filter((t): t is Title => !!t && t.kind !== "curse")
    .slice(0, 4);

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
            {!matchId && (mainWheel || headerTitles.length > 0) && (
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                {mainWheel && (
                  <Tip content={<ClassTip wheel={mainWheel} />} className="mr-1">
                    <span className="inline-flex items-baseline gap-1.5 rounded-sm border border-accent/40 bg-bg/70 px-2 py-1 text-[13px] backdrop-blur-sm">
                      <span className="font-mono text-[11px] text-muted">lv {mainWheel.level}</span>
                      <span className="font-medium text-accent">{mainWheel.class.name}</span>
                      <span className="font-mono text-[11px] text-faint">{roleLabel(mainWheel.role).toLowerCase()}</span>
                    </span>
                  </Tip>
                )}
                {headerTitles.map((t) => (
                  <TitleChip key={t.key} title={t} />
                ))}
              </div>
            )}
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

      <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-end sm:gap-6">
      {/* The rule lives on the tab row itself and only the x axis scrolls, so no stray scrollbar appears. */}
      <nav className="-mx-4 min-w-0 flex-1 overflow-x-auto overflow-y-hidden px-4 [scrollbar-width:none] sm:mx-0 sm:px-0" aria-label="Player sections">
        <div className="flex min-w-max gap-4 border-b border-border lg:gap-7">
          {TABS.map((t, i) => (
            <Fragment key={t.label}>
            {t.deep && !TABS[i - 1]?.deep && (
              <span className="self-center font-mono text-[10px] lowercase text-faint" aria-hidden>
                · deep dive
              </span>
            )}
            <NavLink
              // Keep the game mode filter when switching tabs.
              to={{ pathname: t.to, search }}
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
            </Fragment>
          ))}
        </div>
      </nav>
      {!matchId && puuid && <ModePicker puuid={puuid} />}
      </div>

      <div className="indexed">
        <Outlet context={{ player, job } satisfies PlayerContext} />
      </div>
    </div>
  );
}

/** Game mode filter for every tab: all modes, or one queue (Ranked Solo, Flex, Draft, ...). */
function ModePicker({ puuid }: { puuid: string }) {
  const queues = useQueues(puuid);
  const [mode, setMode] = useMode();
  const options = queues.data ?? [];
  // With one mode there's nothing to pick between; still show the picker if a link chose a mode.
  if (options.length <= 2 && mode === "all") return null;
  const known = options.some((o) => o.key === mode);
  return (
    <label className="flex items-center gap-2 pb-2 font-mono text-[11px] lowercase text-muted">
      <span className="text-faint">mode</span>
      <select
        aria-label="Game mode"
        value={mode}
        onChange={(e) => setMode(e.target.value)}
        className="h-8 rounded-sm border border-border-strong bg-surface px-2 font-sans text-sm normal-case text-text hover:border-muted"
      >
        {options.map((o) => (
          <option key={o.key} value={o.key}>
            {o.label} ({o.games})
          </option>
        ))}
        {!known && <option value={mode}>{mode}</option>}
      </select>
    </label>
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
