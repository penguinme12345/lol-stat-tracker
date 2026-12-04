import { Castle, Coins, Crown, Eye, HeartHandshake, Shield, Sparkles, Swords, type LucideIcon } from "lucide-react";
import { useMemo, useState } from "react";
import type { Achievement, Achievements, BadgeRef, Difficulty } from "../lib/api";
import { timeAgo } from "../lib/format";
import { Tip, TipBody } from "./Tip";
import { cx } from "./ui";

export const CATEGORY: Record<string, { label: string; icon: LucideIcon }> = {
  combat: { label: "Combat", icon: Swords },
  carry: { label: "Carrying", icon: Crown },
  team: { label: "Team play", icon: HeartHandshake },
  vision: { label: "Vision", icon: Eye },
  objectives: { label: "Objectives", icon: Castle },
  farming: { label: "Farming", icon: Coins },
  survival: { label: "Survival", icon: Shield },
  wild: { label: "Just for fun", icon: Sparkles },
};

const DIFFICULTY_ORDER: Difficulty[] = ["mythic", "legendary", "epic", "rare", "common"];

// Written out in full so Tailwind sees every class.
const DIFFICULTY_STYLE: Record<Difficulty, { tile: string; text: string }> = {
  mythic: { tile: "border-mythic/60 bg-mythic/10 text-mythic shadow-[0_0_18px_-6px_var(--color-mythic)]", text: "text-mythic" },
  legendary: { tile: "border-legendary/55 bg-legendary/10 text-legendary", text: "text-legendary" },
  epic: { tile: "border-epic/50 bg-epic/10 text-epic", text: "text-epic" },
  rare: { tile: "border-rare/50 bg-rare/10 text-rare", text: "text-rare" },
  common: { tile: "border-border-strong bg-surface-2 text-text", text: "text-text" },
};

const rate = (x: number | null) => (x == null ? "–" : x < 0.001 ? "<0.1%" : x < 0.1 ? `${(x * 100).toFixed(1)}%` : `${Math.round(x * 100)}%`);

function BadgeIcon({ category, className }: { category: string; className?: string }) {
  const Icon = CATEGORY[category]?.icon ?? Sparkles;
  return <Icon className={className} aria-hidden strokeWidth={1.75} />;
}

export function AchievementTip({ a, data }: { a: Achievement; data: Pick<Achievements, "site_games" | "tracked_players" | "measured" | "min_games_for_rarity"> }) {
  return (
    <TipBody
      title={a.name}
      kicker={`${a.difficulty}${a.difficulty_measured ? "" : " (estimate)"} · ${CATEGORY[a.category]?.label.toLowerCase() ?? a.category}`}
      what={a.text}
      rows={[
        ["you", a.earned ? `unlocked ${a.count}× · last ${timeAgo(a.last_end_ms)}` : "not yet"],
        ["per game", a.game_rate == null ? "not measured yet" : `happens in ${rate(a.game_rate)} of games`],
        ["players", a.players_rate == null ? "–" : `${rate(a.players_rate)} of tracked players have it`],
      ]}
      note={
        data.measured
          ? `Measured on this site: every player in ${data.site_games.toLocaleString()} player-games stored here, and ${data.tracked_players.toLocaleString()} tracked players. Mythic under 0.5% of games, legendary under 2%, epic under 8%, rare under 25%.`
          : `Difficulty is our estimate until the site has ${data.min_games_for_rarity} player-games counted (${data.site_games} so far).`
      }
    />
  );
}

export function AchievementTile({ a, data }: { a: Achievement; data: Achievements }) {
  const style = DIFFICULTY_STYLE[a.difficulty];
  return (
    <Tip content={<AchievementTip a={a} data={data} />} wide className="h-full">
      <div
        className={cx(
          "flex h-full flex-col rounded-sm border p-3 text-left transition-colors",
          a.earned ? style.tile : "border-dashed border-border text-faint",
        )}
      >
        <div className="flex items-start justify-between gap-2">
          <span className={cx("grid size-9 shrink-0 place-items-center rounded-full border", a.earned ? "border-current" : "border-border")}>
            <BadgeIcon category={a.category} className="size-4" />
          </span>
          <span className="text-right font-mono text-[10px] leading-tight lowercase">
            <span className={a.earned ? style.text : "text-faint"}>{a.difficulty}</span>
            {a.count > 1 && <span className="block text-muted">×{a.count}</span>}
          </span>
        </div>
        <div className={cx("mt-2 text-sm font-medium leading-snug", a.earned ? "text-text" : "text-muted")}>{a.name}</div>
        <p className="mt-0.5 text-xs text-muted">{a.text}</p>
        <div className="mt-auto pt-2 font-mono text-[10px] text-faint">
          {a.game_rate != null ? `${rate(a.game_rate)} of games` : "rarity: measuring"}
          {a.players_rate != null && ` · ${rate(a.players_rate)} of players`}
        </div>
      </div>
    </Tip>
  );
}

type Filter = "all" | "earned" | "locked";

/** The badge wall: every achievement, filterable, rarest first. */
export function AchievementGrid({ data }: { data: Achievements }) {
  const [filter, setFilter] = useState<Filter>("all");
  const [category, setCategory] = useState<string>("all");
  const items = useMemo(() => {
    const shown = data.achievements.filter(
      (a) => (filter === "all" || (filter === "earned") === a.earned) && (category === "all" || a.category === category),
    );
    return shown.sort(
      (a, b) =>
        Number(b.earned) - Number(a.earned) ||
        DIFFICULTY_ORDER.indexOf(a.difficulty) - DIFFICULTY_ORDER.indexOf(b.difficulty) ||
        (a.game_rate ?? 1) - (b.game_rate ?? 1),
    );
  }, [data, filter, category]);

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center gap-x-4 gap-y-2">
        <span className="font-mono text-xs text-muted">
          <span className="text-text">{data.earned}</span> / {data.total} unlocked
        </span>
        <div className="flex gap-1" role="group" aria-label="Show">
          {(["all", "earned", "locked"] as Filter[]).map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              aria-pressed={filter === f}
              className={cx(
                "rounded-sm border px-2 py-0.5 font-mono text-[11px]",
                filter === f ? "border-accent text-accent" : "border-border-strong text-muted hover:text-text",
              )}
            >
              {f}
            </button>
          ))}
        </div>
        <select
          aria-label="Category"
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          className="h-7 rounded-sm border border-border-strong bg-surface px-2 text-xs text-text"
        >
          <option value="all">every category</option>
          {Object.entries(CATEGORY).map(([key, c]) => (
            <option key={key} value={key}>
              {c.label}
            </option>
          ))}
        </select>
      </div>
      <ul className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
        {items.map((a) => (
          <li key={a.key}>
            <AchievementTile a={a} data={data} />
          </li>
        ))}
      </ul>
      <p className="mt-3 font-mono text-[10px] text-faint">
        {data.measured
          ? `rarity measured across ${data.site_games.toLocaleString()} player-games on this site (all 10 players in every stored game) · ${data.tracked_players} tracked players`
          : `difficulty is an estimate until ${data.min_games_for_rarity} player-games are counted (${data.site_games} so far)`}
      </p>
    </div>
  );
}

/** A small badge for one game's unlocks in the match list. */
export function BadgePips({ badges, className, max = 3 }: { badges: BadgeRef[]; className?: string; max?: number }) {
  if (!badges.length) return null;
  const extra = badges.slice(max);
  return (
    <div className={cx("flex flex-wrap gap-1", className)}>
      {badges.slice(0, max).map((b) => (
        <Tip key={b.key} content={<TipBody title={b.name} kicker="achievement unlocked" what={b.text} />}>
          <span className="inline-flex items-center gap-1 rounded-full border border-legendary/40 bg-legendary/8 px-1.5 py-0.5 text-[11px] leading-tight text-legendary">
            <BadgeIcon category={b.category} className="size-3" />
            {b.name}
          </span>
        </Tip>
      ))}
      {extra.length > 0 && (
        <Tip content={<TipBody title={`${extra.length} more`} kicker="also unlocked" what={extra.map((b) => b.name).join(", ")} />}>
          <span className="rounded-full border border-border-strong px-1.5 py-0.5 font-mono text-[11px] leading-tight text-muted">+{extra.length}</span>
        </Tip>
      )}
    </div>
  );
}

/** Newest unlocks first, for the overview. */
export function latestUnlocks(data: Achievements | undefined, n = 4): Achievement[] {
  return (data?.achievements ?? [])
    .filter((a) => a.earned)
    .sort((a, b) => (b.last_end_ms ?? 0) - (a.last_end_ms ?? 0))
    .slice(0, n);
}

export function UnlockRow({ a, data }: { a: Achievement; data: Achievements }) {
  const style = DIFFICULTY_STYLE[a.difficulty];
  return (
    <Tip content={<AchievementTip a={a} data={data} />} wide>
      <div className="flex w-full min-w-0 items-center gap-3 py-2">
        <span className={cx("grid size-9 shrink-0 place-items-center rounded-full border", style.tile)}>
          <BadgeIcon category={a.category} className="size-4" />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm font-medium">{a.name}</span>
          <span className="block truncate text-xs text-muted">{a.text}</span>
        </span>
        <span className="shrink-0 text-right font-mono text-[10px] leading-tight">
          <span className={cx("block lowercase", style.text)}>{a.difficulty}</span>
          <span className="block text-faint">{timeAgo(a.last_end_ms)}</span>
        </span>
      </div>
    </Tip>
  );
}
