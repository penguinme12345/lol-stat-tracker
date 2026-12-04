// Typed client for the FastAPI backend (lol_stat_tracker/web/app.py).

export type JobStatus = "queued" | "running" | "done" | "failed";

export interface Player {
  puuid: string;
  game_name: string;
  tag_line: string;
  riot_id: string;
  platform: string;
  region: string;
  last_synced_at: string | null;
  rank?: { tier: string; division: string | null; lp: number | null } | null;
}

export interface PopulationComparison {
  role: string;
  /** Tier the comparison uses, or "ALL" when there isn't enough data for the player's own tier yet. */
  tier: string;
  exact_tier: boolean;
  population_games: number;
  your_games: number;
  stats: {
    stat: string;
    you: number;
    median: number;
    p25: number;
    p75: number;
    percentile: number;
    better_than_pct: number;
    higher_is_better: boolean;
  }[];
  role_model?: {
    games: number;
    auc: Interval | null;
    beats_baseline: boolean;
    calibration_error: number;
    drivers: { feature: string; importance: number }[];
  };
}

export interface Job {
  id: number;
  puuid: string;
  status: JobStatus;
  total: number;
  done: number;
  new_matches: number;
  message: string;
  error: string | null;
  queue_position: number;
  created_at: string;
  finished_at: string | null;
}

export interface MatchRow {
  match_id: string;
  timestamp: number;
  queue_id: number;
  duration_min: number;
  champion: string;
  role: string;
  win: number;
  kills: number;
  deaths: number;
  assists: number;
  kda: number;
  cs_per_min: number;
  gold_per_min: number;
  damage_per_min: number;
  vision_score: number;
  vision_per_min: number;
  kill_participation: number;
  gold_diff_10: number | null;
  cs_diff_10: number | null;
  xp_diff_10: number | null;
  gold_diff_15: number | null;
  deaths_before_15: number | null;
  /** Absent from servers older than these features. */
  tags?: GameTag[];
  /** LP change in Ranked Solo games we tracked; estimated when several games fell between two updates. */
  lp?: { lp: number; estimated: boolean } | null;
  /** Achievements earned in this game. */
  achievements?: BadgeRef[];
}

export interface BadgeRef {
  key: string;
  name: string;
  text: string;
  category: string;
}

export type Difficulty = "mythic" | "legendary" | "epic" | "rare" | "common";

export interface Achievement extends BadgeRef {
  difficulty: Difficulty;
  /** False while the site has too few games to measure it; the difficulty is then the design estimate. */
  difficulty_measured: boolean;
  /** Share of all player-games stored on the site where it happened (null until measured). */
  game_rate: number | null;
  /** Share of players tracked on the site who have unlocked it. */
  players_rate: number | null;
  earned: boolean;
  count: number;
  first_match_id: string | null;
  first_end_ms: number | null;
  last_end_ms: number | null;
}

export interface Achievements {
  achievements: Achievement[];
  earned: number;
  total: number;
  site_games: number;
  tracked_players: number;
  measured: boolean;
  min_games_for_rarity: number;
}

/** A badge for one game, tied to one stat and a fixed bar (rule), with the game's own number (value). */
export interface GameTag {
  label: string;
  tone: "good" | "bad" | "neutral";
  rule: string;
  value: string;
}

export interface WheelAxis {
  key: string;
  label: string;
  blurb: string;
  /** 0-100: better than this share of players in the role at your rank. null when the benchmarks lack it. */
  score: number | null;
  grade: "S" | "A" | "B" | "C" | "D" | null;
  stats: { stat: string; you: number; median: number; better_than_pct: number; higher_is_better: boolean }[];
}

export interface Wheel {
  role: string;
  games: number;
  tier: string;
  exact_tier: boolean;
  population_games: number;
  axes: WheelAxis[];
  level: number;
  /** tagline, weakest and fix are absent on reports saved before they existed (rebuilt on the next view). */
  class: { name: string; why: string; top: string; second: string; tagline?: string; weakest?: string; fix?: string };
}

export interface Title {
  key: string;
  name: string;
  rule: string;
  earned: boolean;
  value: string;
  kind: "skill" | "quirk" | "curse";
  rarity: "legendary" | "epic" | "rare" | "common" | null;
  progress: number | null;
  /** The fun line. */
  flavor?: string;
  /** "general", or the role it's earned in (TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY). */
  group?: string;
}

export interface Playstyle {
  wheels: Wheel[];
  titles: Title[];
  earned: string[];
  benchmarks: boolean;
}

export interface Matchup {
  opponent: string;
  games: number;
  wins: number;
  win_rate: number;
  kills: number;
  deaths: number;
  assists: number;
  kda: number;
  cs_per_min: number | null;
  damage_per_min: number | null;
  kill_participation: number | null;
  cs_diff_15: number | null;
  gold_diff_15: number | null;
  estimated_games: number;
  lp: number | null;
  lp_games: number;
  lp_estimated: boolean;
  your_champions: Record<string, number>;
  match_ids: string[];
}

export interface Matchups {
  matchups: Matchup[];
  roles: { role: string; games: number }[];
  games: number;
}

export interface RankValue {
  tier: string;
  division: string | null;
  lp: number;
}

export interface LpPoint {
  match_id: string;
  game_end_ms: number;
  win: boolean;
  champion: string;
  opponent: string | null;
  role: string | null;
  kills: number;
  deaths: number;
  assists: number;
  cs: number;
  cs_per_min: number;
  kill_participation: number;
  vision_score: number;
  lp_change: number;
  /** exact: the only game between two updates. split: several games shared a known total. estimated: walked back. */
  kind: "exact" | "split" | "estimated";
  /** Rank as one number: 100 per division, 400 per tier. */
  value: number;
  rank: RankValue;
}

export type LpHistory =
  | {
      available: true;
      /** null when Riot reported no Solo/Duo rank at the latest update (unranked, or placements). */
      current: (RankValue & { wins: number; losses: number }) | null;
      tracking_since: string;
      snapshots: number;
      start_value: number;
      points: LpPoint[];
      summary: {
        games: number;
        net: number;
        net_tracked: number | null;
        exact_games: number;
        split_games: number;
        estimated_games: number;
        avg_gain: number;
        avg_loss: number;
        measured: boolean;
      };
    }
  | { available: false; reason: string; games: number };

export interface ChampionStat {
  champion: string;
  games: number;
  wins: number;
  win_rate: number;
  main_role: string | null;
  avg_kda: number;
  avg_cs_per_min: number;
  avg_damage_per_min: number;
  avg_gold_diff_10: number | null;
  tag: "comfort" | "needs_practice" | null;
}

export interface Basics {
  games: number;
  win_rate?: number;
  avg_kda?: number;
  avg_cs_per_min?: number;
  avg_vision_per_min?: number;
  most_played?: Record<string, number>;
}

export type StatFormat = "int" | "dec" | "pct" | "signed";

export interface Coaching {
  summary: string;
  performance: { value: number | null; basis: "rank" | null; text: string };
  focus: {
    stat: string;
    label: string;
    you: number;
    target: number;
    goal: number;
    compare: "rank" | "wins";
    effect: number | null;
    headline: string;
    why: string;
    tip: string;
    fmt: StatFormat;
    direction: 1 | -1;
    progress: {
      series: { game: number; value: number | null }[];
      recent: number | null;
      previous: number | null;
      trend: "improving" | "slipping" | "steady" | null;
    };
  } | null;
  // Absent on reports saved before these were added, until the player's next update.
  next_up?: NextHabit[];
  deaths?: DeathBreakdown | null;
  strengths: { stat: string; better_than_pct: number; text: string }[];
  weaknesses: { stat: string; better_than_pct: number; text: string }[];
  form: { last: number[]; wins: number; games: number; streak: number; streak_kind: "win" | "loss"; text: string };
  what_ifs: { stat: string; from: number; to: number; win_rate_delta: number; text: string }[];
  personal_adjustment: {
    expected_win_rate: number;
    actual_win_rate: number;
    gap: number;
    low: number;
    high: number;
    games: number;
    text: string;
  } | null;
  evidence: Partial<ModelEvidence> & { reliability: ModelEvidence["reliability"]; reasons: string[] };
  model_source: "population" | "personal" | null;
}

export interface NextHabit {
  stat: string;
  label: string;
  you: number;
  target: number;
  compare: "rank" | "wins";
  headline: string;
  why: string;
  tip: string;
  fmt: StatFormat;
}

export interface DeathPattern {
  stat: string;
  title: string;
  you: number;
  typical: number | null;
  compare: "rank" | "wins" | null;
  share: number;
  stands_out: boolean;
  text: string;
}

export interface DeathBreakdown {
  games: number;
  deaths_per_game: number;
  compare: "rank" | "wins" | null;
  patterns: DeathPattern[];
  top: string | null;
}

export interface ExplanationFactor {
  feature: string;
  label: string;
  value: number | null;
  typical: number | null;
  value_text: string;
  typical_text: string;
  /** Contribution to the win chance on the model's log-odds scale. */
  impact: number;
}

export interface GameExplanation {
  source: "population" | "personal";
  helped: ExplanationFactor[];
  hurt: ExplanationFactor[];
}

export interface WinState {
  lead_conversion_rate: number;
  comeback_rate: number;
  throw_rate: number;
  snowball_strength: number;
}

export interface Writeup {
  text: string;
  model: string;
  written_at: string;
}

export interface ReportResponse {
  status: "ready" | "insufficient_games";
  /** Game mode the report covers ("all" for every mode). */
  queue?: string;
  /** The site has the optional AI write-up turned on and this report has coaching to write about. */
  writeup_enabled?: boolean;
  games_analyzed: number;
  generated_at: string;
  report: {
    basics: Basics;
    playstyle?: Playstyle | null;
    population?: PopulationComparison | null;
    games_needed?: number;
    coaching?: Coaching | null;
    writeup?: Writeup | null;
    weekly?: { win_state: WinState; leaks: string[] } | null;
    model_metrics?: { num_matches: number; accuracy: number; roc_auc: number | null };
  };
}

export interface ScoreboardRow {
  participant_id: number;
  is_player: boolean;
  is_opponent: boolean;
  riot_id: string;
  team_id: number;
  win: boolean;
  champion: string;
  role: string;
  kills: number;
  deaths: number;
  assists: number;
  cs: number;
  gold: number;
  damage: number;
  vision_score: number;
  items: number[];
}

export interface TimelinePoint {
  minute: number;
  gold: number;
  xp: number;
  cs: number;
  gold_diff: number | null;
  xp_diff: number | null;
  cs_diff: number | null;
  team_gold_diff: number;
}

export interface TimelineEvent {
  minute: number;
  type: string;
  ally?: boolean;
}

export interface MatchDetail {
  match_id: string;
  queue_id: number;
  game_end_ms: number;
  duration_min: number;
  player: Partial<MatchRow> & Record<string, unknown>;
  team_id: number;
  /** True when the lane opponent is a best guess (no enemy shared the player's role). */
  opponent_estimated: boolean;
  scoreboard: ScoreboardRow[];
  timeline: { series: TimelinePoint[]; events: TimelineEvent[]; has_opponent: boolean } | null;
  win_probability: WinProbability;
  explanation: GameExplanation | null;
}

export interface Interval {
  value: number | null;
  low: number | null;
  high: number | null;
}

export interface KeyMoment {
  minute: number;
  type: string;
  who: "you" | "team";
  text: string;
  win_prob_before: number;
  /** Change in win chance caused by this event alone, -1..1. */
  impact: number;
}

/** A stretch of play (a fight and what it led to) and how much it moved the win chance. */
export interface TurningPoint {
  minute: number;
  end_minute: number;
  title: string;
  detail: string;
  /** you: you died first, were caught alone or were already dead; shared: you died later in it; team: you didn't die. */
  fault: "you" | "shared" | "team";
  caught_alone: boolean;
  you_died: boolean;
  dead_before: boolean;
  win_prob_before: number;
  win_prob_after: number;
  /** Change in win chance over the whole play, -1..1. */
  swing: number;
  /** Change from your own death(s) in the play alone. */
  your_part: number;
  enemy_objectives: string[];
}

export interface TurningPoints {
  costly: TurningPoint[];
  gains: TurningPoint[];
  peak: { minute: number; win_prob: number } | null;
  low: { minute: number; win_prob: number } | null;
}

export interface QueueOption {
  key: string;
  label: string;
  games: number;
}

export interface ThrowPlay extends TurningPoint {
  pattern: "caught_alone" | "before_objective" | "first_down" | "other";
  match_id: string;
  champion: string;
  win: boolean;
  game_end_ms: number;
}

export type Throws =
  | {
      available: true;
      games: number;
      losses: number;
      thrown: number;
      thrown_peak: number;
      your_plays: number;
      your_cost_per_game: number | null;
      your_share: number | null;
      patterns: { key: ThrowPlay["pattern"]; label: string; count: number; cost: number }[];
      worst: ThrowPlay[];
      per_game: {
        match_id: string;
        queue_id: number;
        game_end_ms: number;
        champion: string;
        role: string | null;
        win: boolean;
        peak: { minute: number; win_prob: number } | null;
        thrown: boolean;
        your_cost: number;
        worst: TurningPoint | null;
      }[];
    }
  | { available: false; games_cached?: number; games_needed?: number };

export type WinProbability =
  | {
      available: true;
      series: { minute: number; win_prob: number }[];
      moments: KeyMoment[];
      /** Absent from servers older than this feature. */
      turning_points?: TurningPoints;
      your_events_total_impact: number | null;
      model: {
        games: number;
        trained_at: string;
        kind: string;
        brier: Interval;
        auc: Interval;
        calibration_error: number;
      };
    }
  | { available: false; games_cached?: number; games_needed?: number; reason?: string };

export interface ModelEvidence {
  reliability: "low" | "moderate" | "high";
  reasons: string[];
  games: number;
  games_tested: number;
  method: string | null;
  model: string | null;
  auc: Interval | null;
  accuracy: Interval | null;
  brier: Interval | null;
  baseline_brier: Record<string, number | null>;
  calibration: { low: number; high: number; predicted: number; actual: number; count: number }[];
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public retryAfter?: number,
  ) {
    super(message);
  }
}

/** Where the API lives. Empty when the same server hosts the page and the API; set VITE_API_URL when they're
 * hosted separately (e.g. the page on Vercel and the API on Fly). */
const API_BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/+$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(API_BASE + path, { headers: { "Content-Type": "application/json" }, ...init });
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* empty body */
  }
  if (!res.ok) {
    const detail = (body as { detail?: unknown } | null)?.detail;
    const message =
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail.map((d: { msg?: string }) => d.msg ?? "").join("; ")
          : `Request failed (${res.status})`;
    const retry = Number(res.headers.get("Retry-After")) || undefined;
    throw new ApiError(message, res.status, retry);
  }
  return body as T;
}

export const api = {
  lookup: (riotId: string, server: string) =>
    request<{ player: Player; job: Job | null }>("/api/players", {
      method: "POST",
      body: JSON.stringify({ riot_id: riotId, server }),
    }),
  findCached: (server: string, slug: string) =>
    request<{ player: Player }>(`/api/lookup/${encodeURIComponent(server)}/${encodeURIComponent(slug)}`),
  player: (puuid: string) => request<{ player: Player; job: Job | null }>(`/api/players/${puuid}`),
  refresh: (puuid: string) => request<{ job: Job }>(`/api/players/${puuid}/refresh`, { method: "POST" }),
  writeup: (puuid: string) => request<Writeup & { cached: boolean }>(`/api/players/${puuid}/writeup`, { method: "POST" }),
  job: (id: number) => request<Job>(`/api/jobs/${id}`),
  matches: (puuid: string, limit = 20, mode = "all") =>
    request<{ matches: MatchRow[] }>(`/api/players/${puuid}/matches?limit=${limit}&queue=${mode}`),
  achievements: (puuid: string) => request<Achievements>(`/api/players/${puuid}/achievements`),
  match: (puuid: string, matchId: string) =>
    request<MatchDetail>(`/api/players/${puuid}/matches/${encodeURIComponent(matchId)}`),
  champions: (puuid: string, mode = "all") =>
    request<{ champions: ChampionStat[] }>(`/api/players/${puuid}/champions?queue=${mode}`),
  report: (puuid: string, mode = "all") => request<ReportResponse>(`/api/players/${puuid}/report?queue=${mode}`),
  queues: (puuid: string) => request<{ queues: QueueOption[] }>(`/api/players/${puuid}/queues`),
  matchups: (puuid: string, mode = "all", role = "") =>
    request<Matchups>(`/api/players/${puuid}/matchups?queue=${mode}${role ? `&role=${role}` : ""}`),
  lp: (puuid: string) => request<LpHistory>(`/api/players/${puuid}/lp`),
  throws: (puuid: string, mode = "all", games = 20) =>
    request<Throws>(`/api/players/${puuid}/throws?games=${games}&queue=${mode}`),
};

export const isActive = (job: Job | null | undefined) => job?.status === "queued" || job?.status === "running";
