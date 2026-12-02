export const SERVERS: { value: string; label: string }[] = [
  { value: "na1", label: "North America" },
  { value: "euw1", label: "Europe West" },
  { value: "eun1", label: "Europe Nordic & East" },
  { value: "kr", label: "Korea" },
  { value: "jp1", label: "Japan" },
  { value: "br1", label: "Brazil" },
  { value: "la1", label: "Latin America North" },
  { value: "la2", label: "Latin America South" },
  { value: "oc1", label: "Oceania" },
  { value: "tr1", label: "Turkey" },
  { value: "ru", label: "Russia" },
  { value: "me1", label: "Middle East" },
  { value: "sg2", label: "Southeast Asia" },
  { value: "tw2", label: "Taiwan, Hong Kong & Macao" },
  { value: "vn2", label: "Vietnam" },
];

export const serverLabel = (value: string) => SERVERS.find((s) => s.value === value)?.label ?? value.toUpperCase();

const ROLE_LABELS: Record<string, string> = {
  TOP: "Top",
  JUNGLE: "Jungle",
  MIDDLE: "Mid",
  BOTTOM: "Bot",
  UTILITY: "Support",
};
export const roleLabel = (role: string | null | undefined) => (role ? (ROLE_LABELS[role] ?? role) : "–");

const QUEUES: Record<number, string> = {
  400: "Draft",
  420: "Ranked Solo",
  430: "Blind",
  440: "Ranked Flex",
  480: "Swiftplay",
  490: "Quickplay",
};
export const queueLabel = (id: number) => QUEUES[id] ?? "Normal";

export const pct = (x: number | null | undefined, digits = 0) =>
  x == null || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(digits)}%`;

export const num = (x: number | null | undefined, digits = 1) =>
  x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(digits);

export const signed = (x: number | null | undefined, digits = 0) =>
  x == null || Number.isNaN(x) ? "–" : `${x > 0 ? "+" : ""}${x.toFixed(digits)}`;

export const kda = (k: number, d: number, a: number) => (d === 0 ? "Perfect" : ((k + a) / d).toFixed(2));

export function timeAgo(ms: number | string | null | undefined): string {
  if (!ms) return "–";
  const then = typeof ms === "number" ? ms : Date.parse(ms);
  const minutes = Math.round((Date.now() - then) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  if (days < 30) return `${days}d ago`;
  return new Date(then).toLocaleDateString();
}

export const duration = (minutes: number | null | undefined) => {
  if (!minutes) return "–";
  const m = Math.floor(minutes);
  const s = Math.round((minutes - m) * 60);
  return `${m}:${String(s).padStart(2, "0")}`;
};

/** Riot ID <-> URL slug. Tags can't contain "-", so the last dash splits name and tag. */
export const toSlug = (gameName: string, tagLine: string) => `${gameName}-${tagLine}`;
export const fromSlug = (slug: string) => {
  const i = slug.lastIndexOf("-");
  return i > 0 ? `${slug.slice(0, i)}#${slug.slice(i + 1)}` : slug;
};

/** Human-readable names for feature columns used in coaching text. */
const FEATURE_LABELS: Record<string, string> = {
  deaths: "Deaths",
  kills: "Kills",
  assists: "Assists",
  cs_per_min: "CS per minute",
  gold_per_min: "Gold per minute",
  damage_per_min: "Damage per minute",
  vision_per_min: "Vision per minute",
  kill_participation: "Kill participation",
  team_damage_share: "Damage share",
  damage_share: "Damage share",
  gold_diff_10: "Gold diff @10",
  gold_diff_15: "Gold diff @15",
  cs_diff_10: "CS diff @10",
  xp_diff_10: "XP diff @10",
  deaths_before_15: "Deaths before 15m",
  cs_10: "CS @10",
  control_wards_per_game: "Control wards",
  dragon_participation_rate: "Dragon participation",
  turret_participation_rate: "Tower participation",
  xp_diff_15: "XP diff @15",
  cs_diff_15: "CS diff @15",
};

const TIER_NAMES: Record<string, string> = {
  IRON: "Iron",
  BRONZE: "Bronze",
  SILVER: "Silver",
  GOLD: "Gold",
  PLATINUM: "Platinum",
  EMERALD: "Emerald",
  DIAMOND: "Diamond",
  MASTER: "Master",
  GRANDMASTER: "Grandmaster",
  CHALLENGER: "Challenger",
};
export const tierLabel = (tier: string) => TIER_NAMES[tier] ?? tier;
export const rankLabel = (rank: { tier: string; division: string | null; lp: number | null }) =>
  `${tierLabel(rank.tier)}${rank.division ? ` ${rank.division}` : ""}${rank.lp != null ? ` · ${rank.lp} LP` : ""}`;

/** "73rd" */
export function ordinal(n: number) {
  const v = Math.round(n);
  const s = ["th", "st", "nd", "rd"];
  const mod = v % 100;
  return `${v}${s[(mod - 20) % 10] || s[mod] || s[0]}`;
}
export const featureLabel = (f: string) =>
  FEATURE_LABELS[f] ?? f.replace(/^(num|cat)__/, "").replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());

/** Format a stat the way the coaching text does ("int", "dec", "pct", "signed"). */
export function statValue(x: number | null | undefined, fmt: "int" | "dec" | "pct" | "signed" = "dec") {
  if (x == null || Number.isNaN(x)) return "–";
  if (fmt === "int") return x.toFixed(0);
  if (fmt === "pct") return `${(x * 100).toFixed(0)}%`;
  if (fmt === "signed") return signed(x);
  return x.toFixed(1);
}
