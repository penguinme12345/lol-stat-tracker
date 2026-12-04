import { useState } from "react";
import type { GameTag, Playstyle, Title, Wheel, WheelAxis } from "../lib/api";
import { featureLabel, ordinal, roleLabel, statValue, tierLabel } from "../lib/format";
import { Tip, TipBody } from "./Tip";
import { cx } from "./ui";

const GRADE_TONE: Record<string, string> = {
  S: "text-legendary",
  A: "text-accent",
  B: "text-text",
  C: "text-muted",
  D: "text-loss",
};

const PCT_STATS = new Set(["kill_participation", "dragon_participation_rate", "turret_participation_rate", "kill_share"]);
const INT_STATS = new Set(["gold_diff_10", "xp_diff_10", "cs_10"]);
const fmtStat = (stat: string, x: number) =>
  statValue(x, PCT_STATS.has(stat) ? "pct" : INT_STATS.has(stat) ? (stat.includes("diff") ? "signed" : "int") : "dec");

/** Octagon radar: each spoke is "better than X% of players in your role at your rank". 50 is typical. */
export function PlaystyleWheel({ axes, size = 420 }: { axes: WheelAxis[]; size?: number }) {
  const pad = 100;
  const r = (size - pad * 2) / 2;
  const cx0 = size / 2;
  const cy0 = size / 2;
  const n = axes.length;
  const at = (i: number, value: number) => {
    const angle = -Math.PI / 2 + (i * 2 * Math.PI) / n;
    return [cx0 + Math.cos(angle) * r * (value / 100), cy0 + Math.sin(angle) * r * (value / 100)] as const;
  };
  const ring = (value: number) => axes.map((_, i) => at(i, value).join(",")).join(" ");
  const shape = axes.map((a, i) => at(i, Math.max(4, a.score ?? 0)).join(",")).join(" ");
  return (
    <div className="relative mx-auto w-full max-w-[440px]">
    <svg viewBox={`0 0 ${size} ${size}`} className="w-full" role="img" aria-label="Playstyle wheel">
      {[100, 75, 25].map((v) => (
        <polygon key={v} points={ring(v)} fill={v === 100 ? "var(--color-surface-2)" : "none"} stroke="var(--color-border)" strokeWidth={1} />
      ))}
      <polygon points={ring(50)} fill="none" stroke="var(--color-border-strong)" strokeDasharray="3 4" strokeWidth={1} />
      {axes.map((_, i) => {
        const [x, y] = at(i, 100);
        return <line key={i} x1={cx0} y1={cy0} x2={x} y2={y} stroke="var(--color-border)" strokeWidth={1} />;
      })}
      <polygon points={shape} fill="var(--color-accent)" fillOpacity={0.16} stroke="var(--color-accent)" strokeWidth={1.75} strokeLinejoin="round" />
      {axes.map((a, i) => {
        if (a.score == null) return null;
        const [x, y] = at(i, Math.max(4, a.score));
        return <circle key={a.key} cx={x} cy={y} r={3} fill="var(--color-accent)" />;
      })}
      <text x={at(0, 50)[0] + 4} y={at(0, 50)[1] - 3} className="fill-faint font-mono" fontSize={9}>
        50
      </text>
    </svg>
      {/* Spoke labels are HTML so each one can explain itself on hover or tap. */}
      {axes.map((a, i) => {
        const [x, y] = at(i, 122);
        const side = Math.abs(x - cx0) < 4 ? "-translate-x-1/2" : x > cx0 ? "" : "-translate-x-full";
        return (
          <div
            key={a.key}
            className={cx("absolute -translate-y-1/2", side, x < cx0 - 4 && "text-right", Math.abs(x - cx0) < 4 && "text-center")}
            style={{ left: `${(x / size) * 100}%`, top: `${(y / size) * 100}%` }}
          >
            <Tip content={<AxisTip axis={a} />}>
              <span className="block font-mono leading-tight">
                <span className="block text-[11px] text-muted underline decoration-dotted decoration-faint underline-offset-2 sm:text-xs">
                  {a.label.toLowerCase()}
                </span>
                <span className={cx("block text-xs font-medium sm:text-sm", a.grade ? GRADE_TONE[a.grade] : "text-faint")}>
                  {a.grade ? `${a.grade} · ${Math.round(a.score!)}` : "no data"}
                </span>
              </span>
            </Tip>
          </div>
        );
      })}
    </div>
  );
}

export function ClassTip({ wheel }: { wheel: Wheel }) {
  const best = [...wheel.axes].filter((a) => a.score != null).sort((a, b) => b.score! - a.score!);
  return (
    <TipBody
      title={wheel.class.name}
      kicker={`${roleLabel(wheel.role).toLowerCase()} · lv ${wheel.level}`}
      what={
        <>
          Your class comes from your best wheel spoke and the word before it from your second best. {wheel.class.why}
        </>
      }
      rows={[
        ...best.slice(0, 3).map((a) => [a.label.toLowerCase(), `${a.grade} · ${Math.round(a.score!)}`] as [string, string]),
        ["level", `${wheel.level} = average of all spokes`],
      ]}
      note={`Compared with ${roleLabel(wheel.role).toLowerCase()} players ${wheel.exact_tier ? `in ${tierLabel(wheel.tier).toLowerCase()}` : "at all ranks"}, from your ${wheel.games} games in the role.`}
    />
  );
}

function AxisTip({ axis }: { axis: WheelAxis }) {
  return (
    <TipBody
      title={axis.label}
      kicker={axis.grade ? `grade ${axis.grade} · ${Math.round(axis.score!)}/100` : "no data yet"}
      what={
        <>
          {axis.blurb} The score is the share of players in your role at your rank you beat, averaged over these stats. 50 is
          typical.
        </>
      }
      rows={axis.stats.map((s) => [
        featureLabel(s.stat).toLowerCase(),
        <>
          you {fmtStat(s.stat, s.you)} · typical {fmtStat(s.stat, s.median)} · beat {Math.round(s.better_than_pct)}%
        </>,
      ])}
      note={axis.stats.length ? "S 85+ · A 70+ · B 50+ · C 30+ · D under 30" : "This server's comparison data doesn't have this stat yet."}
    />
  );
}

export function PlaystyleCard({ playstyle }: { playstyle: Playstyle }) {
  const [roleIndex, setRoleIndex] = useState(0);
  const wheel: Wheel | undefined = playstyle.wheels[roleIndex] ?? playstyle.wheels[0];
  const [open, setOpen] = useState<string | null>(null);

  if (!wheel) {
    return (
      <p className="text-sm text-muted">
        {playstyle.benchmarks
          ? "The wheel needs 5 games in one role. Your titles below still count every game."
          : "The wheel compares you with players in your role at your rank, and that comparison data isn't loaded on this server yet."}
      </p>
    );
  }
  return (
    <div className="grid gap-6 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <div>
        {playstyle.wheels.length > 1 && (
          <div className="mb-3 flex flex-wrap gap-1.5" role="tablist" aria-label="Role">
            {playstyle.wheels.map((w, i) => (
              <button
                key={w.role}
                role="tab"
                aria-selected={i === roleIndex}
                onClick={() => setRoleIndex(i)}
                className={cx(
                  "rounded-sm border px-2 py-1 font-mono text-[11px] lowercase",
                  i === roleIndex ? "border-accent text-accent" : "border-border-strong text-muted hover:text-text",
                )}
              >
                {roleLabel(w.role)} · {w.games}
              </button>
            ))}
          </div>
        )}
        <PlaystyleWheel axes={wheel.axes} />
        <p className="mt-2 text-center font-mono text-[11px] text-faint">
          vs {roleLabel(wheel.role).toLowerCase()} players{" "}
          {wheel.exact_tier ? `in ${tierLabel(wheel.tier).toLowerCase()}` : "at all ranks"} · {wheel.population_games.toLocaleString()} games ·
          dashed ring = typical
        </p>
      </div>
      <div className="min-w-0">
        <div className="flex items-baseline gap-3">
          <span className="font-mono text-[11px] text-muted">lv</span>
          <span className="tabular text-4xl font-medium tracking-tight">{wheel.level}</span>
          <Tip content={<ClassTip wheel={wheel} />}>
            <span className="text-xl font-medium tracking-tight text-accent underline decoration-dotted decoration-accent/40 underline-offset-4">
              {wheel.class.name}
            </span>
          </Tip>
        </div>
        <p className="mt-1 text-sm text-muted">{wheel.class.why} Level is the average of the scores below.</p>
        <ul className="mt-4 divide-y divide-border border-y border-border">
          {wheel.axes.map((a) => (
            <li key={a.key}>
              <button
                className="flex w-full items-center gap-3 py-2 text-left hover:bg-surface-2/60"
                onClick={() => setOpen(open === a.key ? null : a.key)}
                aria-expanded={open === a.key}
              >
                <span className={cx("w-5 text-center font-mono text-sm font-medium", a.grade ? GRADE_TONE[a.grade] : "text-faint")}>{a.grade ?? "–"}</span>
                <span className="flex-1 text-sm">{a.label}</span>
                <span className="h-1 w-20 overflow-hidden bg-border sm:w-28">
                  <span className="block h-full bg-accent" style={{ width: `${a.score ?? 0}%` }} />
                </span>
                <span className="tabular w-8 text-right font-mono text-xs text-muted">{a.score == null ? "–" : Math.round(a.score)}</span>
              </button>
              {open === a.key && (
                <div className="pb-3 pl-8 text-xs text-muted">
                  <p>{a.blurb}</p>
                  {a.stats.length ? (
                    <ul className="mt-1.5 space-y-0.5 font-mono">
                      {a.stats.map((s) => (
                        <li key={s.stat}>
                          {featureLabel(s.stat).toLowerCase()}: you {fmtStat(s.stat, s.you)}, typical {fmtStat(s.stat, s.median)} ·{" "}
                          <span className="text-text">better than {ordinal(s.better_than_pct)} pct</span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-1.5">The comparison data on this server doesn't have this stat yet.</p>
                  )}
                </div>
              )}
            </li>
          ))}
        </ul>
        <p className="mt-2 font-mono text-[10px] text-faint">S 85+ · A 70+ · B 50+ · C 30+ · D under 30</p>
      </div>
    </div>
  );
}

const RARITY_STYLE: Record<string, string> = {
  legendary: "border-legendary/50 text-legendary bg-legendary/8",
  epic: "border-epic/45 text-epic bg-epic/8",
  rare: "border-rare/45 text-rare bg-rare/8",
  common: "border-border-strong text-text",
};

export function titleStyle(t: Title) {
  if (t.kind === "curse") return "border-loss/40 text-loss";
  if (t.kind === "quirk") return "border-border-strong text-muted";
  return RARITY_STYLE[t.rarity ?? "common"];
}

const KIND_NOTE = {
  skill: "A strength: you clear this bar.",
  quirk: "A habit, not good or bad on its own.",
  curse: "A weakness worth fixing. It goes away once you're back under the bar.",
} as const;

export function TitleTip({ title }: { title: Title }) {
  return (
    <TipBody
      title={title.name}
      kicker={title.earned ? (title.kind === "skill" ? title.rarity : title.kind) : "locked"}
      what={
        <>
          {title.flavor && <span className="mb-1 block italic text-text">“{title.flavor}”</span>}
          {title.rule}
        </>
      }
      rows={[
        ["you", title.value],
        ["status", title.earned ? "earned" : title.progress != null && title.kind === "skill" ? `${Math.round(title.progress * 100)}% of the way` : "not earned"],
      ]}
      note={KIND_NOTE[title.kind]}
    />
  );
}

export function TitleChip({ title, size = "md" }: { title: Title; size?: "sm" | "md" }) {
  return (
    <Tip content={<TitleTip title={title} />}>
      <span
        className={cx(
          "inline-flex items-center rounded-sm border font-medium",
          size === "sm" ? "px-1.5 py-0.5 text-xs" : "px-2 py-1 text-[13px]",
          titleStyle(title),
        )}
      >
        {title.name}
      </span>
    </Tip>
  );
}

const KIND_LABEL = { skill: "skill", quirk: "quirk", curse: "curse" } as const;
const GROUPS = ["general", "TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] as const;
const groupLabel = (g: string) => (g === "general" ? "Any role" : roleLabel(g));

/** Every title, earned or locked, grouped by role, with its rule and the player's number. */
export function TitleCodex({ titles, compact = false }: { titles: Title[]; compact?: boolean }) {
  const [group, setGroup] = useState<string>("all");
  const [showLocked, setShowLocked] = useState(!compact);
  const inGroup = titles.filter((t) => group === "all" || (t.group ?? "general") === group);
  const earned = inGroup.filter((t) => t.earned);
  const locked = inGroup.filter((t) => !t.earned).sort((a, b) => (b.progress ?? -1) - (a.progress ?? -1));
  const counts = (g: string) => {
    const of = titles.filter((t) => (t.group ?? "general") === g);
    return `${of.filter((t) => t.earned).length}/${of.length}`;
  };
  const groups = GROUPS.filter((g) => titles.some((t) => (t.group ?? "general") === g));
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <span className="font-mono text-xs text-muted">
          <span className="text-text">{titles.filter((t) => t.earned).length}</span> / {titles.length} unlocked
        </span>
        <button className="font-mono text-xs text-accent hover:underline" onClick={() => setShowLocked((v) => !v)}>
          {showLocked ? "hide locked" : `show locked (${locked.length})`}
        </button>
      </div>
      {groups.length > 1 && (
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Title group">
          {["all", ...groups].map((g) => (
            <button
              key={g}
              onClick={() => setGroup(g)}
              aria-pressed={group === g}
              className={cx(
                "rounded-sm border px-2 py-0.5 font-mono text-[11px] lowercase",
                group === g ? "border-accent text-accent" : "border-border-strong text-muted hover:text-text",
              )}
            >
              {g === "all" ? "all" : `${groupLabel(g)} ${counts(g)}`}
            </button>
          ))}
        </div>
      )}
      <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
        {[...earned, ...(showLocked ? locked : [])].map((t) => (
          <li key={t.key} className={cx("rounded-sm border p-3", t.earned ? "border-border-strong" : "border-dashed border-border opacity-80")}>
            <div className="flex items-center justify-between gap-2">
              {t.earned ? (
                <TitleChip title={t} size="sm" />
              ) : (
                <Tip content={<TitleTip title={t} />}>
                  <span className="text-sm text-muted underline decoration-dotted decoration-faint underline-offset-2">{t.name}</span>
                </Tip>
              )}
              <span className="font-mono text-[10px] lowercase text-faint">
                {t.group && t.group !== "general" ? `${roleLabel(t.group)} · ` : ""}
                {t.earned ? `${t.rarity && t.kind === "skill" ? t.rarity : KIND_LABEL[t.kind]}` : "locked"}
              </span>
            </div>
            {t.flavor && <p className="mt-1.5 text-sm italic text-text/90">{t.flavor}</p>}
            <p className="mt-1 text-xs text-muted">{t.rule}</p>
            <div className="mt-1.5 flex items-center gap-2 font-mono text-[11px]">
              <span className="text-faint">you</span>
              <span className="text-text">{t.value}</span>
              {!t.earned && t.progress != null && t.kind !== "curse" && (
                <span className="ml-auto h-1 w-16 overflow-hidden bg-border">
                  <span className="block h-full bg-muted" style={{ width: `${Math.round(t.progress * 100)}%` }} />
                </span>
              )}
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** The overview's fun header: class, level, one-liner and the wheel, with the numbers one hover away. */
export function HeroCard({ playstyle, titles }: { playstyle: Playstyle; titles: Title[] }) {
  const [roleIndex, setRoleIndex] = useState(0);
  const wheel: Wheel | undefined = playstyle.wheels[roleIndex] ?? playstyle.wheels[0];
  if (!wheel) {
    return (
      <div>
        <p className="text-2xl font-medium tracking-tight">Your class is loading in.</p>
        <p className="mt-1 text-sm text-muted">
          {playstyle.benchmarks
            ? "Play 5 games in one role and your class, level and wheel show up here."
            : "Classes compare you with players in your role at your rank, and that data isn't on this server yet."}
        </p>
        {titles.length > 0 && <TitleRow titles={titles} />}
      </div>
    );
  }
  return (
    <div className="grid items-center gap-6 md:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
      <div className="min-w-0">
        {playstyle.wheels.length > 1 && (
          <div className="mb-4 flex flex-wrap gap-1.5" role="tablist" aria-label="Role">
            {playstyle.wheels.map((w, i) => (
              <button
                key={w.role}
                role="tab"
                aria-selected={i === roleIndex}
                onClick={() => setRoleIndex(i)}
                className={cx(
                  "rounded-sm border px-2 py-1 font-mono text-[11px] lowercase",
                  i === roleIndex ? "border-accent text-accent" : "border-border-strong text-muted hover:text-text",
                )}
              >
                {roleLabel(w.role)}
              </button>
            ))}
          </div>
        )}
        <div className="font-mono text-[11px] lowercase text-muted">
          level <span className="text-text">{wheel.level}</span> · {roleLabel(wheel.role).toLowerCase()}
        </div>
        <Tip content={<ClassTip wheel={wheel} />}>
          <h2 className="mt-1 text-4xl leading-[1.05] font-medium tracking-tight text-accent sm:text-5xl">{wheel.class.name}</h2>
        </Tip>
        {wheel.class.tagline && <p className="mt-3 text-lg leading-snug text-text sm:text-xl">{wheel.class.tagline}</p>}
        <div className="mt-4 flex flex-wrap gap-1.5">
          {[...wheel.axes]
            .filter((a) => a.grade === "S" || a.grade === "A")
            .sort((a, b) => b.score! - a.score!)
            .slice(0, 3)
            .map((a) => (
              <Tip key={a.key} content={<AxisTip axis={a} />}>
                <span className="rounded-sm border border-border-strong px-2 py-0.5 font-mono text-[11px] text-muted">
                  <span className={GRADE_TONE[a.grade!]}>{a.grade}</span> {a.label.toLowerCase()}
                </span>
              </Tip>
            ))}
        </div>
        {titles.length > 0 && <TitleRow titles={titles} />}
      </div>
      <div className="mx-auto w-full max-w-[360px]">
        <PlaystyleWheel axes={wheel.axes} />
      </div>
    </div>
  );
}

function TitleRow({ titles }: { titles: Title[] }) {
  return (
    <div className="mt-5 border-t border-border pt-3">
      <div className="mb-2 font-mono text-[11px] lowercase text-faint">titles you're wearing</div>
      <div className="flex flex-wrap gap-1.5">
        {titles.map((t) => (
          <TitleChip key={t.key} title={t} />
        ))}
      </div>
    </div>
  );
}

const TAG_TONE = {
  good: "border-win/30 text-win",
  bad: "border-loss/30 text-loss",
  neutral: "border-border-strong text-muted",
} as const;

export function GameTags({ tags, className }: { tags: GameTag[]; className?: string }) {
  if (!tags.length) return null;
  return (
    <div className={cx("flex flex-wrap gap-1.5", className)}>
      {tags.map((t) => (
        <Tip
          key={t.label}
          content={
            <TipBody
              title={t.label}
              kicker={{ good: "highlight", bad: "watch out", neutral: "note" }[t.tone]}
              what={`Given when: ${t.rule}.`}
              rows={[["this game", t.value]]}
            />
          }
        >
          <span className={cx("rounded-sm border bg-bg/40 px-1.5 py-0.5 text-[11px] leading-tight", TAG_TONE[t.tone])}>{t.label}</span>
        </Tip>
      ))}
    </div>
  );
}
