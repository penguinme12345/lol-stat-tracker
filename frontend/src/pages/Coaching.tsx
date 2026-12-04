import { Info, Minus, Sparkles, TrendingDown, TrendingUp } from "lucide-react";
import { FocusChart } from "../components/FocusChart";
import { RankComparison } from "../components/RankComparison";
import { Badge, Card, EmptyState, ErrorState, Label, ProgressBar, ResultChip, Skeleton, cx } from "../components/ui";
import type { Coaching as CoachingData } from "../lib/api";
import { statValue } from "../lib/format";
import { useMode, useQueues, useReport, useWriteup } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

export function Coaching() {
  const { player } = usePlayer();
  const [mode] = useMode();
  const report = useReport(player.puuid, mode);
  const modeLabel = useQueues(player.puuid).data?.find((q) => q.key === mode)?.label;

  if (report.isPending) return <Skeleton className="h-[600px]" />;
  if (report.isError) return <ErrorState error={report.error} />;
  if (!report.data) return <EmptyState title="No coaching yet">It appears after your first update finishes.</EmptyState>;
  const coaching = report.data.report.coaching;
  const population = report.data.report.population;
  if (!coaching) {
    return (
      <div className="space-y-5">
        <EmptyState title="Not enough games yet">
          Coaching starts at 5 Summoner's Rift games. You have {report.data.games_analyzed}{mode === "all" ? "" : " in this mode"}.
        </EmptyState>
        {population && <RankComparison data={population} />}
      </div>
    );
  }

  const nextUp = coaching.next_up ?? [];
  return (
    <div className="space-y-5">
      <Card title="In short">
        <p className="max-w-4xl text-lg leading-relaxed tracking-tight text-text/90">{coaching.summary}</p>
        {mode !== "all" && (
          <p className="mt-3 font-mono text-[11px] text-muted">
            from your {report.data.games_analyzed} {(modeLabel ?? mode).toLowerCase()} games only
          </p>
        )}
      </Card>

      {mode === "all" && (report.data.writeup_enabled || report.data.report.writeup) && (
        // Keyed by report so a note asked for before a sync never shows next to the new numbers.
        <WriteupCard
          key={String(report.data.generated_at)}
          puuid={player.puuid}
          stored={report.data.report.writeup?.text ?? null}
        />
      )}

      <div className="grid gap-5 lg:grid-cols-3">
        <FocusCard focus={coaching.focus} />
        <div className="space-y-5">
          <PerformanceCard performance={coaching.performance} />
          <FormCard form={coaching.form} />
        </div>
      </div>

      {(nextUp.length > 0 || coaching.deaths) && (
        <div className="grid gap-5 lg:grid-cols-2">
          {nextUp.length > 0 && <NextUpCard items={nextUp} />}
          {coaching.deaths && <DeathsCard deaths={coaching.deaths} />}
        </div>
      )}

      {(coaching.strengths.length > 0 || coaching.weaknesses.length > 0) && (
        <div className="grid gap-5 md:grid-cols-2">
          <ListCard title="What you do well" items={coaching.strengths} tone="win" empty="Nothing clearly above typical yet." />
          <ListCard title="What's holding you back" items={coaching.weaknesses} tone="loss" empty="Nothing clearly below typical." />
        </div>
      )}

      {population && <RankComparison data={population} />}

      <ModelCard coaching={coaching} games={report.data.games_analyzed} />
    </div>
  );
}

function FocusCard({ focus }: { focus: CoachingData["focus"] }) {
  if (!focus) {
    return (
      <Card title="Focus for your next games" className="lg:col-span-2">
        <p className="text-sm text-muted">
          Nothing stands out yet. None of your habits is clearly below typical, and none clearly separates your wins from
          your losses. Keep playing and this fills in.
        </p>
      </Card>
    );
  }
  const p = focus.progress;
  const Trend = p.trend === "improving" ? TrendingUp : p.trend === "slipping" ? TrendingDown : Minus;
  return (
    <Card title="Focus for your next games" className="lg:col-span-2">
      <p className="border-l-2 border-accent pl-4 text-2xl leading-snug font-medium tracking-tight">{focus.headline}</p>
      <p className="mt-3 text-sm text-muted">{focus.why}</p>
      <div className="mt-4 flex gap-3 rounded-sm bg-surface-2 p-3 text-sm">
        <span className="font-mono text-xs leading-5 text-accent">how</span>
        <span>{focus.tip}</span>
      </div>
      <div className="mt-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-sm">
          <span className="font-mono text-xs text-muted">your progress</span>
          {p.trend && (
            <Badge tone={p.trend === "improving" ? "win" : p.trend === "slipping" ? "loss" : "neutral"}>
              <Trend className="size-3.5" aria-hidden />
              {p.trend === "improving" ? "Improving" : p.trend === "slipping" ? "Slipping" : "Steady"}: last 10 games{" "}
              {statValue(p.recent, focus.fmt)} vs {statValue(p.previous, focus.fmt)} before
            </Badge>
          )}
        </div>
        <FocusChart series={p.series} goal={focus.goal} label={focus.label} fmt={focus.fmt} />
      </div>
    </Card>
  );
}

function NextUpCard({ items }: { items: NonNullable<CoachingData["next_up"]> }) {
  return (
    <Card title="After that, work on">
      <ol className="space-y-4">
        {items.map((n, i) => (
          <li key={n.stat} className="flex gap-3">
            <span className="tabular w-6 shrink-0 pt-px font-mono text-xs text-faint">
              {String(i + 2).padStart(2, "0")}
            </span>
            <div className="min-w-0 text-sm">
              <p className="font-medium text-text">{n.headline}</p>
              <p className="mt-1 text-muted">{n.why}</p>
              <p className="mt-1">
                <span className="font-mono text-xs text-accent">how </span>
                {n.tip}
              </p>
            </div>
          </li>
        ))}
      </ol>
    </Card>
  );
}

function DeathsCard({ deaths }: { deaths: NonNullable<CoachingData["deaths"]> }) {
  const shown = deaths.patterns.filter((p) => p.you > 0 || (p.typical ?? 0) > 0);
  const max = Math.max(0.5, ...shown.map((p) => Math.max(p.you, p.typical ?? 0)));
  const reference = deaths.compare === "rank" ? "typical at your rank" : deaths.compare === "wins" ? "your wins" : null;
  return (
    <Card title="How your deaths happen">
      <p className="mb-4 text-sm text-muted">
        {deaths.deaths_per_game.toFixed(1)} deaths a game over your last {deaths.games} games. One death can fit more
        than one kind.
      </p>
      {shown.length ? (
        <ul className="space-y-3">
          {shown.map((p) => (
            <li key={p.stat} title={p.text}>
              <div className="flex items-baseline justify-between gap-3 text-sm">
                <span className={cx(p.stands_out ? "font-medium text-text" : "text-muted")}>{p.title}</span>
                <span className="tabular shrink-0 text-muted">
                  <span className={cx("font-medium", p.stands_out ? "text-text" : "")}>{p.you.toFixed(1)}</span>
                  {p.typical != null && <> vs {p.typical.toFixed(1)}</>}
                </span>
              </div>
              <div className="relative mt-1.5 h-1.5 bg-surface-2" aria-hidden>
                <div
                  className={cx("h-1.5", p.stands_out ? "bg-loss" : "bg-muted/40")}
                  style={{ width: `${(p.you / max) * 100}%` }}
                />
                {p.typical != null && (
                  <div
                    className="absolute -top-1 h-3.5 w-px bg-text"
                    style={{ left: `calc(${(p.typical / max) * 100}% - 1px)` }}
                  />
                )}
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-sm text-muted">Your recent deaths don't fit any of these patterns.</p>
      )}
      {reference && (
        <p className="mt-4 flex items-center gap-2 font-mono text-[11px] text-muted">
          <span className="inline-block h-1.5 w-4 bg-loss" aria-hidden /> you, per game
          <span className="ml-2 inline-block h-3 w-px bg-text" aria-hidden /> {reference}
        </p>
      )}
    </Card>
  );
}

function PerformanceCard({ performance }: { performance: CoachingData["performance"] }) {
  return (
    <Card title="Performance score">
      {performance.value != null ? (
        <>
          <div className="tabular text-5xl font-medium tracking-tight">
            {performance.value}
            <span className="font-mono text-sm text-faint">/100</span>
          </div>
          <ProgressBar value={performance.value} max={100} className="mt-2" />
        </>
      ) : null}
      <p className="mt-2 text-sm text-muted">{performance.text}</p>
    </Card>
  );
}

function FormCard({ form }: { form: CoachingData["form"] }) {
  return (
    <Card title="Recent form">
      <div className="flex flex-wrap gap-1.5" aria-label={`Last ${form.games} results`}>
        {form.last.map((w, i) => (
          <ResultChip key={i} win={w === 1} />
        ))}
      </div>
      <p className="mt-3 text-sm text-muted">{form.text}</p>
    </Card>
  );
}

function ListCard({
  title,
  items,
  tone,
  empty,
}: {
  title: string;
  items: { stat: string; text: string }[];
  tone: "win" | "loss";
  empty: string;
}) {
  return (
    <Card title={title}>
      {items.length ? (
        <ul className="space-y-2 text-sm">
          {items.map((s) => (
            <li key={s.stat} className="flex gap-2">
              <span className={cx("mt-[9px] h-px w-3 shrink-0", tone === "win" ? "bg-win" : "bg-loss")} aria-hidden />
              <span>{s.text}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-sm text-muted">{empty}</p>
      )}
    </Card>
  );
}

function ModelCard({ coaching, games }: { coaching: CoachingData; games: number }) {
  const { evidence, what_ifs: whatIfs, personal_adjustment: adjustment, model_source: source } = coaching;
  const acc = evidence.accuracy;
  const range =
    acc?.value != null && acc.low != null && acc.high != null
      ? `${Math.round(acc.value * 100)}% of the time (likely between ${Math.round(acc.low * 100)}% and ${Math.round(acc.high * 100)}%)`
      : null;
  const label = { high: "High", moderate: "Moderate", low: "Low" }[evidence.reliability];
  return (
    <Card title="What the numbers say">
      <div className="grid gap-5 lg:grid-cols-2">
        <div>
          <Label className="mb-2">If you matched players at your rank</Label>
          {whatIfs.length ? (
            <ul className="space-y-2 text-sm">
              {whatIfs.map((w) => (
                <li key={w.stat} className="flex items-start justify-between gap-3">
                  <span>{w.text}</span>
                  <span className="tabular shrink-0 font-mono text-xs text-win">+{Math.round(w.win_rate_delta * 100)}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-muted">
              {source
                ? "None of your below-typical habits moves the win chance much."
                : "Shown once a model has passed its tests on held-out games."}
            </p>
          )}
          {adjustment && <p className="mt-4 text-sm">{adjustment.text}</p>}
        </div>
        <div className="flex gap-2 text-sm text-muted">
          <Info className="mt-0.5 size-4 shrink-0 text-accent" aria-hidden />
          <div className="space-y-1">
            {source === "population" ? (
              <p>
                Estimates come from a model trained on games from players across ranks, and checked on games it hadn't
                seen. They show what usually goes with winning, not a guarantee.
              </p>
            ) : source === "personal" ? (
              <p>
                <span className="font-medium text-text">Confidence: {label}.</span> Estimates come from a model of your
                own {games} games
                {evidence.games_tested ? `, tested on the ${evidence.games_tested} most recent ones it hadn't seen` : ""}.
                {range && ` It called the result correctly ${range}.`}
              </p>
            ) : (
              <p>
                <span className="font-medium text-text">Confidence: {label}.</span> No model has earned trust yet, so
                the advice here compares your averages with your own wins and with players at your rank.
              </p>
            )}
            {source !== "population" && evidence.reasons.map((r) => <p key={r}>{r}</p>)}
          </div>
        </div>
      </div>
    </Card>
  );
}

function WriteupCard({ puuid, stored }: { puuid: string; stored: string | null }) {
  const writeup = useWriteup(puuid);
  const text = stored ?? writeup.data?.text ?? null;
  return (
    <Card
      title={
        <span className="flex items-center gap-2">
          <Sparkles className="size-3.5 text-accent" aria-hidden /> Coach's note
        </span>
      }
    >
      {text ? (
        <>
          <div className="space-y-3 text-sm leading-relaxed">
            {text.split(/\n\s*\n/).map((p, i) => (
              <p key={i}>{p}</p>
            ))}
          </div>
          <p className="mt-3 text-xs text-muted">
            Written by AI from the numbers on this page only. If it ever disagrees with them, trust the numbers.
          </p>
        </>
      ) : (
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => writeup.mutate()}
            disabled={writeup.isPending}
            className="rounded-sm bg-accent px-3 py-1.5 text-sm font-medium text-bg hover:bg-text disabled:opacity-60"
          >
            {writeup.isPending ? "Writing…" : "Write it up for me"}
          </button>
          <span className="text-sm text-muted">
            {writeup.isError
              ? writeup.error instanceof Error
                ? writeup.error.message
                : "Something went wrong."
              : "A short note in plain words, written by AI from the numbers below."}
          </span>
        </div>
      )}
    </Card>
  );
}
