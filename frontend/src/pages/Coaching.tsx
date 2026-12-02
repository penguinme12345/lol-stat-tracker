import { Info } from "lucide-react";
import { RankComparison } from "../components/RankComparison";
import { Badge, Card, EmptyState, ErrorState, ProgressBar, Skeleton, cx } from "../components/ui";
import { featureLabel, num } from "../lib/format";
import { useReport } from "../lib/queries";
import type { ModelEvidence } from "../lib/api";
import { usePlayer } from "./PlayerLayout";

const TIER_LABELS: Record<string, string> = {
  early_game: "Early game",
  mid_game: "Mid game",
  late_game: "Late game",
  objective_control: "Objectives",
  fighting_impact: "Fighting",
  consistency: "Consistency",
};

const DIMENSION_LABELS: Record<string, string> = {
  early_pressure: "Early pressure",
  lead_stability: "Lead stability",
  late_game_control: "Late game control",
  objective_fight_impact: "Objective fights",
  combat_efficiency: "Combat efficiency",
  consistency: "Consistency",
  map_presence: "Map presence",
  snowball_efficiency: "Snowballing",
  risk_index: "Risk taking",
  clutch_reliability: "Clutch plays",
};

export function Coaching() {
  const { player } = usePlayer();
  const report = useReport(player.puuid);

  if (report.isPending) return <Skeleton className="h-[600px]" />;
  if (report.isError) return <ErrorState error={report.error} />;
  if (!report.data) return <EmptyState title="No coaching yet">It appears after your first update finishes.</EmptyState>;
  const intel = report.data.report.intelligence;
  const population = report.data.report.population;
  if (!intel) {
    return (
      <div className="space-y-5">
        <EmptyState title="Not enough games yet">
          Coaching needs {report.data.report.games_needed ?? 20} Summoner's Rift games. You have {report.data.games_analyzed}.
        </EmptyState>
        {population && <RankComparison data={population} />}
      </div>
    );
  }
  const lowConfidence = intel.confidence === "Low";

  return (
    <div className="space-y-5">
      <EvidenceNote evidence={intel.evidence} games={report.data.games_analyzed} lowConfidence={lowConfidence} />

      {population && <RankComparison data={population} />}

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="Focus goal" className="lg:col-span-2">
          <p className="text-xl font-semibold text-gold-soft">{intel.focus_goal}</p>
          <ul className="mt-4 space-y-2 text-sm">
            {intel.top_improvements.map((t) => (
              <li key={t} className="flex gap-2">
                <span className="mt-2 size-1.5 shrink-0 rounded-full bg-gold" aria-hidden />
                <span>{t}</span>
              </li>
            ))}
          </ul>
          <p className="mt-4 text-sm leading-relaxed text-muted">{intel.ai_feedback}</p>
        </Card>

        <Card title="Your playstyle">
          <div className="text-lg font-semibold">{intel.primary_archetype}</div>
          {intel.secondary_archetypes.length > 0 && (
            <div className="mt-1 text-sm text-muted">Also: {intel.secondary_archetypes.join(", ")}</div>
          )}
          <div className="mt-4 flex flex-wrap gap-2">
            {intel.player_tags.map((t) => (
              <Badge key={t.name} title={t.reason}>
                {t.name}
              </Badge>
            ))}
          </div>
          <div className="mt-4 text-sm">
            <span className="text-muted">Momentum: </span>
            {intel.momentum.label} <span className="text-muted">({intel.momentum.reason})</span>
          </div>
        </Card>
      </div>

      <Card title="Ratings by phase">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {Object.entries(intel.tier_ratings).map(([key, r]) => (
            <div key={key} className="rounded-lg border border-border bg-surface-2 p-3">
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium">{TIER_LABELS[key] ?? key}</span>
                <Badge tone={r.percentile >= 0.6 ? "win" : r.percentile < 0.4 ? "loss" : "neutral"}>{r.tier}</Badge>
              </div>
              <p className="mt-2 text-xs text-muted">{r.summary}</p>
            </div>
          ))}
        </div>
      </Card>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Behavior profile">
          <ul className="space-y-3">
            {Object.entries(intel.behavioral_dimensions).map(([key, value]) => (
              <li key={key}>
                <div className="mb-1 flex justify-between text-sm">
                  <span>{DIMENSION_LABELS[key] ?? key}</span>
                  <span className="tabular text-muted">{value}</span>
                </div>
                <ProgressBar value={value} max={100} />
              </li>
            ))}
          </ul>
        </Card>

        <Card title="What-ifs from your own games">
          {intel.counterfactual_deltas.length ? (
            <ul className="divide-y divide-border text-sm">
              {intel.counterfactual_deltas.map((c) => (
                <li key={c.feature} className="flex items-center justify-between gap-3 py-2">
                  <span>
                    {featureLabel(c.feature)}: {num(c.from)} → {num(c.to)}
                  </span>
                  <span className={cx("tabular font-semibold", c.win_rate_delta_pct >= 0 ? "text-win" : "text-loss")}>
                    {c.win_rate_delta_pct >= 0 ? "+" : ""}
                    {num(c.win_rate_delta_pct)} pts win rate
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-muted">Not enough variation in your games yet.</p>
          )}
          {intel.niche_improvements.length > 0 && (
            <>
              <div className="mt-4 mb-1 text-xs text-muted">Small habits to try</div>
              <ul className="list-disc space-y-1 pl-5 text-sm">
                {intel.niche_improvements.map((n) => (
                  <li key={n}>{n}</li>
                ))}
              </ul>
            </>
          )}
        </Card>
      </div>
    </div>
  );
}

function EvidenceNote({
  evidence,
  games,
  lowConfidence,
}: {
  evidence: ModelEvidence | undefined;
  games: number;
  lowConfidence: boolean;
}) {
  const acc = evidence?.accuracy;
  const range =
    acc?.value != null && acc.low != null && acc.high != null
      ? `${Math.round(acc.value * 100)}% (likely between ${Math.round(acc.low * 100)}% and ${Math.round(acc.high * 100)}%)`
      : null;
  const label = { high: "High", moderate: "Moderate", low: "Low" }[evidence?.reliability ?? (lowConfidence ? "low" : "moderate")];
  return (
    <div className="flex gap-2 rounded-xl border border-border bg-surface p-4 text-sm text-muted">
      <Info className="mt-0.5 size-4 shrink-0 text-gold" aria-hidden />
      <div className="space-y-1">
        <p>
          <span className="font-medium text-text">Confidence: {label}.</span> Based on {games} games
          {evidence ? `, and tested on the ${evidence.games_tested} most recent ones it hadn't seen` : ""}.
          {range && ` It called the result correctly ${range} of the time.`}
        </p>
        {evidence?.reasons.map((r) => <p key={r}>{r}</p>)}
        {evidence?.reliability === "low" && (
          <p>Until that changes, "what if" estimates are hidden and the tips below are based on your averages only.</p>
        )}
      </div>
    </div>
  );
}
