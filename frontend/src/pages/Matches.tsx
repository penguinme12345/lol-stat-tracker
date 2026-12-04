import { useMemo, useState } from "react";
import { MatchList } from "../components/MatchList";
import { EmptyState, ErrorState, Skeleton } from "../components/ui";
import { roleLabel } from "../lib/format";
import { useMatches, useMode } from "../lib/queries";
import { usePlayer } from "./PlayerLayout";

type ResultFilter = "all" | "wins" | "losses";

export function Matches() {
  const { player } = usePlayer();
  const [mode] = useMode();
  const matches = useMatches(player.puuid, 100, mode);
  const [champion, setChampion] = useState("all");
  const [role, setRole] = useState("all");
  const [result, setResult] = useState<ResultFilter>("all");

  const all = useMemo(() => matches.data ?? [], [matches.data]);
  const champions = useMemo(() => [...new Set(all.map((m) => m.champion))].sort(), [all]);
  const roles = useMemo(() => [...new Set(all.map((m) => m.role).filter(Boolean))], [all]);
  const filtered = all.filter(
    (m) =>
      (champion === "all" || m.champion === champion) &&
      (role === "all" || m.role === role) &&
      (result === "all" || (result === "wins" ? m.win === 1 : m.win === 0)),
  );

  if (matches.isPending) return <Skeleton className="h-96" />;
  if (matches.isError) return <ErrorState error={matches.error} />;
  if (!all.length) return <EmptyState title={mode === "all" ? "No Summoner's Rift games yet" : "No games in this mode"}>{mode === "all" ? "Update your games to see them here." : "Pick another mode above."}</EmptyState>;

  const select = "h-9 rounded-sm border border-border bg-surface px-2 text-sm";
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <select aria-label="Champion" className={select} value={champion} onChange={(e) => setChampion(e.target.value)}>
          <option value="all">All champions</option>
          {champions.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
        <select aria-label="Role" className={select} value={role} onChange={(e) => setRole(e.target.value)}>
          <option value="all">All roles</option>
          {roles.map((r) => (
            <option key={r} value={r}>
              {roleLabel(r)}
            </option>
          ))}
        </select>
        <select aria-label="Result" className={select} value={result} onChange={(e) => setResult(e.target.value as ResultFilter)}>
          <option value="all">Wins and losses</option>
          <option value="wins">Wins</option>
          <option value="losses">Losses</option>
        </select>
        <span className="ml-auto text-sm text-muted">
          {filtered.length} of {all.length} games
        </span>
      </div>
      {filtered.length ? <MatchList matches={filtered} /> : <EmptyState title="No games match these filters" />}
    </div>
  );
}
