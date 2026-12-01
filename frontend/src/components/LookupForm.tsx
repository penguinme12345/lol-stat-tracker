import { Search } from "lucide-react";
import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router";
import { api } from "../lib/api";
import { SERVERS, toSlug } from "../lib/format";
import { cx } from "./ui";

const LAST_SERVER_KEY = "lct:server";

function readLastServer() {
  try {
    return localStorage.getItem(LAST_SERVER_KEY) ?? "na1";
  } catch {
    return "na1";
  }
}

export function LookupForm({ compact = false, initialRiotId = "" }: { compact?: boolean; initialRiotId?: string }) {
  const navigate = useNavigate();
  const [riotId, setRiotId] = useState(initialRiotId);
  const [server, setServer] = useState(readLastServer);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    const value = riotId.trim();
    if (!value.includes("#")) {
      setError("Enter your Riot ID as Name#TAG, for example Faker#KR1.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      localStorage.setItem(LAST_SERVER_KEY, server);
    } catch {
      /* storage unavailable */
    }
    try {
      const { player } = await api.lookup(value, server);
      navigate(`/p/${player.platform}/${encodeURIComponent(toSlug(player.game_name, player.tag_line))}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Lookup failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="w-full">
      <div className={cx("flex flex-col gap-2 sm:flex-row", compact && "sm:gap-2")}>
        <label className="sr-only" htmlFor={compact ? "riot-id-compact" : "riot-id"}>
          Riot ID
        </label>
        <input
          id={compact ? "riot-id-compact" : "riot-id"}
          value={riotId}
          onChange={(e) => setRiotId(e.target.value)}
          placeholder="Riot ID, e.g. Faker#KR1"
          maxLength={40}
          autoComplete="off"
          className={cx(
            "min-w-0 flex-1 rounded-lg border border-border bg-surface-2 px-3 text-text placeholder:text-muted",
            compact ? "h-9 text-sm" : "h-12",
          )}
        />
        <label className="sr-only" htmlFor={compact ? "server-compact" : "server"}>
          Server
        </label>
        <select
          id={compact ? "server-compact" : "server"}
          value={server}
          onChange={(e) => setServer(e.target.value)}
          className={cx("rounded-lg border border-border bg-surface-2 px-3 text-text", compact ? "h-9 text-sm" : "h-12")}
        >
          {SERVERS.map((s) => (
            <option key={s.value} value={s.value}>
              {s.label}
            </option>
          ))}
        </select>
        <button
          type="submit"
          disabled={busy}
          className={cx(
            "inline-flex items-center justify-center gap-2 rounded-lg bg-gold px-4 font-semibold text-bg hover:bg-gold-soft disabled:opacity-60",
            compact ? "h-9 text-sm" : "h-12",
          )}
        >
          <Search className="size-4" aria-hidden />
          {busy ? "Looking up…" : "Analyze"}
        </button>
      </div>
      {error && (
        <p role="alert" className="mt-2 text-sm text-loss">
          {error}
        </p>
      )}
    </form>
  );
}
