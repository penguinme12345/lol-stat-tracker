import { ArrowRight } from "lucide-react";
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

  const h = compact ? "h-9 text-sm" : "h-12";
  return (
    <form onSubmit={submit} className="w-full">
      <div className="flex flex-col gap-2 sm:flex-row sm:gap-0 sm:rounded-sm sm:border sm:border-border-strong sm:bg-surface sm:focus-within:border-muted">
        <label className="sr-only" htmlFor={compact ? "riot-id-compact" : "riot-id"}>
          Riot ID
        </label>
        <input
          id={compact ? "riot-id-compact" : "riot-id"}
          value={riotId}
          onChange={(e) => setRiotId(e.target.value)}
          placeholder="Name#TAG"
          maxLength={40}
          autoComplete="off"
          spellCheck={false}
          className={cx(
            "w-full min-w-0 rounded-sm sm:flex-1 border border-border-strong bg-surface px-3 font-mono text-text placeholder:text-faint focus:outline-none sm:border-0 sm:bg-transparent",
            h,
          )}
        />
        <label className="sr-only" htmlFor={compact ? "server-compact" : "server"}>
          Server
        </label>
        <select
          id={compact ? "server-compact" : "server"}
          value={server}
          onChange={(e) => setServer(e.target.value)}
          className={cx(
            "rounded-sm border border-border-strong bg-surface px-3 text-sm text-text focus:outline-none sm:rounded-none sm:border-0 sm:border-l sm:bg-transparent",
            h,
          )}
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
            "inline-flex items-center justify-center gap-2 rounded-sm bg-accent px-5 font-medium text-bg hover:bg-text disabled:opacity-60 sm:m-1 sm:h-auto",
            h,
          )}
        >
          {busy ? "Looking up…" : "Analyze"}
          <ArrowRight className="size-4" aria-hidden />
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
