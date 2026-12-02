import { Link, Outlet } from "react-router";

/** The mark: three nested contour lines with a point at the peak. */
export function Mark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth={1.4} aria-hidden>
      <path d="M3.5 17.5c1-6 4.5-11 8.5-11s7.5 5 8.5 11" />
      <path d="M7 17.5c.8-3.8 2.7-7 5-7s4.2 3.2 5 7" />
      <circle cx="12" cy="14.6" r="1.6" fill="currentColor" stroke="none" />
      <path d="M2 20.5h20" />
    </svg>
  );
}

export function AppLayout() {
  return (
    <div className="flex min-h-dvh flex-col">
      <header className="border-b border-border">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4">
          <Link to="/" className="flex items-center gap-2.5" aria-label="LoL Coach Tracker home">
            <Mark className="size-6 text-accent" />
            <span className="font-medium tracking-tight">
              <span className="font-mono text-sm text-muted">lol/</span>coach tracker
            </span>
          </Link>
          <span className="hidden font-mono text-[11px] text-faint sm:block">summoner's rift · personal coaching</span>
        </div>
      </header>
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:py-8">
        <Outlet />
      </main>
      <footer className="mt-10 border-t border-border">
        <div className="mx-auto grid max-w-6xl gap-4 px-4 py-8 font-mono text-[11px] leading-relaxed text-faint sm:grid-cols-[1fr_2fr]">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-muted">
              <Mark className="size-4" /> lol coach tracker
            </div>
            <p>
              Summoner's Rift games only.{" "}
              <Link to="/legal" className="underline decoration-faint underline-offset-2 hover:text-text">
                privacy &amp; legal
              </Link>
            </p>
          </div>
          <p>
            LoL Coach Tracker isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or
            anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated
            properties are trademarks or registered trademarks of Riot Games, Inc. Champion art © Riot Games.
          </p>
        </div>
      </footer>
    </div>
  );
}
