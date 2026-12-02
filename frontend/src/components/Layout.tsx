import { Link, Outlet } from "react-router";

export function AppLayout() {
  return (
    <div className="flex min-h-dvh flex-col">
      <header className="border-b border-border bg-bg/80 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-6xl items-center gap-3 px-4">
          <Link to="/" className="flex items-center gap-2 font-semibold">
            <span className="grid size-7 place-items-center rounded-md bg-gold text-sm font-black text-bg">L</span>
            <span>LoL Coach Tracker</span>
          </Link>
        </div>
      </header>
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6">
        <Outlet />
      </main>
      <footer className="border-t border-border">
        <div className="mx-auto max-w-6xl space-y-2 px-4 py-6 text-xs text-muted">
          <p>
            Only Summoner's Rift games (Ranked, Draft, Blind, Quickplay, Swiftplay) are analyzed.{" "}
            <Link to="/legal" className="underline hover:text-text">
              Privacy &amp; legal
            </Link>
          </p>
          <p>
            LoL Coach Tracker isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or
            anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated
            properties are trademarks or registered trademarks of Riot Games, Inc.
          </p>
        </div>
      </footer>
    </div>
  );
}
