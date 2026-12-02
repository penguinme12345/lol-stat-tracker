import { Activity, Swords, Target } from "lucide-react";
import { Navigate, useSearchParams } from "react-router";
import { LookupForm } from "../components/LookupForm";

const FEATURES = [
  { icon: Target, title: "One thing to work on", text: "A focus goal picked from what actually decides your wins and losses." },
  { icon: Activity, title: "Lane and game curves", text: "Gold, XP and CS against your lane opponent, minute by minute." },
  { icon: Swords, title: "Your champion pool", text: "Which picks are your comfort picks and which need practice." },
];

export function Home() {
  // Links shared from the old site look like /?server=na1&id=Name-TAG; send them to the player page.
  const [params] = useSearchParams();
  const server = params.get("server")?.trim().toLowerCase();
  const id = params.get("id")?.trim();
  if (server && id) {
    return <Navigate to={`/p/${encodeURIComponent(server)}/${encodeURIComponent(id)}`} replace />;
  }

  return (
    <div className="mx-auto max-w-3xl py-10 sm:py-20">
      <h1 className="text-center text-3xl font-bold tracking-tight sm:text-5xl">
        Coaching from <span className="text-gold-soft">your own</span> games
      </h1>
      <p className="mx-auto mt-4 max-w-xl text-center text-muted">
        Enter your Riot ID. We download your recent Summoner's Rift games and show what wins you games and what to work
        on next.
      </p>
      <div className="mt-8 rounded-2xl border border-border bg-surface p-4 sm:p-6">
        <LookupForm />
      </div>
      <div className="mt-12 grid gap-4 sm:grid-cols-3">
        {FEATURES.map(({ icon: Icon, title, text }) => (
          <div key={title} className="rounded-xl border border-border bg-surface p-4">
            <Icon className="size-5 text-gold" aria-hidden />
            <div className="mt-3 font-medium">{title}</div>
            <p className="mt-1 text-sm text-muted">{text}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
