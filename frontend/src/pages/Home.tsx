import { useState } from "react";
import { Navigate, useSearchParams } from "react-router";
import { Contours } from "../components/Contours";
import { LookupForm } from "../components/LookupForm";
import { championLoading, championSplash } from "../lib/ddragon";

const FEATURES = [
  { title: "One thing to work on", text: "A focus goal picked from what actually decides your wins and losses." },
  { title: "How your deaths happen", text: "Caught alone, overextended, thrown leads: which ones cost you games." },
  { title: "Lane and game curves", text: "Gold, XP and CS against your lane opponent, minute by minute." },
  { title: "Your champion pool", text: "Which picks are your comfort picks and which need practice." },
];

// Loading-screen art shown beside the search, one picked per visit.
const FEATURED = [
  { id: "Ahri", name: "Ahri" },
  { id: "Jhin", name: "Jhin" },
  { id: "Thresh", name: "Thresh" },
  { id: "Kindred", name: "Kindred" },
  { id: "Viktor", name: "Viktor" },
  { id: "Senna", name: "Senna" },
];

export function Home() {
  const [featured] = useState(() => FEATURED[Math.floor(Math.random() * FEATURED.length)]);
  const [artFailed, setArtFailed] = useState(false);

  // Links shared from the old site look like /?server=na1&id=Name-TAG; send them to the player page.
  const [params] = useSearchParams();
  const server = params.get("server")?.trim().toLowerCase();
  const id = params.get("id")?.trim();
  if (server && id) {
    return <Navigate to={`/p/${encodeURIComponent(server)}/${encodeURIComponent(id)}`} replace />;
  }

  return (
    <div className="relative isolate">
      <Contours className="pointer-events-none absolute -top-8 left-1/2 -z-10 h-[620px] w-screen -translate-x-1/2 text-border opacity-70" />
      <section className="grid items-center gap-10 py-6 sm:py-14 lg:grid-cols-[1fr_300px] lg:gap-16">
        <div>
          <div className="font-mono text-xs text-muted">
            <span className="text-faint">00</span>&nbsp;&nbsp;look up a riot id
          </div>
          <h1 className="mt-5 max-w-2xl text-4xl leading-[1.05] font-medium tracking-tight sm:text-6xl">
            Coaching from your own games.
          </h1>
          <p className="mt-5 max-w-lg text-muted">
            We download your recent Summoner's Rift games and show what wins you games, what loses them, and the one
            habit worth fixing next.
          </p>
          <div className="mt-8 max-w-2xl">
            <LookupForm />
          </div>
          <p className="mt-3 font-mono text-[11px] text-faint">free · no sign-in · ranked, draft, blind, quickplay and swiftplay</p>
        </div>
        {!artFailed && (
          <figure>
            <div className="overflow-hidden rounded-sm border border-border">
              <picture>
                <source media="(min-width: 1024px)" srcSet={championLoading(featured.id)} />
                <img
                src={championSplash(featured.id)}
                alt={featured.name}
                width={308}
                height={560}
                onError={() => setArtFailed(true)}
                className="aspect-[16/10] w-full object-cover object-[50%_20%] lg:scale-[1.04] saturate-[.8] lg:aspect-[308/460] lg:object-top"
                />
              </picture>
            </div>
            <figcaption className="mt-2 flex justify-between font-mono text-[11px] text-faint">
              <span>{featured.name.toLowerCase()}</span>
              <span>© riot games</span>
            </figcaption>
          </figure>
        )}
      </section>

      <ol className="mt-6 grid border-t border-border sm:mt-10 sm:grid-cols-2 lg:grid-cols-4">
        {FEATURES.map(({ title, text }, i) => (
          <li key={title} className="border-b border-border py-5 sm:pr-6 lg:border-b-0">
            <div className="font-mono text-xs text-faint">{String(i + 1).padStart(2, "0")}</div>
            <div className="mt-2 font-medium">{title}</div>
            <p className="mt-1 text-sm text-muted">{text}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}
