export function Legal() {
  return (
    <article className="mx-auto max-w-2xl space-y-4 py-6 leading-relaxed">
      <h1 className="text-3xl font-medium tracking-tight">Privacy &amp; legal</h1>
      <h2 className="pt-4 font-mono text-xs lowercase text-muted">What we store</h2>
      <p className="text-muted">
        When you look up a Riot ID, we fetch that player's recent public match data from the Riot Games API and store it
        so we don't have to download it again. That includes the Riot ID, the account's PUUID (Riot's player
        identifier), match and timeline data, and statistics we calculate from them. We don't ask for or store passwords,
        emails or payment details.
      </p>
      <h2 className="pt-4 font-mono text-xs lowercase text-muted">Cookies and tracking</h2>
      <p className="text-muted">
        This site doesn't use cookies, ads or third-party trackers. Your browser remembers the last server you picked.
        Champion art, icons and item images load from Riot's Data Dragon CDN. Our hosting provider keeps standard server logs (such
        as IP addresses) for security and rate limiting.
      </p>
      <h2 className="pt-4 font-mono text-xs lowercase text-muted">Removing your data</h2>
      <p className="text-muted">To have a player's stored data deleted, contact the site owner through the project's GitHub repository.</p>
      <h2 className="pt-4 font-mono text-xs lowercase text-muted">Riot Games</h2>
      <p className="text-muted">
        LoL Coach Tracker isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone
        officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are
        trademarks or registered trademarks of Riot Games, Inc.
      </p>
    </article>
  );
}

export function NotFound() {
  return (
    <div className="py-20 text-center">
      <h1 className="text-3xl font-medium tracking-tight">Page not found</h1>
      <a href="/" className="mt-4 inline-block text-accent hover:underline">
        Back to search
      </a>
    </div>
  );
}
