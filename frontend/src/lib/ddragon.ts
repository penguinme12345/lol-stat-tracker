import { useQuery } from "@tanstack/react-query";

// Riot's Data Dragon CDN for champion and item art.
const DDRAGON = "https://ddragon.leagueoflegends.com";
const FALLBACK_VERSION = "15.24.1";

export function useDDragonVersion(): string {
  const { data } = useQuery({
    queryKey: ["ddragon-version"],
    queryFn: async () => {
      const res = await fetch(`${DDRAGON}/api/versions.json`);
      const versions = (await res.json()) as string[];
      return versions[0] ?? FALLBACK_VERSION;
    },
    staleTime: 24 * 60 * 60 * 1000,
    retry: 1,
  });
  return data ?? FALLBACK_VERSION;
}

// Match-v5 championName values that differ from Data Dragon ids.
const CHAMPION_ID_FIXES: Record<string, string> = { FiddleSticks: "Fiddlesticks" };

export const championIcon = (version: string, champion: string) =>
  `${DDRAGON}/cdn/${version}/img/champion/${CHAMPION_ID_FIXES[champion] ?? champion}.png`;

export const itemIcon = (version: string, itemId: number) => `${DDRAGON}/cdn/${version}/img/item/${itemId}.png`;

const championId = (champion: string) => CHAMPION_ID_FIXES[champion] ?? champion;

/** Full splash art (wide, 1215x717). Not versioned on Data Dragon. */
export const championSplash = (champion: string, skin = 0) =>
  `${DDRAGON}/cdn/img/champion/splash/${championId(champion)}_${skin}.jpg`;

/** Loading-screen portrait (308x560). */
export const championLoading = (champion: string, skin = 0) =>
  `${DDRAGON}/cdn/img/champion/loading/${championId(champion)}_${skin}.jpg`;
