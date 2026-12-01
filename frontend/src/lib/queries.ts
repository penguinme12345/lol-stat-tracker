import { useQuery } from "@tanstack/react-query";
import { ApiError, api } from "./api";

// All per-player data lives under ["p", puuid, ...] so a finished sync can invalidate it in one go.

export const useReport = (puuid: string) =>
  useQuery({
    queryKey: ["p", puuid, "report"],
    queryFn: async () => {
      try {
        return await api.report(puuid);
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) return null;
        throw err;
      }
    },
  });

export const useMatches = (puuid: string, limit = 20) =>
  useQuery({ queryKey: ["p", puuid, "matches", limit], queryFn: async () => (await api.matches(puuid, limit)).matches });

export const useChampions = (puuid: string) =>
  useQuery({ queryKey: ["p", puuid, "champions"], queryFn: async () => (await api.champions(puuid)).champions });

export const useMatchDetail = (puuid: string, matchId: string) =>
  useQuery({ queryKey: ["p", puuid, "match", matchId], queryFn: () => api.match(puuid, matchId) });
