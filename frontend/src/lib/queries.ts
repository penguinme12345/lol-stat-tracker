import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router";
import { ApiError, api } from "./api";

// All per-player data lives under ["p", puuid, ...] so a finished sync can invalidate it in one go.

/** The game mode filter, kept in the URL (?mode=solo) so it survives tab changes, reloads and shared links. */
export function useMode(): [string, (mode: string) => void] {
  const [params, setParams] = useSearchParams();
  const mode = params.get("mode") || "all";
  const setMode = (next: string) =>
    setParams(
      (prev) => {
        const out = new URLSearchParams(prev);
        if (next === "all") out.delete("mode");
        else out.set("mode", next);
        return out;
      },
      { replace: true },
    );
  return [mode, setMode];
}

export const useReport = (puuid: string, mode = "all") =>
  useQuery({
    queryKey: ["p", puuid, "report", mode],
    enabled: !!puuid,
    queryFn: async () => {
      try {
        return await api.report(puuid, mode);
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) return null;
        throw err;
      }
    },
  });

export const useMatches = (puuid: string, limit = 20, mode = "all") =>
  useQuery({
    queryKey: ["p", puuid, "matches", limit, mode],
    placeholderData: keepPreviousData,
    queryFn: async () => (await api.matches(puuid, limit, mode)).matches,
  });

export const useChampions = (puuid: string, mode = "all") =>
  useQuery({
    queryKey: ["p", puuid, "champions", mode],
    placeholderData: keepPreviousData,
    queryFn: async () => (await api.champions(puuid, mode)).champions,
  });

export const useQueues = (puuid: string) =>
  useQuery({ queryKey: ["p", puuid, "queues"], enabled: !!puuid, queryFn: async () => (await api.queues(puuid)).queues });

export const useThrows = (puuid: string, mode = "all") =>
  useQuery({ queryKey: ["p", puuid, "throws", mode], queryFn: () => api.throws(puuid, mode) });

export const useMatchDetail = (puuid: string, matchId: string) =>
  useQuery({ queryKey: ["p", puuid, "match", matchId], queryFn: () => api.match(puuid, matchId) });

/** Asks for the AI write-up of the current report; the server stores it, so the report is refetched afterwards. */
export function useWriteup(puuid: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => api.writeup(puuid),
    onSuccess: () => client.invalidateQueries({ queryKey: ["p", puuid, "report"] }),
  });
}

export const useMatchups = (puuid: string, mode = "all", role = "") =>
  useQuery({
    queryKey: ["p", puuid, "matchups", mode, role],
    placeholderData: keepPreviousData,
    queryFn: () => api.matchups(puuid, mode, role),
  });

export const useLp = (puuid: string) => useQuery({ queryKey: ["p", puuid, "lp"], queryFn: () => api.lp(puuid) });

export const useAchievements = (puuid: string) =>
  useQuery({ queryKey: ["p", puuid, "achievements"], queryFn: () => api.achievements(puuid), enabled: !!puuid });
