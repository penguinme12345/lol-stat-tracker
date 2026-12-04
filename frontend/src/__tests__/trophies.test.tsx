import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { AchievementGrid } from "../components/Achievements";
import type { Achievement, Achievements, Coaching, Matchup, Wheel } from "../lib/api";
import { nextMoves } from "../pages/Overview";

afterEach(cleanup);

const badge = (key: string, earned: boolean, extra: Partial<Achievement> = {}): Achievement => ({
  key,
  name: key.toUpperCase(),
  text: `do ${key}`,
  category: "combat",
  difficulty: "rare",
  difficulty_measured: true,
  game_rate: 0.1,
  players_rate: 0.2,
  earned,
  count: earned ? 1 : 0,
  first_match_id: null,
  first_end_ms: null,
  last_end_ms: earned ? Date.now() : null,
  ...extra,
});

const data = (items: Achievement[]): Achievements => ({
  achievements: items,
  earned: items.filter((a) => a.earned).length,
  total: items.length,
  site_games: 5000,
  tracked_players: 40,
  measured: true,
  min_games_for_rarity: 300,
});

describe("achievement wall", () => {
  it("shows rarity from the site's games and filters to unlocked", () => {
    render(<AchievementGrid data={data([badge("penta", true, { difficulty: "mythic", game_rate: 0.002 }), badge("triple", false)])} />);
    expect(screen.getByText("/ 2 unlocked", { exact: false })).toBeTruthy();
    expect(screen.getByText("0.2% of games · 20% of players")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "earned" }));
    expect(screen.queryByText("TRIPLE")).toBeNull();
    fireEvent.click(screen.getByText("PENTA"));
    expect(screen.getByRole("tooltip").textContent).toContain("Measured on this site");
  });
});

describe("next moves", () => {
  const coaching = {
    focus: { headline: "Get your deaths down to 4", tip: "Ward before you push. Then back off." },
    next_up: [{ headline: "Buy more control wards", tip: "One every back." }],
  } as unknown as Coaching;
  const wheel = {
    axes: [{ key: "vision", label: "Vision", score: 20 }],
    class: { weakest: "vision", fix: "Buy a control ward every back." },
  } as unknown as Wheel;
  const nemesis = { opponent: "Zed", games: 5, wins: 1, win_rate: 0.2 } as Matchup;

  it("leads with the coaching focus, then the weak spot, then the nemesis", () => {
    const moves = nextMoves(coaching, wheel, [nemesis]);
    expect(moves.map((m) => m.kicker)).toEqual(["biggest win", "weak spot: vision", "nemesis"]);
    expect(moves[0].detail).toBe("Ward before you push.");
    expect(moves[2].detail).toBe("You're 1–4 against them.");
  });

  it("fills in with the next habit when there's no nemesis", () => {
    expect(nextMoves(coaching, wheel, []).at(-1)?.title).toBe("Buy more control wards");
  });
});
