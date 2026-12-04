import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { GameTags, PlaystyleWheel } from "../components/Playstyle";
import type { Matchup, WheelAxis } from "../lib/api";
import { verdict } from "../pages/Matchups";

afterEach(cleanup);

const m = (games: number, win_rate: number) => ({ games, win_rate }) as Matchup;

describe("matchup verdicts", () => {
  it("needs 3 games before calling a matchup", () => {
    expect(verdict(m(2, 1)).label).toBe("Scouting");
    expect(verdict(m(3, 0.67)).label).toBe("Prey");
    expect(verdict(m(4, 0.25)).label).toBe("Nemesis");
    expect(verdict(m(5, 0.5)).label).toBe("Rival");
  });
});

describe("playstyle", () => {
  it("labels every axis with its grade, or no data", () => {
    const axes: WheelAxis[] = [
      { key: "combat", label: "Firepower", blurb: "", score: 90, grade: "S", stats: [] },
      { key: "vision", label: "Vision", blurb: "", score: 40, grade: "C", stats: [] },
      { key: "aggression", label: "Aggression", blurb: "", score: null, grade: null, stats: [] },
    ];
    render(<PlaystyleWheel axes={axes} />);
    expect(screen.getByText("S · 90")).toBeTruthy();
    expect(screen.getByText("no data")).toBeTruthy();
  });

  it("explains a tag when tapped", () => {
    render(<GameTags tags={[{ label: "Untouchable", tone: "good", rule: "No deaths", value: "9/0/7" }]} />);
    expect(screen.queryByRole("tooltip")).toBeNull();
    fireEvent.click(screen.getByText("Untouchable"));
    const tip = screen.getByRole("tooltip");
    expect(tip.textContent).toContain("Given when: No deaths.");
    expect(tip.textContent).toContain("9/0/7");
  });
});
