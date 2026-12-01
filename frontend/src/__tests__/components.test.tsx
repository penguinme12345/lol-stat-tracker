import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LookupForm } from "../components/LookupForm";
import { MatchList } from "../components/MatchList";
import type { MatchRow } from "../lib/api";

afterEach(cleanup);

function wrap(ui: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(["15.24.1"]))));
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

const row = (over: Partial<MatchRow>): MatchRow => ({
  match_id: "NA1_1",
  timestamp: Date.now(),
  queue_id: 420,
  duration_min: 30,
  champion: "Ahri",
  role: "MIDDLE",
  win: 1,
  kills: 5,
  deaths: 2,
  assists: 7,
  kda: 6,
  cs_per_min: 7.2,
  gold_per_min: 400,
  damage_per_min: 800,
  vision_score: 20,
  vision_per_min: 0.7,
  kill_participation: 0.5,
  gold_diff_10: 250,
  cs_diff_10: 5,
  xp_diff_10: 100,
  gold_diff_15: 400,
  deaths_before_15: 0,
  ...over,
});

describe("LookupForm", () => {
  it("asks for a tag instead of calling the API when the Riot ID has no #", () => {
    wrap(<LookupForm />);
    fireEvent.change(screen.getByLabelText("Riot ID"), { target: { value: "Faker" } });
    fireEvent.click(screen.getByRole("button", { name: /analyze/i }));
    expect(screen.getByRole("alert").textContent).toMatch(/Name#TAG/);
  });
});

describe("MatchList", () => {
  it("shows result, queue, role and KDA for each game", () => {
    wrap(<MatchList matches={[row({}), row({ match_id: "NA1_2", win: 0, champion: "Zed", role: "TOP" })]} />);
    expect(screen.getByText("Victory")).toBeTruthy();
    expect(screen.getByText("Defeat")).toBeTruthy();
    expect(screen.getAllByText(/Ranked Solo/)).toHaveLength(2);
    expect(screen.getByText("Ranked Solo · Top")).toBeTruthy();
    expect(screen.getAllByText("+250 gold")).toHaveLength(2);
  });
});

describe("Home", () => {
  it("redirects old shared links to the player page", async () => {
    const { Home } = await import("../pages/Home");
    const { Routes, Route } = await import("react-router");
    const client = new QueryClient();
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={["/?server=NA1&id=Tester-NA1"]}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/p/:server/:riotId" element={<div>player page</div>} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(screen.getByText("player page")).toBeTruthy();
  });
});
