import { describe, expect, it } from "vitest";
import { duration, featureLabel, fromSlug, kda, pct, roleLabel, signed, statValue, toSlug } from "../lib/format";

describe("format helpers", () => {
  it("round-trips Riot IDs through URL slugs, including names with dashes", () => {
    expect(toSlug("Faker", "KR1")).toBe("Faker-KR1");
    expect(fromSlug("Some-Name-EUW")).toBe("Some-Name#EUW");
  });

  it("formats numbers for display", () => {
    expect(pct(0.583)).toBe("58%");
    expect(pct(null)).toBe("–");
    expect(signed(120)).toBe("+120");
    expect(signed(-45.4)).toBe("-45");
    expect(kda(3, 0, 4)).toBe("Perfect");
    expect(kda(3, 2, 4)).toBe("3.50");
    expect(duration(31.5)).toBe("31:30");
  });

  it("labels roles and model features in plain language", () => {
    expect(roleLabel("UTILITY")).toBe("Support");
    expect(featureLabel("gold_diff_10")).toBe("Gold diff @10");
    expect(featureLabel("num__vision_score")).toBe("Vision score");
  });
});

describe("ranks", () => {
  it("formats ordinals and ranks", async () => {
    const { ordinal, rankLabel } = await import("../lib/format");
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 73, 100].map(ordinal)).toEqual([
      "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "73rd", "100th",
    ]);
    expect(rankLabel({ tier: "GOLD", division: "II", lp: 41 })).toBe("Gold II · 41 LP");
    expect(rankLabel({ tier: "MASTER", division: null, lp: 120 })).toBe("Master · 120 LP");
  });
});

describe("statValue", () => {
  it("formats like the coaching text", () => {
    expect(statValue(0.634, "pct")).toBe("63%");
    expect(statValue(2.25, "dec")).toBe("2.3");
    expect(statValue(-120, "signed")).toBe("-120");
    expect(statValue(null, "int")).toBe("–");
  });
});
