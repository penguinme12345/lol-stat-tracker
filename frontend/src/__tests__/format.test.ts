import { describe, expect, it } from "vitest";
import { duration, featureLabel, fromSlug, kda, pct, roleLabel, signed, toSlug } from "../lib/format";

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
