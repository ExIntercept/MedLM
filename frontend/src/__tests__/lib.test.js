import { describe, expect, it } from "vitest";
import { tabsFor } from "../lib/roles";
import { EMPTY_PROFILE, normalizeProfile } from "../lib/profile";

describe("roles", () => {
  it("shows patients no clinician or admin tabs", () => {
    const keys = tabsFor("patient").map((t) => t.key);
    expect(keys).not.toContain("security");
    expect(keys).not.toContain("evidence");
  });
  it("treats an unknown role as a patient", () => {
    expect(tabsFor(undefined)).toEqual(tabsFor("patient"));
  });
  it("gives admins the admin console", () => {
    expect(tabsFor("admin").map((t) => t.key)).toContain("security");
  });
});

describe("profile", () => {
  it("fills every field so inputs stay controlled", () => {
    const p = normalizeProfile({ age: "34", allergies: null });
    expect(Object.keys(p).sort()).toEqual(Object.keys(EMPTY_PROFILE).sort());
    expect(p.age).toBe("34");
    expect(p.allergies).toBe("");
  });
});
