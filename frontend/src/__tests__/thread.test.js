import { describe, expect, it } from "vitest";
import { toThreadMessages } from "../lib/thread";

describe("reopening a consultation", () => {
  it("restores its messages in order", () => {
    const detail = {
      messages: [
        { role: "user", content: "I have a headache", created_at: "t1" },
        { role: "assistant", content: "How long has it lasted?", created_at: "t2" },
      ],
    };
    expect(toThreadMessages(detail)).toEqual([
      { role: "user", content: "I have a headache" },
      { role: "assistant", content: "How long has it lasted?" },
    ]);
  });

  it("copes with an empty or missing consultation", () => {
    expect(toThreadMessages({ messages: [] })).toEqual([]);
    expect(toThreadMessages(null)).toEqual([]);
  });
});

describe("a consultation still being answered", () => {
  it("shows the question with a placeholder reply", () => {
    const out = toThreadMessages({ messages: [], pending: true, pending_message: "Is my rash serious?" });
    expect(out[0]).toEqual({ role: "user", content: "Is my rash serious?" });
    expect(out[1].role).toBe("assistant");
    expect(out[1].content).toMatch(/Still preparing/);
  });
});
