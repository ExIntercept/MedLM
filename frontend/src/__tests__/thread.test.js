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
