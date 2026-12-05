import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { deleteAccount, deleteConversation, getMe, login } from "../lib/api";

function reply(status, body = {}) {
  return Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));
}

describe("api client", () => {
  let fetchMock;
  beforeEach(() => {
    fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("sends the session cookie and never stores a token", async () => {
    fetchMock.mockReturnValueOnce(reply(200, { access_token: "secret-token" }));
    await login("ann", "correct horse battery");
    const [, opts] = fetchMock.mock.calls[0];
    expect(opts.credentials).toBe("include");
    expect(JSON.stringify(localStorage)).not.toContain("secret-token");
  });

  it("shows the server's reason when sign-in is throttled", async () => {
    fetchMock.mockReturnValueOnce(reply(429, { detail: "Too many failed sign-in attempts. Try again in 15 minute(s)." }));
    await expect(login("ann", "x")).rejects.toThrow(/Too many failed sign-in attempts/);
  });

  it("announces an expired session so the app can return to sign-in", async () => {
    const seen = vi.fn();
    window.addEventListener("auth:unauthorized", seen);
    fetchMock.mockReturnValueOnce(reply(401, { detail: "expired" }));
    await expect(getMe()).rejects.toThrow();
    expect(seen).toHaveBeenCalledTimes(1);
    window.removeEventListener("auth:unauthorized", seen);
  });

  it("deletes a consultation and the account with DELETE requests", async () => {
    fetchMock.mockReturnValue(Promise.resolve(new Response(null, { status: 204 })));
    await deleteConversation(7);
    await deleteAccount();
    expect(fetchMock.mock.calls.map(([url, o]) => [url, o.method])).toEqual([
      ["/api/conversations/7", "DELETE"],
      ["/api/account", "DELETE"],
    ]);
  });

  it("surfaces a refused delete", async () => {
    fetchMock.mockReturnValueOnce(reply(409, { detail: "Wait for the current answer to finish first." }));
    await expect(deleteConversation(7)).rejects.toThrow(/Wait for the current answer/);
  });
});
