export const PENDING_NOTE = "_Still preparing the answer… it will appear here when it's ready._";

/** Stored messages of a consultation, in the shape the chat thread renders.
 *  A question still being answered is shown with a placeholder reply. */
export function toThreadMessages(detail) {
  const out = (detail?.messages || [])
    .filter((m) => (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
    .map((m) => ({ role: m.role, content: m.content }));
  if (detail?.pending && detail.pending_message) {
    out.push({ role: "user", content: detail.pending_message }, { role: "assistant", content: PENDING_NOTE });
  }
  return out;
}
