/** Stored messages of a consultation, in the shape the chat thread renders. */
export function toThreadMessages(detail) {
  return (detail?.messages || [])
    .filter((m) => (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
    .map((m) => ({ role: m.role, content: m.content }));
}
