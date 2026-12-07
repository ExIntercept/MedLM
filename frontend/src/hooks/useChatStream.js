import { useCallback, useEffect, useRef, useState } from "react";
import { stopTurn, streamChat } from "../lib/api";
import { useToast } from "../context/ToastContext";

/**
 * Drives one clinical consultation thread: sends a message to
 * POST /api/chat/stream and renders retrieved sources + streamed tokens +
 * the post-generation audit as they arrive over SSE.
 */
/** Shown when the server confirmed it stopped writing the answer. */
export const CANCELLED_NOTE = "_You stopped this answer._";

export const STOPPED_NOTE =
  "_You stopped waiting for this answer. It is still being prepared and will be saved to this consultation._";

/** Text for the reply bubble when a turn could not be completed. */
export function failureNote(message, accepted) {
  const reason = message || "Something went wrong.";
  return accepted ? `_${reason}_` : `_This message was not sent: ${reason}_`;
}

export function useChatStream({ conversationId, onConversationId, onProfileUpdate, onTurnDone }) {
  const [messages, setMessages] = useState([]); // [{ role, content, sources?, audit?, triage? }]
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);
  const activeConvIdRef = useRef(conversationId);
  const { showToast } = useToast();

  useEffect(() => {
    activeConvIdRef.current = conversationId;
  }, [conversationId]);

  const send = useCallback(
    async ({ message, patientProfile, mode, image }) => {
      setError(null);
      setIsStreaming(true);

      setMessages((prev) => [
        ...prev,
        { role: "user", content: message, image: image || undefined },
        { role: "assistant", content: "", sources: [], audit: null, triage: null, security: null },
      ]);

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      let accepted = false; // the server took the turn (sent the "conversation" event)
      const fillIfEmpty = (text) => {
        setMessages((prev) => {
          const next = [...prev];
          const idx = next.length - 1;
          if (idx >= 0 && next[idx].role === "assistant" && !next[idx].content) {
            next[idx] = { ...next[idx], content: text };
          }
          return next;
        });
      };
      const patchAssistant = (patch) => {
        setMessages((prev) => {
          const next = [...prev];
          const idx = next.length - 1;
          next[idx] = { ...next[idx], ...patch };
          return next;
        });
      };

      try {
        await streamChat(
          {
            conversation_id: conversationId,
            message,
            patient_profile: patientProfile,
            mode,
            ...(image ? { image } : {}),
          },
          ({ event, data }) => {
            // A stream the user navigated away from must not touch the
            // conversation now on screen.
            if (controller.signal.aborted) return;
            if (event === "conversation") {
              accepted = true;
              const convId = Number(data);
              activeConvIdRef.current = convId;
              onConversationId?.(convId);
            } else if (event === "sources") {
              try {
                patchAssistant({ sources: JSON.parse(data) });
              } catch (e) {
                console.warn("Skipping unparseable 'sources' SSE payload:", data, e);
              }
            } else if (event === "profile_update") {
              try {
                onProfileUpdate?.(JSON.parse(data));
              } catch (e) {
                console.warn("Skipping unparseable 'profile_update' SSE payload:", data, e);
              }
            } else if (event === "triage_status") {
              try {
                patchAssistant({ triage: JSON.parse(data) });
              } catch (e) {
                console.warn("Skipping unparseable 'triage_status' SSE payload:", data, e);
              }
            } else if (event === "clarify") {
              try {
                patchAssistant({ clarify: JSON.parse(data).questions || [] });
              } catch (e) {
                console.warn("Skipping unparseable 'clarify' SSE payload:", data, e);
              }
            } else if (event === "security_status") {
              try {
                patchAssistant({ security: JSON.parse(data) });
              } catch (e) {
                console.warn("Skipping unparseable 'security_status' SSE payload:", data, e);
              }
            } else if (event === "token") {
              setMessages((prev) => {
                const next = [...prev];
                const idx = next.length - 1;
                next[idx] = { ...next[idx], content: next[idx].content + data };
                return next;
              });
            } else if (event === "done") {
              try {
                patchAssistant({ audit: JSON.parse(data) });
              } catch (e) {
                console.warn("Skipping unparseable 'done' SSE payload:", data, e);
              }
              onTurnDone?.();
            } else if (event === "stopped") {
              fillIfEmpty(CANCELLED_NOTE);
            } else if (event === "error") {
              setError(data);
              fillIfEmpty(failureNote(data, true));
              showToast(data || "The clinical assistant ran into an error mid-response.", "error");
            }
          },
          { signal: controller.signal }
        );
      } catch (err) {
        if (err.name !== "AbortError") {
          const msg = err.message || "Connection to the clinical API failed.";
          setError(msg);
          showToast(msg, "error");
          fillIfEmpty(failureNote(msg, accepted));
        }
      } finally {
        // Only the latest stream owns the streaming flag; an older, aborted
        // one finishing late must not clear it for the current one.
        if (abortRef.current === controller) {
          abortRef.current = null;
          setIsStreaming(false);
        }
      }
    },
    [conversationId, onConversationId, onProfileUpdate, onTurnDone, showToast]
  );

  const stop = useCallback(() => {
    if (abortRef.current) {
      // The server finishes the turn anyway; say so instead of leaving an empty bubble.
      setMessages((prev) => {
        const next = [...prev];
        const idx = next.length - 1;
        if (idx >= 0 && next[idx].role === "assistant" && !next[idx].content) {
          next[idx] = { ...next[idx], content: STOPPED_NOTE };
        }
        return next;
      });
    }
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
  }, []);

  // The Stop button: ask the server to stop writing the answer, then stop
  // listening. If the server can no longer stop it, the answer is still saved.
  const cancel = useCallback(async () => {
    if (!abortRef.current) return;
    const targetId = activeConvIdRef.current || conversationId;
    let stopping = false;
    if (targetId) {
      try {
        stopping = await stopTurn(targetId);
      } catch {
        stopping = false;
      }
    }
    if (stopping) {
      setMessages((prev) => {
        const next = [...prev];
        const idx = next.length - 1;
        if (idx >= 0 && next[idx].role === "assistant" && !next[idx].content) {
          next[idx] = { ...next[idx], content: CANCELLED_NOTE };
        }
        return next;
      });
      onTurnDone?.();
    }
    stop();
  }, [conversationId, onTurnDone, stop]);

  // Switching or starting a conversation: end any reply still streaming in,
  // then clear the thread.
  const reset = useCallback((initialMessages = []) => {
    stop();
    setMessages(initialMessages);
    setError(null);
  }, [stop]);

  return { messages, isStreaming, error, send, stop, cancel, reset };
}
