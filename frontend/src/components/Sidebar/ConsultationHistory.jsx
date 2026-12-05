import { useState } from "react";
import { Trash2 } from "lucide-react";
import { cn } from "../../lib/cn";

export function relativeTime(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const mins = Math.round((Date.now() - date.getTime()) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  const hours = Math.round(mins / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.round(hours / 24);
  if (days < 7) return `${days} d ago`;
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export default function ConsultationHistory({ sessions, activeSessionId, onSelect, onDelete }) {
  // Two-step delete inside the row: no browser dialog, and nothing is lost to a stray click.
  const [confirming, setConfirming] = useState(null);
  return (
    <section className="rounded-xl border border-slate-border bg-surface p-2">
      <h2 className="px-2 pb-1 pt-2 text-sm font-semibold text-clinical-ink">Recent</h2>
      <div className="max-h-[45vh] space-y-0.5 overflow-y-auto">
        {sessions.length === 0 && <p className="px-2 py-2 text-xs text-clinical-muted">No consultations yet.</p>}
        {sessions.map((session) => (
          <div
            key={session.id}
            className={cn(
              "group flex items-start gap-1 rounded-lg transition",
              session.id === activeSessionId ? "bg-clinical-teal-tint" : "hover:bg-slate-bg"
            )}
          >
            <button
              type="button"
              onClick={() => onSelect(session.id)}
              className="block min-w-0 flex-1 px-2.5 py-2 text-left"
            >
              <div
                className={cn(
                  "truncate text-sm",
                  session.id === activeSessionId ? "font-medium text-clinical-teal-dark" : "text-clinical-ink"
                )}
              >
                {session.subject || `Consultation #${session.id}`}
              </div>
              <div className="text-[11px] text-clinical-muted">{relativeTime(session.date)}</div>
            </button>
            {onDelete &&
              (confirming === session.id ? (
                <div className="flex shrink-0 items-center gap-1 py-2 pr-2 text-[11px]">
                  <button
                    type="button"
                    onClick={() => {
                      setConfirming(null);
                      onDelete(session.id);
                    }}
                    className="rounded bg-red-600 px-1.5 py-0.5 font-medium text-white"
                  >
                    Delete
                  </button>
                  <button type="button" onClick={() => setConfirming(null)} className="px-1 text-clinical-muted">
                    Keep
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  aria-label={`Delete ${session.subject || `consultation ${session.id}`}`}
                  title="Delete this consultation"
                  onClick={() => setConfirming(session.id)}
                  className="shrink-0 p-2 text-clinical-muted opacity-0 transition hover:text-red-600 focus:opacity-100 group-hover:opacity-100"
                >
                  <Trash2 size={14} />
                </button>
              ))}
          </div>
        ))}
      </div>
    </section>
  );
}
