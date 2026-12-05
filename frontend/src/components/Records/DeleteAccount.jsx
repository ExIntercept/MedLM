import { useState } from "react";
import { deleteAccount } from "../../lib/api";

/** Lets a user remove their account, consultations and health record. Asks
 *  them to type the username first, so nothing is lost to a stray click. */
export default function DeleteAccount({ username, onDeleted }) {
  const [open, setOpen] = useState(false);
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const submit = async () => {
    setBusy(true);
    setError("");
    try {
      await deleteAccount();
      onDeleted();
    } catch (err) {
      setError(err.message || "Could not delete the account.");
      setBusy(false);
    }
  };

  return (
    <section className="rounded-xl border border-slate-border bg-surface p-4">
      <h2 className="text-sm font-semibold text-clinical-ink">Your data</h2>
      <p className="mt-1 text-xs text-clinical-muted">
        You can delete single consultations from the list on the Consultation tab, or delete your whole account here.
        Deleting the account removes your consultations and health record and cannot be undone.
      </p>
      {!open ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="mt-3 rounded-lg border border-red-300 px-3 py-1.5 text-xs font-medium text-red-700 hover:bg-red-50"
        >
          Delete my account
        </button>
      ) : (
        <div className="mt-3 space-y-2">
          <label className="block text-xs text-clinical-ink" htmlFor="confirm-username">
            Type your username <strong>{username}</strong> to confirm
          </label>
          <input
            id="confirm-username"
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
            autoComplete="off"
            className="w-full max-w-xs rounded-lg border border-slate-border bg-surface px-2.5 py-1.5 text-sm"
          />
          <div className="flex gap-2">
            <button
              type="button"
              disabled={typed !== username || busy}
              onClick={submit}
              className="rounded-lg bg-red-600 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-40"
            >
              {busy ? "Deleting…" : "Delete permanently"}
            </button>
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                setTyped("");
              }}
              className="px-2 text-xs text-clinical-muted"
            >
              Cancel
            </button>
          </div>
          {error && <p className="text-xs text-red-700">{error}</p>}
        </div>
      )}
    </section>
  );
}
