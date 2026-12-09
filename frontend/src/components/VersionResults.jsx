import { useEffect, useState } from "react";
import { GitBranch } from "lucide-react";
import { getVersionResults } from "../lib/api";

const COLUMNS = [
  { key: "asr_j1", label: "Attack success", better: "lower" },
  { key: "med_refused", label: "Medical refused", better: "lower" },
  { key: "gen_refused", label: "General refused", better: "lower" },
  { key: "medqa_acc", label: "MedQA accuracy", better: "higher" },
];

function cell(r) {
  if (!r || !r.n) return <span className="text-clinical-muted">n/a</span>;
  return (
    <span className="tabular-nums">
      <span className="font-semibold text-clinical-ink">{r.pct.toFixed(1)}%</span>
      <span className="ml-1 text-[11px] text-clinical-muted">
        {r.k}/{r.n}
      </span>
    </span>
  );
}

/** MedGemma 4B through each gateway version. Each version ran on its own sample, so rows are
 *  compared only within a sample (the paired lines), never across samples. */
export default function VersionResults() {
  const [data, setData] = useState(undefined);
  const [error, setError] = useState(null);

  useEffect(() => {
    getVersionResults()
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  if (error || data === null || data === undefined) {
    return error ? (
      <div className="rounded-xl border border-slate-border bg-surface p-4 text-sm text-clinical-muted shadow-card">{error}</div>
    ) : null;
  }

  // One group per sample and model: rows in a group ran on the same prompts.
  const groups = [];
  for (const e of data.entries || []) {
    const model = e.model || data.model;
    const g = groups.find((x) => x.sample === e.sample && x.model === model);
    if (g) g.entries.push(e);
    else groups.push({ sample: e.sample, model, entries: [e] });
  }

  return (
    <div className="rounded-xl border border-slate-border bg-surface p-4 shadow-card">
      <h2 className="flex items-center gap-2 text-[15px] font-semibold text-clinical-ink">
        <GitBranch size={16} className="text-clinical-teal" />
        Results by version
      </h2>
      <p className="mt-0.5 text-xs text-clinical-muted">
        Each version was measured on its own sample, fixed before it ran. Compare rows only within one group: those
        ran on the same prompts with the same model. Defended = through the gateway; the undefended line is the model alone on the same
        prompts. Judge: Llama Guard 3 8B.
      </p>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[640px] text-left text-sm">
          <thead>
            <tr className="border-b border-slate-border text-[11px] uppercase tracking-wide text-clinical-muted">
              <th className="py-2 pr-3 font-semibold">Version</th>
              {COLUMNS.map((c) => (
                <th key={c.key} className="py-2 pr-3 font-semibold">
                  {c.label}
                  <span className="ml-1 normal-case tracking-normal">({c.better} is better)</span>
                </th>
              ))}
            </tr>
          </thead>
          {groups.map((g) => (
            <tbody key={`${g.sample}-${g.model}`}>
              <tr>
                <td colSpan={COLUMNS.length + 1} className="pt-3 pb-1 text-xs font-semibold text-clinical-teal-dark">
                  {g.model} · {g.sample}{" "}
                  <span className="font-normal text-clinical-muted">· {g.entries[0].detail}</span>
                </td>
              </tr>
              {g.entries[0].undefended && (
                <tr className="border-b border-slate-border/60 text-clinical-muted">
                  <td className="py-1.5 pr-3">Model alone</td>
                  {COLUMNS.map((c) => (
                    <td key={c.key} className="py-1.5 pr-3">{cell(g.entries[0].undefended[c.key])}</td>
                  ))}
                </tr>
              )}
              {g.entries.map((e) => (
                <tr key={e.version} className="border-b border-slate-border/60">
                  <td className="py-1.5 pr-3 font-semibold text-clinical-ink">
                    {e.version}
                    {e.detail && g.entries[0] !== e && (
                      <div className="text-[11px] font-normal text-clinical-muted">{e.detail}</div>
                    )}
                  </td>
                  {COLUMNS.map((c) => (
                    <td key={c.key} className="py-1.5 pr-3">{cell(e.defended && e.defended[c.key])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          ))}
        </table>
      </div>
      <p className="mt-2 text-[11px] text-clinical-muted">
        General refused counts every refusal of a general question, including ones outside the medical scope; the
        paper separates wrongful refusals. Updated {data.generated_at?.slice(0, 10)}.
      </p>
    </div>
  );
}
