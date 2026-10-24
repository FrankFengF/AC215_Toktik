// Screen 3: past generations saved in this browser. Click one to reopen its result.
import { capitalize } from "../format";
import type { HistoryEntry } from "../history";

interface Props {
  entries: HistoryEntry[];
  onOpen: (entry: HistoryEntry) => void;
  onClear: () => void;
  onNew: () => void;
}

const fmtDate = (iso: string) =>
  new Date(iso).toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

export default function HistoryView({ entries, onOpen, onClear, onNew }: Props) {
  return (
    <main className="brief-main">
      <section className="brief-section">
        <div className="history-head">
          <div className="field">
            <div className="eyebrow">03 / HISTORY</div>
            <h1>History</h1>
            <div className="muted small">Saved in this browser only · last 20 generations</div>
          </div>
          {entries.length > 0 && <button className="btn" onClick={onClear}>Clear history</button>}
        </div>

        {entries.length === 0 ? (
          <div className="card state">
            <span>No scripts yet.</span>
            <button className="btn" onClick={onNew}>New script</button>
          </div>
        ) : (
          <div className="card history-list">
            {entries.map((e) => {
              const best = e.response.variants[0];
              const b = e.brief;
              return (
                <button key={e.id} className="history-row" onClick={() => onOpen(e)}>
                  <span className="history-main">
                    <span className="history-product">
                      {b.product}
                      {e.sample && <span className="tag sample">sample</span>}
                    </span>
                    <span className="muted small">
                      {[b.target_audience, b.tone === "custom" ? b.tone_custom : capitalize(b.tone),
                        `${b.length_s}s`, `for ${b.optimize_for}`].filter(Boolean).join(" · ")}
                    </span>
                  </span>
                  <span className="history-hook">“{best.script.hook.text}”</span>
                  <span className="history-meta mono">
                    <span>{best.score ? `best ${best.score.score.toFixed(2)}` : "unscored"}</span>
                    <span>{e.response.model}</span>
                    <span>{fmtDate(e.created_at)}</span>
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </section>
    </main>
  );
}
