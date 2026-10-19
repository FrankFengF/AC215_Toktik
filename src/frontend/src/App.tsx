// App shell: holds the brief, the API result and the history, and switches between screens.
import { useRef, useState } from "react";
import { generate } from "./api";
import BriefForm from "./components/BriefForm";
import HistoryView from "./components/HistoryView";
import ScriptView, { type Result } from "./components/ScriptView";
import { addToHistory, clearHistory, loadHistory, type HistoryEntry } from "./history";
import type { Brief } from "./types";

const EMPTY_BRIEF: Brief = {
  product: "",
  product_details: "",
  target_audience: "",
  tone: "playful",
  tone_custom: null,
  length_s: 30,
  optimize_for: "shares",
};

type View = "brief" | "script" | "history";

export default function App() {
  const [brief, setBrief] = useState<Brief>(EMPTY_BRIEF);
  const [view, setView] = useState<View>("brief");
  const [result, setResult] = useState<Result>({ status: "loading" });
  const [selectedId, setSelectedId] = useState("A");
  const [history, setHistory] = useState<HistoryEntry[]>(loadHistory);
  // Number of the newest request. A brief can be edited and resubmitted while an older
  // request is still running; its late answer must not replace the newer one.
  const latestRun = useRef(0);

  async function run(b: Brief) {
    const runId = ++latestRun.current;
    setView("script");
    setResult({ status: "loading" });
    try {
      // tone_custom only means something for the custom tone
      const sent = { ...b, tone_custom: b.tone === "custom" ? b.tone_custom : null };
      const response = await generate(sent);
      if (runId !== latestRun.current) return; // superseded by a newer request
      setResult({ status: "done", response });
      setSelectedId(response.variants[0].id); // A = best score
      setHistory(addToHistory(sent, response));
    } catch (e) {
      if (runId !== latestRun.current) return;
      setResult({ status: "error", message: e instanceof Error ? e.message : String(e) });
    }
  }

  function openFromHistory(entry: HistoryEntry) {
    latestRun.current++; // a request still in flight must not overwrite this
    setBrief(entry.brief);
    setResult({ status: "done", response: entry.response });
    setSelectedId(entry.response.variants[0].id);
    setView("script");
  }

  const navLink = (label: string, target: View) => (
    <button className={view === target || (target === "brief" && view === "script") ? "link active" : "link"}
      onClick={() => setView(target)}>{label}</button>
  );

  return (
    <div className="page">
      <header className="site-header">
        <div className="brand">
          <span className="brand-mark">
            <svg width="12" height="12" viewBox="0 0 14 14"><path d="M3 2l9 5-9 5V2z" fill="#14110f" /></svg>
          </span>
          scriptcue
        </div>
        <nav className="site-nav">
          {navLink("New script", "brief")}
          {navLink(`History (${history.length})`, "history")}
        </nav>
      </header>

      {view === "brief" && <BriefForm brief={brief} onChange={setBrief} onSubmit={run} />}
      {view === "script" && (
        <ScriptView brief={brief} result={result} selectedId={selectedId} onSelect={setSelectedId}
          onRegenerate={() => run(brief)} onEditBrief={() => setView("brief")} />
      )}
      {view === "history" && (
        <HistoryView entries={history} onOpen={openFromHistory}
          onClear={() => setHistory(clearHistory())} onNew={() => setView("brief")} />
      )}
    </div>
  );
}
