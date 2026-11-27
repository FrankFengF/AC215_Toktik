// App shell: holds the brief, the API result and the history, and switches between screens.
import { useRef, useState } from "react";
import { generate } from "./api";
import AppHeader from "./components/AppHeader";
import BriefForm from "./components/BriefForm";
import GrainBackground from "./components/GrainBackground";
import HistoryView from "./components/HistoryView";
import ScriptView, { type Result } from "./components/ScriptView";
import { Toaster } from "./components/ui/sonner";
import { addToHistory, clearHistory, loadHistory, type HistoryEntry } from "./history";
import { atLeast } from "./lib/async";
import { cleanBrief, EMPTY_BRIEF } from "./lib/brief";
import { MIN_LOADING_MS } from "./lib/options";
import type { Brief } from "./types";

type View = "brief" | "script" | "history";

export default function App() {
  const [brief, setBrief] = useState<Brief>(EMPTY_BRIEF);
  const [view, setView] = useState<View>("brief");
  const [result, setResult] = useState<Result>({ status: "loading", startedAt: 0 });
  const [selectedId, setSelectedId] = useState("A");
  const [history, setHistory] = useState<HistoryEntry[]>(loadHistory);
  // Number of the newest request. A brief can be edited and resubmitted while an older
  // request is still running; its late answer must not replace the newer one.
  const latestRun = useRef(0);

  async function run(b: Brief) {
    const runId = ++latestRun.current;
    setView("script");
    setResult({ status: "loading", startedAt: Date.now() });
    try {
      const sent = cleanBrief(b); // trimmed; tone_custom only for the custom tone
      // at least 1.5 s of loading, so the card never flashes when the API answers at once (mock mode)
      const response = await atLeast(generate(sent), MIN_LOADING_MS);
      if (runId !== latestRun.current) return; // superseded by a newer request
      setResult({ status: "done", response, animate: true });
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
    setResult({ status: "done", response: entry.response, animate: false }); // straight to the still cover
    setSelectedId(entry.response.variants[0].id);
    setView("script");
  }

  return (
    <div className="relative flex min-h-screen flex-col">
      {/* the grain band: only on the brief screen (spec 5.2) */}
      <GrainBackground visible={view === "brief"} />
      <AppHeader view={view} onNew={() => setView("brief")} onHistory={() => setView("history")} />

      {view === "brief" && <BriefForm brief={brief} onChange={setBrief} onSubmit={run} />}
      {view === "script" && (
        <ScriptView
          brief={brief}
          result={result}
          selectedId={selectedId}
          onSelect={setSelectedId}
          onRegenerate={() => run(brief)}
          onEditBrief={() => setView("brief")}
        />
      )}
      {view === "history" && (
        <HistoryView
          entries={history}
          onOpen={openFromHistory}
          onClear={() => setHistory(clearHistory())}
          onNew={() => setView("brief")}
        />
      )}
      <Toaster position="bottom-center" />
    </div>
  );
}
