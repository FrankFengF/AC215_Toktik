// App shell: holds the brief and the API result, and switches between the two screens.
import { useState } from "react";
import { generate } from "./api";
import BriefForm from "./components/BriefForm";
import ScriptView, { type Result } from "./components/ScriptView";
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

export default function App() {
  const [brief, setBrief] = useState<Brief>(EMPTY_BRIEF);
  const [view, setView] = useState<"brief" | "script">("brief");
  const [result, setResult] = useState<Result>({ status: "loading" });
  const [selectedId, setSelectedId] = useState("A");

  async function run(b: Brief) {
    setView("script");
    setResult({ status: "loading" });
    try {
      // tone_custom only means something for the custom tone
      const response = await generate({ ...b, tone_custom: b.tone === "custom" ? b.tone_custom : null });
      setResult({ status: "done", response });
      setSelectedId(response.variants[0].id); // A = best score
    } catch (e) {
      setResult({ status: "error", message: e instanceof Error ? e.message : String(e) });
    }
  }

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
          <button className="link active" onClick={() => setView("brief")}>New script</button>
        </nav>
      </header>

      {view === "brief" ? (
        <BriefForm brief={brief} onChange={setBrief} onSubmit={run} />
      ) : (
        <ScriptView brief={brief} result={result} selectedId={selectedId} onSelect={setSelectedId}
          onRegenerate={() => run(brief)} onEditBrief={() => setView("brief")} />
      )}
    </div>
  );
}
