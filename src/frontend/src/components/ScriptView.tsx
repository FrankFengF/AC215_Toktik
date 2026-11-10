// Screen 2: the generated script -- loading, error, or the variants returned by the API.
import { useState } from "react";
import { capitalize, fmtLatency, fmtSpan, fmtTime, scriptToText } from "../format";
import type { Brief, GenerateResponse, Script, Variant } from "../types";

export type Result =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "done"; response: GenerateResponse };

interface Props {
  brief: Brief;
  result: Result;
  selectedId: string;
  onSelect: (id: string) => void;
  onRegenerate: () => void;
  onEditBrief: () => void;
}

export default function ScriptView({ brief, result, selectedId, onSelect, onRegenerate, onEditBrief }: Props) {
  const response = result.status === "done" ? result.response : null;
  const variant = response?.variants.find((v) => v.id === selectedId) ?? response?.variants[0];

  return (
    <>
      {/* ---- title, brief summary, variant picker ---- */}
      <div className="script-head">
        <div className="script-head-left">
          <button className="eyebrow link" onClick={onEditBrief}>← 02 / SCRIPT · EDIT BRIEF</button>
          <h1>Generated script</h1>
          <div className="tags">
            <span className="tag">{brief.product}</span>
            {brief.target_audience && <span className="tag">{brief.target_audience}</span>}
            <span className="tag">{brief.tone === "custom" ? brief.tone_custom : capitalize(brief.tone)}</span>
            <span className="tag mono">{brief.length_s}s</span>
            <span className="tag accent">Optimizing for {brief.optimize_for}</span>
          </div>
        </div>
        {response && (
          <div className="variants">
            {response.variants.map((v) => (
              <button key={v.id} className="variant" aria-pressed={v.id === variant?.id} onClick={() => onSelect(v.id)}>
                <span className="variant-name">Variant {v.id}</span>
                <span className="variant-score">{v.score ? `score ${v.score.score.toFixed(2)}` : "unscored"}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      <main className="script-main">
        <div className="toolbar">
          <button className="btn" onClick={onRegenerate} disabled={result.status === "loading"}>↻ Regenerate</button>
          {response && (
            <span className="meta">
              model: {response.model} · scorer: {response.scorer ?? "none"}
              {response.candidates ? ` · best ${response.variants.length} of ${response.candidates}` : ""}
              {" · "}{fmtLatency(response.latency_ms)}
            </span>
          )}
          {variant && <CopyButton script={variant.script} />}
        </div>

        {result.status === "loading" && (
          <div className="card state">
            Writing candidate scripts and keeping the best… This can take up to ~2 minutes, longer
            if the model server was asleep.
          </div>
        )}
        {result.status === "error" && (
          <div className="card state error">
            <span>{result.message}</span>
            <button className="btn" onClick={onRegenerate}>Try again</button>
          </div>
        )}
        {response?.model === "mock" && (
          <div className="notice">
            <strong>Sample output</strong> — these scripts are filled from templates, not written by a
            model (the API runs with MODEL_MODE=mock).{" "}
            {response.scorer
              ? "The scores are real: our reward model ranks them."
              : "No scorer model is loaded, so they are unscored."}
          </div>
        )}
        {variant && <ScriptBody variant={variant} metric={brief.optimize_for} />}
      </main>
    </>
  );
}

function CopyButton({ script }: { script: Script }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    await navigator.clipboard.writeText(scriptToText(script));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }
  return <button className="btn-primary small" onClick={copy}>{copied ? "Copied ✓" : "Copy script"}</button>;
}

function ScriptBody({ variant, metric }: { variant: Variant; metric: string }) {
  const { script, score } = variant;
  const total = script.estimated_duration_s;
  // timeline = hook, each scene, CTA; widths proportional to their duration
  const segments = [
    { key: "hook", label: "Hook", span: script.hook },
    ...script.scenes.map((s) => ({ key: `s${s.id}`, label: `Scene ${s.id}`, span: s })),
    { key: "cta", label: "CTA", span: script.cta },
  ];
  // the selected part: highlighted on the timeline and in the hook card / scene row / CTA card
  const [active, setActive] = useState("hook");
  const on = (key: string) => (active === key ? " active" : "");

  return (
    <>
      <div className={`card hook-card${on("hook")}`}>
        <div className="hook-meta"><span className="badge">HOOK</span><span className="muted">{fmtSpan(script.hook)}</span></div>
        <div className="hook-text">{script.hook.text}</div>
      </div>

      <div className="timeline">
        <div className="timeline-bar">
          {segments.map((seg) => (
            <button key={seg.key} className={`timeline-seg${on(seg.key)}`} aria-pressed={active === seg.key}
              onClick={() => setActive(seg.key)}
              style={{ flexGrow: Math.max(seg.span.end_s - seg.span.start_s, 0.5) }}>{seg.label}</button>
          ))}
        </div>
        <div className="timeline-axis">
          {[0, 1 / 3, 2 / 3].map((f) => <span key={f}>{fmtTime(total * f)}</span>)}
          <span>~{fmtTime(total)}</span>
        </div>
      </div>

      <div className="card scene-table">
        <div className="scene-row head"><span>SCENE</span><span>SHOT</span><span>VOICEOVER</span><span>ON-SCREEN</span></div>
        {script.scenes.map((s) => (
          <div key={s.id} className={`scene-row clickable${on(`s${s.id}`)}`} onClick={() => setActive(`s${s.id}`)}>
            <div className="scene-id"><span className="n">{String(s.id).padStart(2, "0")}</span><span className="t">{fmtSpan(s)}</span></div>
            <span>{s.shot}</span>
            <span className="vo">{s.voiceover}</span>
            <span>{s.on_screen_text && <span className="ost">{s.on_screen_text}</span>}</span>
          </div>
        ))}
      </div>

      <div className="footer-row">
        <div className={`card cta-card${on("cta")}`}>
          <div className="cta-line"><span className="cta-label">CTA</span><span className="cta-text">{script.cta.text}</span></div>
          {script.hashtags.length > 0 && <div className="hashtags">{script.hashtags.join(" ")}</div>}
        </div>
        <div className="card stat-card score">
          <div className="stat-label"><span>ENGAGEMENT SCORE</span><span>for {metric}</span></div>
          {score ? (
            <>
              <span className="stat-value">{score.score.toFixed(2)}</span>
              <div className="meter"><div className="meter-fill" style={{ width: `${score.score * 100}%` }} /></div>
              {Object.entries(score.percentiles).map(([m, p]) => (
                <div key={m} className="pct-row">
                  <span>{m}</span>
                  <div className="meter thin"><div className="meter-fill" style={{ width: `${p * 100}%` }} /></div>
                  <span>{p.toFixed(2)}</span>
                </div>
              ))}
            </>
          ) : (
            <>
              <span className="stat-value">—</span>
              <span className="muted small">Unscored: no scorer model (run make pipeline) or it failed (see API log)</span>
            </>
          )}
        </div>
        <div className="card stat-card runtime">
          <span className="stat-label">RUNTIME</span>
          <span className="stat-value">{Math.round(total)}s</span>
        </div>
      </div>
    </>
  );
}
