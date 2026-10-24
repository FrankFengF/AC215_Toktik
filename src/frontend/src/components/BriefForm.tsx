// Screen 1: the campaign brief. Every input maps to one field of Brief (types.ts).
import type { FormEvent, ReactNode } from "react";
import type { Brief, LengthS, Metric, Tone } from "../types";

const TONES: { value: Tone; label: string }[] = [
  { value: "playful", label: "Playful" },
  { value: "informative", label: "Informative" },
  { value: "emotional", label: "Emotional" },
  { value: "bold", label: "Bold" },
  { value: "custom", label: "+ Custom" },
];
const LENGTHS: LengthS[] = [15, 30, 60];

const icon = (d: string) => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
    strokeLinecap="round" strokeLinejoin="round"><path d={d} /></svg>
);
const METRICS: { value: Metric; label: string; hint: string; icon: ReactNode }[] = [
  { value: "shares", label: "Shares", hint: "Reach new viewers", icon: icon("M14 4l7 7-7 7M21 11H10a6 6 0 0 0-6 6v3") },
  { value: "comments", label: "Comments", hint: "Spark conversation", icon: icon("M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z") },
  { value: "likes", label: "Likes", hint: "Quick approval", icon: icon("M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z") },
];

interface Props {
  brief: Brief;
  onChange: (brief: Brief) => void;
  onSubmit: (brief: Brief) => void;
}

export default function BriefForm({ brief, onChange, onSubmit }: Props) {
  const set = <K extends keyof Brief>(key: K, value: Brief[K]) => onChange({ ...brief, [key]: value });
  const customMissing = brief.tone === "custom" && !brief.tone_custom?.trim();

  function submit(e: FormEvent) {
    e.preventDefault();
    if (!brief.product.trim() || customMissing) return; // the inputs show what is missing
    onSubmit(brief);
  }

  return (
    <main className="brief-main">
      <section className="brief-section">
        <div className="field">
          <div className="eyebrow">01 / BRIEF</div>
          <h1>Campaign brief</h1>
        </div>

        <form className="card brief-form" onSubmit={submit}>
          <div className="grid-2">
            <div className="field">
              <label className="label" htmlFor="product">Product</label>
              <input className="input" id="product" required placeholder="e.g. Glow vitamin C serum"
                value={brief.product} onChange={(e) => set("product", e.target.value)} />
            </div>
            <div className="field">
              <label className="label" htmlFor="target_audience">Target audience</label>
              <input className="input" id="target_audience" placeholder="e.g. college students, 18–24"
                value={brief.target_audience} onChange={(e) => set("target_audience", e.target.value)} />
            </div>
          </div>

          <div className="field">
            <label className="label" htmlFor="product_details">Product details &amp; key message</label>
            <textarea className="textarea" id="product_details"
              placeholder="What it is, why it matters, any must-say claims"
              value={brief.product_details} onChange={(e) => set("product_details", e.target.value)} />
          </div>

          <div className="row-split">
            <div className="field grow">
              <div className="label">Tone</div>
              <div className="chips">
                {TONES.map((t) => (
                  <button key={t.value} type="button" className="chip" aria-pressed={brief.tone === t.value}
                    onClick={() => set("tone", t.value)}>{t.label}</button>
                ))}
              </div>
            </div>
            <div className="field">
              <div className="label">Length</div>
              <div className="segmented">
                {LENGTHS.map((l) => (
                  <button key={l} type="button" aria-pressed={brief.length_s === l}
                    onClick={() => set("length_s", l)}>{l}s</button>
                ))}
              </div>
            </div>
          </div>

          {brief.tone === "custom" && (
            <div className="field">
              <label className="label" htmlFor="tone_custom">Describe the tone</label>
              <input className="input" id="tone_custom" required placeholder="e.g. deadpan, slightly sarcastic"
                value={brief.tone_custom ?? ""} onChange={(e) => set("tone_custom", e.target.value)} />
            </div>
          )}

          <div className="field">
            <div className="label">Optimize for</div>
            <div className="grid-3">
              {METRICS.map((m) => (
                <button key={m.value} type="button" className="metric" aria-pressed={brief.optimize_for === m.value}
                  onClick={() => set("optimize_for", m.value)}>
                  <span className="metric-icon">{m.icon}</span>
                  <span className="metric-text">
                    <span className="metric-title">{m.label}</span>
                    <span className="metric-hint">{m.hint}</span>
                  </span>
                </button>
              ))}
            </div>
          </div>

          <div>
            <button type="submit" className="btn-primary">Generate script <span className="mono">→</span></button>
          </div>
        </form>
      </section>
    </main>
  );
}
