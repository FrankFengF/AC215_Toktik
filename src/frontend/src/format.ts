// Small display helpers shared by the components.
import type { Script, TimedText } from "./types";

// 3 -> "0:03", 75.4 -> "1:15"
export function fmtTime(s: number): string {
  const total = Math.round(s);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

export function fmtSpan(t: { start_s: number; end_s: number }): string {
  return `${fmtTime(t.start_s)}–${fmtTime(t.end_s)}`;
}

// 850 -> "850 ms", 93111 -> "93.1 s"
export function fmtLatency(ms: number): string {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

export const capitalize = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

// Plain-text version of a script for "Copy script".
export function scriptToText(script: Script): string {
  const timed = (label: string, t: TimedText) => `${label} (${fmtSpan(t)}): ${t.text}`;
  const lines = [timed("HOOK", script.hook), ""];
  for (const s of script.scenes) {
    lines.push(`SCENE ${s.id} (${fmtSpan(s)})`);
    if (s.shot) lines.push(`  Shot: ${s.shot}`);
    if (s.voiceover) lines.push(`  Voiceover: ${s.voiceover}`);
    if (s.on_screen_text) lines.push(`  On-screen: ${s.on_screen_text}`);
    lines.push("");
  }
  lines.push(timed("CTA", script.cta));
  if (script.hashtags.length) lines.push(`Hashtags: ${script.hashtags.join(" ")}`);
  lines.push(`Estimated duration: ${Math.round(script.estimated_duration_s)}s`);
  return lines.join("\n");
}
