// API types -- hand-written mirror of src/shared/schemas.py.
// Change them together: Brief is what we POST, GenerateResponse is what comes back.

export type Tone = "playful" | "informative" | "emotional" | "bold" | "custom";
export type Metric = "likes" | "comments" | "shares";
export type LengthS = 15 | 30 | 60;

export interface Brief {
  product: string;
  product_details: string;
  target_audience: string;
  tone: Tone;
  tone_custom: string | null; // required by the API when tone === "custom"
  length_s: LengthS;
  optimize_for: Metric;
}

export interface TimedText {
  text: string;
  start_s: number;
  end_s: number;
}

export interface Scene {
  id: number;
  start_s: number;
  end_s: number;
  shot: string;
  voiceover: string;
  on_screen_text: string;
}

export interface Script {
  hook: TimedText;
  scenes: Scene[];
  cta: TimedText;
  estimated_duration_s: number;
  hashtags: string[];
}

export interface VariantScore {
  score: number; // 0-1, weighted mean of the percentiles below
  percentiles: Record<string, number>;
  weights: Record<string, number>;
}

export interface Variant {
  id: string; // "A" = best score
  script: Script;
  score: VariantScore | null; // null when the API has no scorer model or scoring failed
}

export interface GenerateResponse {
  variants: Variant[];
  model: string;
  scorer: string | null;
  candidates?: number; // valid scripts generated; `variants` are the best of them (absent in old history)
  latency_ms: number;
}
