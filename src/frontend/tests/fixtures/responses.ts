// Shared API responses for tests: shaped like real /v1/generate output (src/shared/schemas.py).
import type { GenerateResponse, Script, Variant } from "@/types";

export const script: Script = {
  hook: { text: "I stopped buying $6 cold brew. Here's what I do instead.", start_s: 0, end_s: 3 },
  scenes: [
    {
      id: 1,
      start_s: 3,
      end_s: 11,
      shot: "Overhead, mason jar on a dorm desk",
      voiceover: "This is the whole kit.",
      on_screen_text: "No machine needed",
    },
    {
      id: 2,
      start_s: 11,
      end_s: 26,
      shot: "Pour over ice",
      voiceover: "Smooth cold brew all week.",
      on_screen_text: "",
    },
  ],
  cta: { text: "Send this to the roommate who's always broke by Thursday.", start_s: 26, end_s: 30 },
  estimated_duration_s: 30,
  hashtags: ["#coldbrew", "#collegelife"],
};

const scored = (id: string, score: number): Variant => ({
  id,
  script: { ...script, hook: { ...script.hook, text: `Hook of version ${id}` } },
  score: {
    score,
    percentiles: { likes: 0.34, comments: 0.41, shares: 0.79 },
    weights: { likes: 0.1, comments: 0.1, shares: 0.8 },
  },
});

export const scoredResponse: GenerateResponse = {
  variants: [scored("A", 0.71), scored("B", 0.56), scored("C", 0.46)],
  model: "qwen3.5:2b-q4_K_M",
  scorer: "v1-vertex",
  candidates: 3,
  latency_ms: 84000,
};

export const unscoredResponse: GenerateResponse = {
  variants: [
    { id: "A", script, score: null },
    { id: "B", script, score: null },
  ],
  model: "mock",
  scorer: null,
  candidates: 2,
  latency_ms: 12,
};
