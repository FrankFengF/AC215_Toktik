// What the brief's pills can be set to, with the one-line hint each menu option shows
// (docs/ms4/frontend_redesign.md 5.4), plus the limits and timings the screens share.
import type { LengthS, Metric, Tone } from "@/types";

export interface Option<V> {
  value: V;
  label: string; // what the pill and the menu show
  hint: string; // grey line under the label in the menu
}

export const LENGTH_OPTIONS: Option<LengthS>[] = [
  { value: 15, label: "15-second", hint: "One idea, fast" },
  { value: 30, label: "30-second", hint: "Hook, two or three scenes, a call to action" },
  { value: 60, label: "60-second", hint: "Room for a short story" },
];

export const TONE_OPTIONS: Option<Exclude<Tone, "custom">>[] = [
  { value: "playful", label: "playful", hint: "Light and funny" },
  { value: "informative", label: "informative", hint: "Clear facts, calm pace" },
  { value: "emotional", label: "emotional", hint: "Personal and heartfelt" },
  { value: "bold", label: "bold", hint: "Direct and punchy" },
];

// The last item of the tone menu: turns the pill into a text field.
export const CUSTOM_TONE = { label: "Describe your own…", hint: "Type the tone in your words" };

// "ranked by ...": the metric the versions are sorted by (Brief.optimize_for)
export const GOAL_OPTIONS: Option<Metric>[] = [
  { value: "shares", label: "shares", hint: "Reach new viewers" },
  { value: "comments", label: "comments", hint: "Spark conversation" },
  { value: "likes", label: "likes", hint: "Quick approval" },
];

export const TEXT_LIMIT = 200; // product and audience, in characters
export const TONE_LIMIT = 80; // a custom tone
export const COUNTER_FROM = 20; // show "183 / 200" from this many characters before the limit
export const MIN_LOADING_MS = 1500; // the loading card never flashes, even in mock mode
