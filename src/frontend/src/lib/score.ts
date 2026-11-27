// How scores are shown: whole numbers (0.71 -> 71) and the weights behind them
// (decisions.md 2026-10-23: the percentiles and the weights stay visible).
import type { GenerateResponse } from "@/types";

export function score100(x: number): number {
  return Math.round(x * 100);
}

// {shares: 0.8, comments: 0.1, likes: 0.1} -> "80 % shares, 10 % comments, 10 % likes"
// Largest weight first; equal weights keep the order shares, comments, likes.
const ORDER = ["shares", "comments", "likes"];

export function weightsLine(weights: Record<string, number>): string {
  const rank = (m: string) => (ORDER.includes(m) ? ORDER.indexOf(m) : ORDER.length);
  return Object.entries(weights)
    .sort(([a, wa], [b, wb]) => wb - wa || rank(a) - rank(b))
    .map(([m, w]) => `${score100(w)} % ${m}`)
    .join(", ");
}

// The best version's score: variants come back best first, so it is the first one's (null = unscored).
export function bestScore(r: GenerateResponse): number | null {
  return r.variants[0]?.score?.score ?? null;
}
