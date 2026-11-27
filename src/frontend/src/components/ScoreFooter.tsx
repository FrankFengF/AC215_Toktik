// Under the script: the three predicted percentiles as whole numbers and how the score is made
// and read. The weights stay visible (decisions.md 2026-10-23).
import { score100, weightsLine } from "@/lib/score";
import type { Metric, Variant } from "@/types";

const METRICS: { key: Metric; label: string }[] = [
  { key: "shares", label: "Shares" },
  { key: "comments", label: "Comments" },
  { key: "likes", label: "Likes" },
];

export default function ScoreFooter({ variant, goal }: { variant: Variant; goal: Metric }) {
  const score = variant.score;
  return (
    <div data-testid="score-footer" className="mt-5 text-sm text-muted-foreground">
      {score ? (
        <>
          <div className="flex flex-wrap gap-x-7 gap-y-1">
            {METRICS.filter((m) => m.key in score.percentiles).map((m) => (
              <span key={m.key}>
                {m.label}
                <strong className="ml-1 font-semibold text-ink tabular-nums">
                  {score100(score.percentiles[m.key])}
                </strong>
              </span>
            ))}
          </div>
          <p className="mt-2 text-[13px] leading-relaxed text-muted-foreground">
            Score: {weightsLine(score.weights)} (ranked by {goal}). Each number is a percentile against videos
            the model was trained on; small gaps are noise.
          </p>
        </>
      ) : (
        <p className="text-[13px] text-muted-foreground">
          Unscored: no scorer model is loaded, or it failed on this request (see the API log).
        </p>
      )}
    </div>
  );
}
