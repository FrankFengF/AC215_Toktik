// The brief as one sentence in the sidebar: "A 30-second, playful video about **X** for **Y**, ranked by shares."
import type { Brief } from "@/types";

export default function BriefSummary({ brief }: { brief: Brief }) {
  const tone = brief.tone === "custom" ? brief.tone_custom : brief.tone;
  return (
    <p className="mb-2 text-[15px] leading-[1.55] [overflow-wrap:anywhere]">
      A {brief.length_s}-second, {tone} video about <b className="font-semibold">{brief.product}</b>
      {brief.target_audience && (
        <>
          {" "}
          for <b className="font-semibold">{brief.target_audience}</b>
        </>
      )}
      , ranked by {brief.optimize_for}.
    </p>
  );
}
