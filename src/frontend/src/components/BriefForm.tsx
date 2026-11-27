// Screen 1: the brief, written as one sentence the user completes (docs/ms4/frontend_redesign.md 5.4):
//   "A [30-second] [playful] video about [product] for [audience], ranked by [shares]."
// Every pink part is editable; the textarea below holds anything the script must say.
import { useState } from "react";
import ChoicePill from "@/components/ChoicePill";
import InlineField from "@/components/InlineField";
import ToneField from "@/components/ToneField";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { canGenerate } from "@/lib/brief";
import { GOAL_OPTIONS, LENGTH_OPTIONS, TEXT_LIMIT } from "@/lib/options";
import type { Brief } from "@/types";

interface Props {
  brief: Brief;
  onChange: (brief: Brief) => void;
  onSubmit: (brief: Brief) => void;
}

export default function BriefForm({ brief, onChange, onSubmit }: Props) {
  const set = <K extends keyof Brief>(key: K, value: Brief[K]) => onChange({ ...brief, [key]: value });
  const [counter, setCounter] = useState<string | null>(null); // "183 / 200" while a field is near its limit
  const ready = canGenerate(brief);

  return (
    <main className="relative z-10 flex flex-1 items-center justify-center px-8 pb-[9vh] max-sm:px-4">
      <form
        className="w-full max-w-[780px]"
        onSubmit={(e) => {
          e.preventDefault();
          if (ready) onSubmit(brief);
        }}
      >
        <h1 className="mb-4 text-[15px] font-medium text-ink-2">New script</h1>

        <p className="text-[30px] leading-[1.9] font-medium tracking-[-0.018em] max-sm:text-[22px]">
          A{" "}
          <ChoicePill
            label="Length"
            value={brief.length_s}
            options={LENGTH_OPTIONS}
            onChange={(v) => set("length_s", v)}
          />{" "}
          <ToneField
            tone={brief.tone}
            toneCustom={brief.tone_custom}
            onChange={(tone, toneCustom) => onChange({ ...brief, tone, tone_custom: toneCustom })}
          />{" "}
          video about{" "}
          <InlineField
            value={brief.product}
            onChange={(v) => set("product", v)}
            label="Product"
            placeholder="your product"
            max={TEXT_LIMIT}
            onCounter={setCounter}
          />{" "}
          for{" "}
          <InlineField
            value={brief.target_audience}
            onChange={(v) => set("target_audience", v)}
            label="Audience"
            placeholder="who it's for"
            max={TEXT_LIMIT}
            onCounter={setCounter}
          />
          , ranked by{" "}
          <ChoicePill
            label="Ranked by"
            value={brief.optimize_for}
            options={GOAL_OPTIONS}
            onChange={(v) => set("optimize_for", v)}
          />
          .
        </p>
        <p className="mt-2.5 text-sm text-muted-foreground">
          Click a <b className="font-semibold text-ink">pink</b> word to change it.
          {counter && <span className="ml-2 text-[13px] text-faint">{counter}</span>}
        </p>

        <div className="mt-6">
          <label htmlFor="details" className="mb-2 block text-sm text-muted-foreground">
            Anything it must say? Optional
          </label>
          <Textarea
            id="details"
            value={brief.product_details}
            onChange={(e) => set("product_details", e.target.value)}
            placeholder="Price, a claim you must include, a phrase to avoid…"
            className="min-h-[72px] rounded-[10px] bg-white px-3.5 py-3 text-[15px] leading-normal md:text-[15px] focus-visible:border-brand focus-visible:ring-4 focus-visible:ring-brand/15"
          />
        </div>

        <div className="mt-6 flex flex-wrap items-center gap-4">
          <Button
            type="submit"
            disabled={!ready}
            className="h-auto rounded-[9px] px-5 py-3 text-[15px] font-medium"
          >
            Generate script
          </Button>
          <span className="text-sm text-muted-foreground">
            Takes about a minute. You get three versions, best first.
          </span>
        </div>
      </form>
    </main>
  );
}
