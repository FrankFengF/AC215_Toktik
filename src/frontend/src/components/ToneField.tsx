// The tone in the brief sentence: a pill with four tones, or, after "Describe your own…",
// the tone in the user's words as an inline field (docs/ms4/frontend_redesign.md 5.4).
// Leaving that field empty goes back to the tone picked before.
import { useRef } from "react";
import ChoicePill from "@/components/ChoicePill";
import InlineField from "@/components/InlineField";
import { TONE_LIMIT, TONE_OPTIONS } from "@/lib/options";
import type { Tone } from "@/types";

type PresetTone = Exclude<Tone, "custom">;

interface Props {
  tone: Tone;
  toneCustom: string | null;
  onChange: (tone: Tone, toneCustom: string | null) => void;
}

export default function ToneField({ tone, toneCustom, onChange }: Props) {
  // the tone to go back to if the custom text is left empty
  const previous = useRef<PresetTone>(tone === "custom" ? "playful" : tone);

  if (tone === "custom") {
    return (
      <InlineField
        value={toneCustom ?? ""}
        label="Tone, in your words"
        placeholder="describe the tone"
        max={TONE_LIMIT}
        autoFocus={!toneCustom} // just chosen "Describe your own…": start typing right away
        onChange={(text) => onChange("custom", text)}
        onBlur={(text) => {
          if (!text) onChange(previous.current, null);
        }}
      />
    );
  }

  return (
    <ChoicePill
      label="Tone"
      value={tone}
      options={TONE_OPTIONS}
      onChange={(t) => onChange(t, null)}
      onCustom={() => {
        previous.current = tone;
        onChange("custom", "");
      }}
    />
  );
}
