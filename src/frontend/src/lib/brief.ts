// The brief as the form holds it, and what is actually sent to POST /v1/generate.
import type { Brief } from "@/types";

export const EMPTY_BRIEF: Brief = {
  product: "",
  product_details: "",
  target_audience: "",
  tone: "playful",
  tone_custom: null,
  length_s: 30,
  optimize_for: "shares",
};

// Trim every text field; tone_custom only means something for the custom tone (the API requires it then).
export function cleanBrief(b: Brief): Brief {
  return {
    ...b,
    product: b.product.trim(),
    product_details: b.product_details.trim(),
    target_audience: b.target_audience.trim(),
    tone_custom: b.tone === "custom" ? (b.tone_custom ?? "").trim() : null,
  };
}

// Generate is enabled only when the API would accept the brief: a product, and words for a custom tone.
export function canGenerate(b: Brief): boolean {
  const c = cleanBrief(b);
  return c.product !== "" && (c.tone !== "custom" || c.tone_custom !== "");
}
