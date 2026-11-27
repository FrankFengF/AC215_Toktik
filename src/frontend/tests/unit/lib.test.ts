// Pure helpers in src/lib/: brief cleanup, scores, text limits, minimum loading time.
import { atLeast } from "@/lib/async";
import { canGenerate, cleanBrief, EMPTY_BRIEF } from "@/lib/brief";
import { bestScore, score100, weightsLine } from "@/lib/score";
import { fitInsert, normalizeText } from "@/lib/text";
import { scoredResponse, unscoredResponse } from "../fixtures/responses";

test("cleanBrief trims text and drops tone_custom unless the tone is custom", () => {
  const b = cleanBrief({
    ...EMPTY_BRIEF,
    product: "  Brewly  ",
    target_audience: " students ",
    tone: "bold",
    tone_custom: "dry",
  });
  expect(b).toMatchObject({
    product: "Brewly",
    target_audience: "students",
    tone: "bold",
    tone_custom: null,
  });
  expect(cleanBrief({ ...EMPTY_BRIEF, tone: "custom", tone_custom: " dry " }).tone_custom).toBe("dry");
});

test("canGenerate needs a product, and text for a custom tone", () => {
  expect(canGenerate(EMPTY_BRIEF)).toBe(false);
  expect(canGenerate({ ...EMPTY_BRIEF, product: "x" })).toBe(true);
  expect(canGenerate({ ...EMPTY_BRIEF, product: "x", tone: "custom", tone_custom: " " })).toBe(false);
});

test("score100 rounds to a whole number", () => {
  expect(score100(0.714)).toBe(71);
  expect(score100(0.996)).toBe(100);
});

test("weightsLine lists weights as whole percents, largest first", () => {
  expect(weightsLine({ likes: 0.1, comments: 0.1, shares: 0.8 })).toBe(
    "80 % shares, 10 % comments, 10 % likes",
  );
  expect(weightsLine({})).toBe("");
});

test("bestScore is the first variant's score, or null when unscored", () => {
  expect(bestScore(scoredResponse)).toBe(0.71);
  expect(bestScore(unscoredResponse)).toBeNull();
});

test("normalizeText collapses whitespace and line breaks", () => {
  expect(normalizeText("  a \n\n b\t c ")).toBe("a b c");
});

test("fitInsert keeps the part that fits and turns line breaks into spaces", () => {
  expect(fitInsert("x".repeat(195), 0, "abcdefgh", 200)).toBe("abcde");
  expect(fitInsert("x".repeat(195), 5, "abcdefgh", 200)).toBe("abcdefgh"); // replacing a 5-char selection
  expect(fitInsert("", 0, "a\nb", 200)).toBe("a b");
  expect(fitInsert("x".repeat(200), 0, "a", 200)).toBe("");
});

test("atLeast waits for the slower of the promise and the delay", async () => {
  vi.useFakeTimers();
  let done = false;
  atLeast(Promise.resolve(1), 1500).then(() => (done = true));
  await vi.advanceTimersByTimeAsync(1499);
  expect(done).toBe(false);
  await vi.advanceTimersByTimeAsync(1);
  expect(done).toBe(true);
  vi.useRealTimers();
});

test("atLeast also holds back a failure until the delay has passed", async () => {
  vi.useFakeTimers();
  let failed = false;
  atLeast(Promise.reject(new Error("x")), 1500).catch(() => (failed = true));
  await vi.advanceTimersByTimeAsync(1499);
  expect(failed).toBe(false);
  await vi.advanceTimersByTimeAsync(1);
  expect(failed).toBe(true);
  vi.useRealTimers();
});
