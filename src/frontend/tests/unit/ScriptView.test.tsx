// ScriptView: the generating / script page (docs/ms4/frontend_redesign.md 5.5, 5.6, 5.8).
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import ScriptView, { type Result } from "@/components/ScriptView";
import { Toaster } from "@/components/ui/sonner";
import { scriptToText } from "@/format";
import { EMPTY_BRIEF } from "@/lib/brief";
import { SAMPLE_HISTORY } from "@/sampleHistory";
import type { Brief, GenerateResponse } from "@/types";
import { scoredResponse, unscoredResponse } from "../fixtures/responses";

const brief: Brief = { ...EMPTY_BRIEF, product: "Brewly cold brew kit", target_audience: "college students" };
const done = (response: GenerateResponse, animate = true): Result => ({ status: "done", response, animate });

function show(result: Result, props: Partial<Parameters<typeof ScriptView>[0]> = {}) {
  const handlers = { onSelect: vi.fn(), onRegenerate: vi.fn(), onEditBrief: vi.fn() };
  render(
    <>
      <ScriptView brief={brief} result={result} selectedId="A" {...handlers} {...props} />
      <Toaster />
    </>,
  );
  return handlers;
}

test("lists only the versions the API returned", () => {
  show(done({ ...scoredResponse, variants: scoredResponse.variants.slice(0, 1), candidates: 1 }));
  const list = screen.getByRole("list", { name: "Versions" });
  expect(within(list).getAllByRole("button")).toHaveLength(1);
  expect(within(list).getByRole("button", { name: /Version A/ })).toBeInTheDocument();
});

test("unscored: list and card say unscored, the footer explains, no NaN", () => {
  show(done(unscoredResponse));
  const list = screen.getByRole("list", { name: "Versions" });
  expect(within(list).getAllByText("unscored")).toHaveLength(2);
  expect(screen.getAllByText("unscored").length).toBeGreaterThanOrEqual(3); // + the card's badge
  expect(
    screen.getByText(/Unscored: no scorer model is loaded, or it failed on this request/),
  ).toBeInTheDocument();
  expect(document.body.textContent).not.toMatch(/NaN|Score: \(/);
});

test("the footer shows percentiles and the weights", () => {
  show(done(scoredResponse));
  const footer = screen.getByTestId("score-footer");
  expect(footer).toHaveTextContent("Shares79");
  expect(footer).toHaveTextContent("Comments41");
  expect(footer).toHaveTextContent("Likes34");
  expect(footer).toHaveTextContent("Score: 80 % shares, 10 % comments, 10 % likes (ranked by shares).");
});

test("the sidebar sums up the brief and names generator and scorer", () => {
  show(done(scoredResponse));
  const aside = screen.getByRole("complementary");
  expect(aside).toHaveTextContent(
    "A 30-second, playful video about Brewly cold brew kit for college students, ranked by shares.",
  );
  expect(aside).toHaveTextContent("Written by qwen3.5:2b-q4_K_M and ranked by scorer v1-vertex");
});

test("an old mock entry shows the sample notice and opens without animation", () => {
  const old = SAMPLE_HISTORY[0].response; // no `candidates`, model "mock"
  const { container } = render(
    <ScriptView
      brief={SAMPLE_HISTORY[0].brief}
      result={done(old, false)}
      selectedId="A"
      onSelect={() => {}}
      onRegenerate={() => {}}
      onEditBrief={() => {}}
    />,
  );
  expect(screen.getByText(/Sample output/)).toBeInTheDocument();
  expect(container.querySelector('[data-animate="false"]')).not.toBeNull();
  expect(screen.getByText(old.variants[0].script.hook.text)).toBeInTheDocument();
});

test("loading shows only the brief and the grain card", () => {
  show({ status: "loading", startedAt: Date.now() });
  expect(screen.getByRole("status")).toHaveTextContent("Writing three versions");
  expect(screen.queryByRole("list", { name: "Versions" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Copy script" })).not.toBeInTheDocument();
});

test("Copy script copies the selected version as text and confirms", async () => {
  const user = userEvent.setup();
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
  show(done(scoredResponse));
  await user.click(screen.getByRole("button", { name: "Copy script" }));
  expect(writeText).toHaveBeenCalledWith(scriptToText(scoredResponse.variants[0].script));
  expect(await screen.findByText("Copied")).toBeInTheDocument();
});

test("an error shows the message with Try again and Edit brief", async () => {
  const user = userEvent.setup();
  const h = show({ status: "error", message: "model server down" });
  expect(screen.getByRole("alert")).toHaveTextContent("model server down");
  expect(screen.queryByTestId("mesh")).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Try again" }));
  expect(h.onRegenerate).toHaveBeenCalled();
  await user.click(within(screen.getByRole("alert")).getByRole("button", { name: "Edit brief" }));
  expect(h.onEditBrief).toHaveBeenCalled();
});

test("Copy script says so when the browser blocks the clipboard", async () => {
  const user = userEvent.setup();
  const writeText = vi
    .fn()
    .mockRejectedValue(new DOMException("Write permission denied.", "NotAllowedError"));
  Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
  show(done(scoredResponse));
  await user.click(screen.getByRole("button", { name: "Copy script" }));
  expect(await screen.findByText(/Couldn't copy: the browser blocked the clipboard/)).toBeInTheDocument();
});

test("screen readers are told when the script is ready", () => {
  show(done(scoredResponse));
  expect(screen.getByRole("status")).toHaveTextContent("Script ready. 3 versions, best first.");
});

test("how to read the score is in readable grey (AA contrast), not the faint meta grey", () => {
  show(done(scoredResponse));
  const explain = screen.getByText(/Each number is a percentile/);
  expect(explain.className).toMatch(/text-muted-foreground/);
  expect(explain.className).not.toMatch(/text-faint/);
});

test("the unscored reason is in readable grey too", () => {
  show(done(unscoredResponse));
  const reason = screen.getByText(/Unscored: no scorer model is loaded/);
  expect(reason.className).toMatch(/text-muted-foreground/);
  expect(reason.className).not.toMatch(/text-faint/);
});

test("on a wide screen the script column is centred beside the sidebar, still at most 780 px", () => {
  show(done(scoredResponse));
  const column = screen.getByRole("main").firstElementChild as HTMLElement;
  expect(column.className).toMatch(/max-w-\[780px\]/); // readable line length
  expect(column.className).toMatch(/mx-auto/); // the spare width splits on both sides
});
