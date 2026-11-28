// With "reduce motion" on, the CSS transitions and fade-ins stop too (spec 5.10), not only the shaders.
// jsdom cannot evaluate the media query, so this pins Tailwind's motion-reduce: classes.
import { render, screen } from "@testing-library/react";
import GrainBackground from "@/components/GrainBackground";
import GrainCard from "@/components/GrainCard";
import ScriptView from "@/components/ScriptView";
import { EMPTY_BRIEF } from "@/lib/brief";
import { script, scoredResponse } from "../fixtures/responses";

test("the grain card's height change and fade-ins respect reduced motion", () => {
  const { container } = render(
    <GrainCard phase="done" startedAt={null} hook={script.hook} score={0.71} animate />,
  );
  const card = container.firstElementChild as HTMLElement;
  expect(card.className).toMatch(/motion-reduce:transition-none/);
  expect(screen.getByText(script.hook.text).parentElement!.className).toMatch(/motion-reduce:animate-none/);
  expect(screen.getByText("71").parentElement!.className).toMatch(/motion-reduce:animate-none/);
});

test("the script rows' fade-in respects reduced motion", () => {
  render(
    <ScriptView
      brief={{ ...EMPTY_BRIEF, product: "x" }}
      result={{ status: "done", response: scoredResponse, animate: true }}
      selectedId="A"
      onSelect={() => {}}
      onRegenerate={() => {}}
      onEditBrief={() => {}}
    />,
  );
  const rows = screen.getByTestId("score-footer").parentElement!;
  expect(rows.className).toMatch(/motion-reduce:animate-none/);
});

test("the background's fade respects reduced motion", () => {
  const { container } = render(<GrainBackground visible />);
  expect((container.firstElementChild as HTMLElement).className).toMatch(/motion-reduce:transition-none/);
});
