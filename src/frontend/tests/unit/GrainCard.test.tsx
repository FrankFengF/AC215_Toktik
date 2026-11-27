// GrainCard: the only moving thing while a script generates; frozen into the hook's cover when done
// (docs/ms4/frontend_redesign.md 5.5, 5.6).
import { act, render, screen } from "@testing-library/react";
import GrainCard from "@/components/GrainCard";
import { script } from "../fixtures/responses";

afterEach(() => vi.useRealTimers());

test("loading shows the status chip and a running timer", () => {
  vi.useFakeTimers();
  render(<GrainCard phase="loading" startedAt={Date.now()} hook={null} score={null} animate />);
  expect(screen.getByRole("status")).toHaveTextContent("Writing three versions and keeping the best…");
  expect(screen.getByText("0:00")).toBeInTheDocument();
  act(() => vi.advanceTimersByTime(2000));
  expect(screen.getByText("0:02")).toBeInTheDocument();
  expect(screen.getByTestId("mesh")).toHaveAttribute("data-speed", "1.1");
});

test("done freezes the grain and shows the hook and score", () => {
  render(<GrainCard phase="done" startedAt={null} hook={script.hook} score={0.71} animate />);
  expect(screen.getByText(script.hook.text)).toBeInTheDocument();
  expect(screen.getByText("0:00–0:03")).toBeInTheDocument();
  expect(screen.getByText("71")).toBeInTheDocument();
  expect(screen.getByText("engagement score")).toBeInTheDocument();
  expect(screen.getByTestId("mesh")).toHaveAttribute("data-speed", "0");
  expect(screen.queryByRole("status")).not.toBeInTheDocument();
});

test("an unscored result says so on the card", () => {
  render(<GrainCard phase="done" startedAt={null} hook={script.hook} score={null} animate />);
  expect(screen.getByText("unscored")).toBeInTheDocument();
  expect(screen.queryByText("engagement score")).not.toBeInTheDocument();
});

test("a result opened from History shows the cover without the height animation", () => {
  const { container } = render(
    <GrainCard phase="done" startedAt={null} hook={script.hook} score={0.71} animate={false} />,
  );
  const card = container.firstElementChild as HTMLElement;
  expect(card).toHaveAttribute("data-animate", "false");
  expect(card.className).not.toMatch(/transition-\[height\]/);
});

test("screen readers hear the status once, not the timer every second", () => {
  render(<GrainCard phase="loading" startedAt={Date.now()} hook={null} score={null} animate />);
  const time = screen.getByText("0:00");
  expect(time).toHaveAttribute("aria-hidden", "true"); // the clock is for eyes only
  expect(screen.getByRole("status")).toHaveTextContent("Writing three versions and keeping the best…");
});
