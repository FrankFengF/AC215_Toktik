// HistoryView: past scripts saved in this browser (docs/ms4/frontend_redesign.md 5.7).
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import HistoryView from "@/components/HistoryView";
import { score100 } from "@/lib/score";
import { SAMPLE_HISTORY } from "@/sampleHistory";

const noop = () => {};

test("rows show product, sample tag, options, hook and best score", () => {
  render(<HistoryView entries={SAMPLE_HISTORY} onOpen={noop} onClear={noop} onNew={noop} />);
  const e = SAMPLE_HISTORY[0];
  const row = screen.getByRole("button", { name: new RegExp(e.brief.product) });
  expect(within(row).getByText("sample")).toBeInTheDocument();
  expect(row).toHaveTextContent(`“${e.response.variants[0].script.hook.text}”`);
  expect(row).toHaveTextContent(String(score100(e.response.variants[0].score!.score)));
  expect(row).toHaveTextContent(`${e.brief.length_s}-second`);
  expect(row).toHaveTextContent(`ranked by ${e.brief.optimize_for}`);
  expect(row.textContent).not.toMatch(/·/);
});

test("the page says where history lives", () => {
  render(<HistoryView entries={SAMPLE_HISTORY} onOpen={noop} onClear={noop} onNew={noop} />);
  expect(screen.getByRole("heading", { name: "History" })).toBeInTheDocument();
  expect(screen.getByText("Saved in this browser only. Last 20 scripts.")).toBeInTheDocument();
});

test("clicking a row opens it", async () => {
  const user = userEvent.setup();
  const onOpen = vi.fn();
  render(<HistoryView entries={SAMPLE_HISTORY} onOpen={onOpen} onClear={noop} onNew={noop} />);
  await user.click(screen.getByRole("button", { name: new RegExp(SAMPLE_HISTORY[1].brief.product) }));
  expect(onOpen).toHaveBeenCalledWith(SAMPLE_HISTORY[1]);
});

test("Clear history calls onClear", async () => {
  const user = userEvent.setup();
  const onClear = vi.fn();
  render(<HistoryView entries={SAMPLE_HISTORY} onOpen={noop} onClear={onClear} onNew={noop} />);
  await user.click(screen.getByRole("button", { name: "Clear history" }));
  expect(onClear).toHaveBeenCalled();
});

test("no entries shows the empty state", async () => {
  const user = userEvent.setup();
  const onNew = vi.fn();
  render(<HistoryView entries={[]} onOpen={noop} onClear={noop} onNew={onNew} />);
  expect(screen.getByText("No scripts yet.")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Clear history" })).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "New script" }));
  expect(onNew).toHaveBeenCalled();
});
