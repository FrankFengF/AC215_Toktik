// App: the request lifecycle (minimum loading time, newest request wins, history).
import { act, fireEvent, render, screen } from "@testing-library/react";
import App from "@/App";
import { generate } from "@/api";
import { loadHistory } from "@/history";
import type { GenerateResponse } from "@/types";
import { scoredResponse } from "../fixtures/responses";

vi.mock("@/api", () => ({ generate: vi.fn(), API_URL: "http://localhost:9000" }));
const mockedGenerate = vi.mocked(generate);

const withHook = (text: string): GenerateResponse => ({
  ...scoredResponse,
  variants: scoredResponse.variants.map((v, i) =>
    i === 0 ? { ...v, script: { ...v.script, hook: { ...v.script.hook, text } } } : v,
  ),
});

function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((r) => (resolve = r));
  return { promise, resolve };
}

function fillAndGenerate() {
  const product = screen.getByRole("textbox", { name: "Product" });
  if (!product.textContent) {
    product.textContent = "Brewly";
    fireEvent.input(product);
  }
  fireEvent.click(screen.getByRole("button", { name: "Generate script" }));
}

beforeEach(() => {
  localStorage.clear();
  vi.useFakeTimers();
  mockedGenerate.mockReset();
});
afterEach(() => vi.useRealTimers());

test("the loading state lasts at least 1.5 s", async () => {
  mockedGenerate.mockResolvedValue(withHook("Fast answer"));
  render(<App />);
  fillAndGenerate();
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1499);
  });
  expect(screen.getByRole("status")).toBeInTheDocument();
  expect(screen.queryByText("Fast answer")).not.toBeInTheDocument();
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1);
  });
  expect(screen.getByText("Fast answer")).toBeInTheDocument();
});

test("a newer request wins over a late older one", async () => {
  const first = deferred<GenerateResponse>();
  const second = deferred<GenerateResponse>();
  mockedGenerate.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
  render(<App />);
  fillAndGenerate();
  fireEvent.click(screen.getByRole("button", { name: "Edit brief" }));
  fillAndGenerate();
  await act(async () => {
    second.resolve(withHook("Answer B"));
    first.resolve(withHook("Answer A"));
    await vi.advanceTimersByTimeAsync(2000);
  });
  expect(screen.getByText("Answer B")).toBeInTheDocument();
  expect(screen.queryByText("Answer A")).not.toBeInTheDocument();
});

test("a finished generation is saved to history", async () => {
  mockedGenerate.mockResolvedValue(withHook("Saved answer"));
  render(<App />); // first load seeds the 5 samples
  expect(loadHistory()).toHaveLength(5);
  fillAndGenerate();
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1500);
  });
  expect(loadHistory()).toHaveLength(6);
  expect(loadHistory()[0].response.variants[0].script.hook.text).toBe("Saved answer");
});
