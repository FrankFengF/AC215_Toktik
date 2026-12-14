// InlineField: the editable span in the brief sentence (docs/ms4/frontend_redesign.md 5.4).
// jsdom cannot type into contenteditable, so these tests fire the DOM events a browser fires.
import { createEvent, fireEvent, render, screen } from "@testing-library/react";
import InlineField from "@/components/InlineField";

function setup(props: Partial<Parameters<typeof InlineField>[0]> = {}) {
  const onChange = vi.fn();
  const onCounter = vi.fn();
  const onBlur = vi.fn();
  const utils = render(
    <InlineField
      value=""
      label="Product"
      placeholder="your product"
      max={200}
      onChange={onChange}
      onCounter={onCounter}
      onBlur={onBlur}
      {...props}
    />,
  );
  const field = screen.getByRole("textbox", { name: "Product" });
  return { field, onChange, onCounter, onBlur, ...utils };
}

// what a browser does when the user types: the text changes, then an `input` event fires
function typeText(field: HTMLElement, text: string) {
  field.textContent = (field.textContent ?? "") + text;
  fireEvent.input(field);
}

test("typing reports text up", () => {
  const { field, onChange } = setup();
  typeText(field, "Brewly");
  expect(onChange).toHaveBeenLastCalledWith("Brewly");
});

test("Enter ends editing instead of adding a line", () => {
  const { field } = setup({ value: "abc" });
  field.focus();
  expect(document.activeElement).toBe(field);
  const notCancelled = fireEvent.keyDown(field, { key: "Enter" });
  expect(notCancelled).toBe(false); // default (new line) prevented
  expect(field.textContent).toBe("abc");
  expect(document.activeElement).not.toBe(field);
});

test("pasting multi-line text inserts one line, cut to the limit", () => {
  const { field, onChange } = setup({ max: 10 });
  const paste = createEvent.paste(field);
  Object.defineProperty(paste, "clipboardData", { value: { getData: () => "first line\nsecond line" } });
  fireEvent(field, paste);
  expect(paste.defaultPrevented).toBe(true);
  expect(field.textContent).toBe("first line");
  expect(onChange).toHaveBeenLastCalledWith("first line");
});

test("typing past the limit keeps only the part that fits", () => {
  const { field } = setup({ value: "x".repeat(198) });
  const ev = new InputEvent("beforeinput", {
    inputType: "insertText",
    data: "abcd",
    bubbles: true,
    cancelable: true,
  });
  field.dispatchEvent(ev);
  expect(ev.defaultPrevented).toBe(true);
  expect(field.textContent).toBe("x".repeat(198) + "ab");
});

test("the counter shows only near the limit", () => {
  const near = setup({ value: "x".repeat(179) });
  typeText(near.field, "y");
  expect(near.onCounter).toHaveBeenLastCalledWith("180 / 200");
  near.unmount();

  const far = setup({ value: "x".repeat(150) });
  typeText(far.field, "y");
  expect(far.onCounter).toHaveBeenLastCalledWith(null);
});

test("blur collapses whitespace", () => {
  const { field, onChange, onBlur } = setup({ value: "a  b " });
  fireEvent.blur(field);
  expect(field.textContent).toBe("a b");
  expect(onChange).toHaveBeenLastCalledWith("a b");
  expect(onBlur).toHaveBeenLastCalledWith("a b");
});

test("a value changed from outside replaces the text", () => {
  const { field, rerender } = setup({ value: "Old" });
  expect(field.textContent).toBe("Old");
  rerender(
    <InlineField value="New" label="Product" placeholder="your product" max={200} onChange={() => {}} />,
  );
  expect(field.textContent).toBe("New");
});

test("it is labelled and shows its placeholder when empty", () => {
  const { field } = setup();
  expect(field).toHaveAttribute("data-placeholder", "your product");
  expect(field).toHaveAttribute("contenteditable", "plaintext-only");
});

test("Enter while composing (Chinese/Japanese input) commits the composition, it does not end editing", () => {
  const { field } = setup({ value: "abc" });
  field.focus();
  const notCancelled = fireEvent.keyDown(field, { key: "Enter", isComposing: true });
  expect(notCancelled).toBe(true); // the input method needs this Enter
  expect(document.activeElement).toBe(field);
});

test("composition input near the limit is left to the browser", () => {
  const { field } = setup({ value: "x".repeat(199) });
  const ev = new InputEvent("beforeinput", {
    inputType: "insertCompositionText",
    data: "ab",
    isComposing: true,
    bubbles: true,
    cancelable: true,
  });
  field.dispatchEvent(ev);
  expect(ev.defaultPrevented).toBe(false); // composition cannot be cancelled; inserting too would duplicate it
  expect(field.textContent).toBe("x".repeat(199));
});

test("blur cuts text that got past the limit (dropped or composed text)", () => {
  const { field, onChange } = setup({ max: 10 });
  field.textContent = "0123456789abcde"; // e.g. a drag-and-drop the limit did not see
  fireEvent.blur(field);
  expect(field.textContent).toBe("0123456789");
  expect(onChange).toHaveBeenLastCalledWith("0123456789");
});

// ---- On phones and tablets the field is a plain <input> ----
// Typing into the contenteditable span did nothing on iPhones (Safari and Chrome, 2026-12-14),
// so touch devices get an <input>, which every on-screen keyboard can type into.
describe("on a touch device", () => {
  const original = window.matchMedia;
  beforeEach(() => {
    // the only media query that matches: the main pointer is a finger
    window.matchMedia = ((query: string) => ({
      matches: query === "(pointer: coarse)",
      media: query,
      addEventListener() {},
      removeEventListener() {},
    })) as unknown as typeof window.matchMedia;
  });
  afterEach(() => {
    window.matchMedia = original;
  });

  test("the field is a plain input with the placeholder and the limit", () => {
    const { field } = setup();
    expect(field.tagName).toBe("INPUT");
    expect(field).toHaveAttribute("placeholder", "your product");
    expect(field).toHaveAttribute("maxlength", "200");
  });

  test("the box is sized by its text, or by the placeholder while empty", () => {
    // the input's wrapper holds an invisible copy of the text (data-text) that sets the width
    const { field, rerender } = setup();
    expect(field.parentElement).toHaveAttribute("data-text", "your product");
    rerender(
      <InlineField value="Brewly" label="Product" placeholder="your product" max={200} onChange={() => {}} />,
    );
    expect(field.parentElement).toHaveAttribute("data-text", "Brewly");
  });

  test("typing reports text up", () => {
    const { field, onChange } = setup();
    fireEvent.change(field, { target: { value: "Brewly" } });
    expect(onChange).toHaveBeenLastCalledWith("Brewly");
  });

  test("Enter ends editing and does not submit the form", () => {
    const { field } = setup({ value: "abc" });
    field.focus();
    const notCancelled = fireEvent.keyDown(field, { key: "Enter" });
    expect(notCancelled).toBe(false); // default (submit the form) prevented
    expect(document.activeElement).not.toBe(field);
  });

  test("blur collapses whitespace", () => {
    const { field, onChange, onBlur } = setup({ value: "a  b " });
    fireEvent.blur(field);
    expect(onChange).toHaveBeenLastCalledWith("a b");
    expect(onBlur).toHaveBeenLastCalledWith("a b");
  });

  test("the counter shows only near the limit", () => {
    const { field, onCounter } = setup({ value: "x".repeat(179) });
    fireEvent.change(field, { target: { value: "x".repeat(180) } });
    expect(onCounter).toHaveBeenLastCalledWith("180 / 200");
  });
});
