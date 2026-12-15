// An editable phrase inside the brief sentence (docs/ms4/frontend_redesign.md 5.4).
// It is a contenteditable <span>, not an <input>: it wraps onto the next line like normal words,
// and its pink background follows each line (box-decoration-break: clone), so long text never
// makes a box grow taller. One line of meaning: Enter ends editing, pasted line breaks become spaces.
// On phones and tablets it is a plain <input> instead (TouchField below): iPhones could not type
// into the span.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { COUNTER_FROM } from "@/lib/options";
import { fitInsert, normalizeText } from "@/lib/text";
import { cn } from "@/lib/utils";

interface Props {
  value: string;
  onChange: (text: string) => void;
  label: string; // accessible name, e.g. "Product"
  placeholder: string; // shown in pink-grey while empty
  max: number; // character limit
  onCounter?: (label: string | null) => void; // "183 / 200" near the limit, else null
  autoFocus?: boolean;
  onBlur?: (text: string) => void;
  className?: string;
}

// True on phones and tablets: the main pointer is a finger.
const TOUCH_QUERY = "(pointer: coarse)";

export default function InlineField(props: Props) {
  // Typing into the contenteditable span did nothing on iPhones (Safari and Chrome, showcase day
  // 2026-12-14), so touch devices get an <input>, which every on-screen keyboard can type into.
  // Read once: the main pointer does not change while the page is open.
  const [touch] = useState(() => window.matchMedia(TOUCH_QUERY).matches);
  return touch ? <TouchField {...props} /> : <SpanField {...props} />;
}

// ---- 1. Touch devices: a one-line <input> ----
// It does not wrap onto the next line like the span: longer text scrolls inside it.
// Size: an <input> does not grow with its text, so it sits in a one-cell grid together with an
// invisible copy of the text (the wrapper's ::after, from data-text). The copy gives the cell the
// width of the text, the input fills the cell. The line height is set here (1.2) because an
// input's box is as tall as its line, and the sentence's lines are 1.9 tall.
function TouchField({
  value,
  onChange,
  label,
  placeholder,
  max,
  onCounter,
  autoFocus,
  onBlur,
  className,
}: Props) {
  const ref = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (autoFocus) ref.current?.focus();
  }, [autoFocus]);

  return (
    <span
      data-text={value || placeholder}
      className={cn(
        // one cell, never wider than the line
        "inline-grid max-w-full grid-cols-[minmax(0,1fr)] align-baseline leading-[1.2]",
        // the invisible copy: same font and padding as the input, plus room for the caret
        "after:invisible after:overflow-hidden after:py-[.12em] after:pr-[.5em] after:pl-[.4em] after:font-semibold after:whitespace-pre after:content-[attr(data-text)] after:[grid-area:1/1]",
      )}
    >
      <input
        ref={ref}
        type="text"
        aria-label={label}
        value={value}
        placeholder={placeholder}
        maxLength={max} // the browser keeps typing and pasting within the limit
        size={1} // the grid cell sets the width, not this
        enterKeyHint="done" // the keyboard's Enter key reads "done"
        autoComplete="off"
        spellCheck={false}
        onChange={(e) => {
          const text = e.currentTarget.value;
          onChange(text);
          onCounter?.(text.length >= max - COUNTER_FROM ? `${text.length} / ${max}` : null);
        }}
        onKeyDown={(e) => {
          // Enter ends editing instead of submitting the form, except while an input method is composing
          if (e.key === "Enter" && !e.nativeEvent.isComposing) {
            e.preventDefault();
            e.currentTarget.blur();
          }
        }}
        onBlur={(e) => {
          // one line, without spaces at the ends
          const text = normalizeText(e.currentTarget.value).slice(0, max);
          onChange(text);
          onCounter?.(null);
          onBlur?.(text);
        }}
        className={cn(
          "w-full min-w-0 rounded-[10px] bg-pill px-[.4em] py-[.12em] font-semibold caret-brand outline-none transition-[background-color,box-shadow] [grid-area:1/1]",
          // empty: white with a dashed pink outline and the placeholder
          "placeholder:font-medium placeholder:text-pill-placeholder",
          "placeholder-shown:bg-white placeholder-shown:outline-[1.5px] placeholder-shown:outline-dashed placeholder-shown:outline-pill-dash",
          // focused: white with a raspberry outline and ring
          "focus:bg-white focus:outline-none focus:shadow-[0_0_0_1.5px_var(--color-brand),0_0_0_5px_rgba(185,35,82,.14)]",
          className,
        )}
      />
    </span>
  );
}

// ---- 2. Mouse and keyboard: the contenteditable <span> ----
function SpanField({
  value,
  onChange,
  label,
  placeholder,
  max,
  onCounter,
  autoFocus,
  onBlur,
  className,
}: Props) {
  const ref = useRef<HTMLSpanElement>(null);
  // the native listener below is bound once, so it reads the latest props from here
  // (updated after each render; refs must not be written during render)
  const latest = useRef({ onChange, onCounter, max });
  useLayoutEffect(() => {
    latest.current = { onChange, onCounter, max };
  });

  // The span is uncontrolled: React never re-renders its text while the user types (that would
  // move the caret). Text is written only when `value` changes from outside (e.g. opening History).
  useEffect(() => {
    const el = ref.current;
    if (el && el.textContent !== value) el.textContent = value;
  }, [value]);

  useEffect(() => {
    if (autoFocus) ref.current?.focus();
  }, [autoFocus]);

  // Typing past the limit: keep the part that fits. This must be the DOM `beforeinput` event
  // (React's onBeforeInput is a different, synthetic event), so it is added by hand.
  useEffect(() => {
    const el = ref.current!;
    const handler = (e: InputEvent) => {
      // Chinese / Japanese input methods: composition cannot be cancelled, so leave it alone
      // (cutting here would insert the text twice); blur cuts anything over the limit instead.
      if (e.isComposing) return;
      if (e.inputType === "insertParagraph" || e.inputType === "insertLineBreak") {
        e.preventDefault(); // no new lines
        return;
      }
      if (!e.inputType.startsWith("insert") || e.inputType === "insertFromPaste") return; // paste: onPaste
      const data = e.data ?? "";
      const fitted = fitInsert(el.textContent ?? "", selectedLength(el), data, latest.current.max);
      if (fitted.length < data.length) {
        e.preventDefault();
        if (fitted) insertAtCaret(el, fitted);
        report(el, latest.current);
      }
    };
    el.addEventListener("beforeinput", handler);
    return () => el.removeEventListener("beforeinput", handler);
  }, []);

  return (
    <span
      ref={ref}
      role="textbox"
      aria-label={label}
      contentEditable="plaintext-only"
      suppressContentEditableWarning
      tabIndex={0}
      spellCheck={false}
      data-placeholder={placeholder}
      onInput={(e) => report(e.currentTarget, latest.current)}
      onPaste={(e) => {
        e.preventDefault(); // insert plain text ourselves: one line, within the limit
        const el = e.currentTarget;
        const fitted = fitInsert(
          el.textContent ?? "",
          selectedLength(el),
          e.clipboardData.getData("text/plain"),
          max,
        );
        if (fitted) insertAtCaret(el, fitted);
        report(el, latest.current);
      }}
      onKeyDown={(e) => {
        // Enter ends editing, except while an input method is composing: there it picks the text
        if (e.key === "Enter" && !e.nativeEvent.isComposing) {
          e.preventDefault();
          e.currentTarget.blur();
        }
      }}
      onBlur={(e) => {
        // one line, and never over the limit (dropped or composed text can get past the checks above)
        const text = normalizeText(e.currentTarget.textContent ?? "").slice(0, max);
        e.currentTarget.textContent = text;
        onChange(text);
        onCounter?.(null);
        onBlur?.(text);
      }}
      className={cn(
        "rounded-[10px] bg-pill px-[.4em] py-[.12em] font-semibold caret-brand outline-none transition-[background-color,box-shadow]",
        "[box-decoration-break:clone] [-webkit-box-decoration-break:clone] [overflow-wrap:anywhere]",
        "hover:bg-pill-hover",
        // empty: white with a dashed pink outline and the placeholder
        "empty:bg-white empty:outline-[1.5px] empty:outline-dashed empty:outline-pill-dash",
        "empty:before:font-medium empty:before:text-pill-placeholder empty:before:content-[attr(data-placeholder)]",
        // focused: white with a raspberry outline and ring on every line
        "focus:bg-white focus:outline-none focus:shadow-[0_0_0_1.5px_var(--color-brand),0_0_0_5px_rgba(185,35,82,.14)]",
        className,
      )}
    />
  );
}

// Tell the parent the current text and, near the limit, the counter label.
function report(
  el: HTMLElement,
  { onChange, onCounter, max }: { onChange: Props["onChange"]; onCounter?: Props["onCounter"]; max: number },
) {
  if (el.textContent !== "" && el.textContent?.trim() === "") el.textContent = ""; // so :empty shows the placeholder
  const text = el.textContent ?? "";
  onChange(text);
  onCounter?.(text.length >= max - COUNTER_FROM ? `${text.length} / ${max}` : null);
}

// How many characters of this field are selected (they get replaced by what is typed or pasted).
function selectedLength(el: HTMLElement): number {
  const sel = window.getSelection();
  return sel && sel.rangeCount > 0 && el.contains(sel.anchorNode) ? sel.toString().length : 0;
}

// Put text at the caret (or at the end if the caret is elsewhere) and move the caret after it.
// Uses the Selection/Range API; document.execCommand is deprecated.
function insertAtCaret(el: HTMLElement, text: string) {
  const sel = window.getSelection();
  let range: Range;
  if (sel && sel.rangeCount > 0 && el.contains(sel.getRangeAt(0).commonAncestorContainer)) {
    range = sel.getRangeAt(0);
  } else {
    range = document.createRange();
    range.selectNodeContents(el);
    range.collapse(false);
  }
  range.deleteContents();
  const node = document.createTextNode(text);
  range.insertNode(node);
  range.setStartAfter(node);
  range.collapse(true);
  sel?.removeAllRanges();
  sel?.addRange(range);
  el.normalize(); // merge adjacent text nodes
}
