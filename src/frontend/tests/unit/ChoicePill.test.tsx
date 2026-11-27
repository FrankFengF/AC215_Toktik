// ChoicePill (pink pill + our own menu) and ToneField (tone pill, or the tone in your own words).
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import ChoicePill from "@/components/ChoicePill";
import ToneField from "@/components/ToneField";
import { LENGTH_OPTIONS } from "@/lib/options";
import type { LengthS, Tone } from "@/types";

function Length({ onChange }: { onChange: (v: LengthS) => void }) {
  const [v, setV] = useState<LengthS>(30);
  return (
    <ChoicePill
      label="Length"
      value={v}
      options={LENGTH_OPTIONS}
      onChange={(x) => {
        setV(x);
        onChange(x);
      }}
    />
  );
}

test("picking an option calls onChange with its value", async () => {
  const user = userEvent.setup();
  const onChange = vi.fn();
  render(<Length onChange={onChange} />);
  await user.click(screen.getByRole("combobox", { name: "Length: 30-second" }));
  await user.click(screen.getByRole("option", { name: /60-second/ }));
  expect(onChange).toHaveBeenCalledWith(60);
  expect(screen.getByRole("combobox", { name: "Length: 60-second" })).toBeInTheDocument();
});

test("each option shows its hint and the selected one is marked", async () => {
  const user = userEvent.setup();
  render(<Length onChange={() => {}} />);
  await user.click(screen.getByRole("combobox", { name: "Length: 30-second" }));
  const listbox = screen.getByRole("listbox");
  expect(within(listbox).getByText("One idea, fast")).toBeInTheDocument();
  expect(screen.getByRole("option", { name: /30-second/ })).toHaveAttribute("aria-selected", "true");
  expect(screen.getByRole("option", { name: /15-second/ })).toHaveAttribute("aria-selected", "false");
});

test("keyboard: Enter opens, arrows move, Enter picks, Escape closes", async () => {
  const user = userEvent.setup();
  const onChange = vi.fn();
  render(<Length onChange={onChange} />);
  const pill = screen.getByRole("combobox", { name: "Length: 30-second" });
  pill.focus();
  await user.keyboard("{Enter}");
  expect(screen.getByRole("listbox")).toBeInTheDocument();
  await user.keyboard("{ArrowDown}{Enter}");
  expect(onChange).toHaveBeenLastCalledWith(60);
  const pill60 = screen.getByRole("combobox", { name: "Length: 60-second" });
  pill60.focus();
  await user.keyboard("{Enter}");
  expect(screen.getByRole("listbox")).toBeInTheDocument();
  await user.keyboard("{Escape}");
  expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  expect(document.activeElement).toBe(screen.getByRole("combobox", { name: "Length: 60-second" }));
});

function Tones({ start, onChange }: { start: Tone; onChange: (t: Tone, c: string | null) => void }) {
  const [state, setState] = useState<{ tone: Tone; custom: string | null }>({ tone: start, custom: null });
  return (
    <ToneField
      tone={state.tone}
      toneCustom={state.custom}
      onChange={(tone, custom) => {
        setState({ tone, custom });
        onChange(tone, custom);
      }}
    />
  );
}

test("ToneField: describing your own tone sends tone 'custom' with the text", async () => {
  const user = userEvent.setup();
  const onChange = vi.fn();
  render(<Tones start="playful" onChange={onChange} />);
  await user.click(screen.getByRole("combobox", { name: "Tone: playful" }));
  await user.click(screen.getByRole("option", { name: /Describe your own/ }));
  const field = screen.getByRole("textbox", { name: "Tone, in your words" });
  field.textContent = "deadpan";
  fireEvent.input(field);
  expect(onChange).toHaveBeenLastCalledWith("custom", "deadpan");
});

test("ToneField: leaving the custom text empty restores the previous tone", async () => {
  const user = userEvent.setup();
  const onChange = vi.fn();
  render(<Tones start="bold" onChange={onChange} />);
  await user.click(screen.getByRole("combobox", { name: "Tone: bold" }));
  await user.click(screen.getByRole("option", { name: /Describe your own/ }));
  fireEvent.blur(screen.getByRole("textbox", { name: "Tone, in your words" }));
  expect(onChange).toHaveBeenLastCalledWith("bold", null);
  expect(screen.getByRole("combobox", { name: "Tone: bold" })).toBeInTheDocument();
});
