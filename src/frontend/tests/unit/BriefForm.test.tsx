// BriefForm: the brief as one sentence (docs/ms4/frontend_redesign.md 5.4) and what it sends.
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import BriefForm from "@/components/BriefForm";
import { EMPTY_BRIEF } from "@/lib/brief";
import type { Brief } from "@/types";

function Form({
  start = EMPTY_BRIEF,
  onSubmit = () => {},
}: {
  start?: Brief;
  onSubmit?: (b: Brief) => void;
}) {
  const [brief, setBrief] = useState(start);
  return <BriefForm brief={brief} onChange={setBrief} onSubmit={onSubmit} />;
}

// a browser changes the text, then fires `input`
function typeInto(name: string, text: string) {
  const field = screen.getByRole("textbox", { name });
  field.textContent = (field.textContent ?? "") + text;
  fireEvent.input(field);
}

test("the sentence becomes the right Brief", async () => {
  const user = userEvent.setup();
  const onSubmit = vi.fn();
  render(<Form onSubmit={onSubmit} />);
  typeInto("Product", "Brewly");
  typeInto("Audience", "students");
  await user.click(screen.getByRole("combobox", { name: "Length: 30-second" }));
  await user.click(screen.getByRole("option", { name: /60-second/ }));
  await user.click(screen.getByRole("combobox", { name: "Tone: playful" }));
  await user.click(screen.getByRole("option", { name: /bold/ }));
  await user.click(screen.getByRole("combobox", { name: "Ranked by: shares" }));
  await user.click(screen.getByRole("option", { name: /comments/ }));
  await user.type(screen.getByLabelText(/Anything it must say/), "x");
  await user.click(screen.getByRole("button", { name: "Generate script" }));
  expect(onSubmit).toHaveBeenCalledWith({
    product: "Brewly",
    target_audience: "students",
    length_s: 60,
    tone: "bold",
    tone_custom: null,
    optimize_for: "comments",
    product_details: "x",
  });
});

test("Generate is disabled until there is a product", () => {
  render(<Form />);
  const generate = screen.getByRole("button", { name: "Generate script" });
  expect(generate).toBeDisabled();
  typeInto("Product", "x");
  expect(generate).toBeEnabled();
});

test("the counter appears next to the hint near the limit", () => {
  render(<Form start={{ ...EMPTY_BRIEF, product: "x".repeat(179) }} />);
  expect(screen.queryByText("180 / 200")).not.toBeInTheDocument();
  typeInto("Product", "y");
  expect(screen.getByText("180 / 200")).toBeInTheDocument();
  expect(screen.getByText(/to change it/)).toBeInTheDocument();
});

test("the sentence reads 'ranked by', not 'written to get more'", () => {
  render(<Form />);
  expect(document.body.textContent).toMatch(/ranked by/);
  expect(document.body.textContent).not.toMatch(/written to get/);
});
