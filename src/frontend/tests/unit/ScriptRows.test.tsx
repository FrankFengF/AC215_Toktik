// ScriptRows: long, unbroken text (a 200-character product becomes one long hashtag) must wrap
// instead of pushing the page sideways. jsdom cannot measure layout, so this pins the two rules
// that prevent it; the browser check confirms no horizontal scroll.
import { render, screen } from "@testing-library/react";
import ScriptRows from "@/components/ScriptRows";
import { script } from "../fixtures/responses";

test("long unbroken hashtags and lines can wrap inside their column", () => {
  const tag = "#" + "brewlycoldbrewstarterkit".repeat(6);
  render(<ScriptRows script={{ ...script, hashtags: [tag] }} />);
  const note = screen.getByText(tag);
  expect(note.className).toMatch(/overflow-wrap:anywhere/); // may break inside a word
  const row = note.closest("div.grid") as HTMLElement;
  expect(row.className).toMatch(/minmax\(0,1fr\)/); // the text column may shrink below its content
});
