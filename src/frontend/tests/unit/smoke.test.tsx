// The app boots and shows the brief screen (catches a broken toolchain: Tailwind, aliases, test setup).
import { render, screen } from "@testing-library/react";
import App from "@/App";

test("the app renders the brief screen", () => {
  render(<App />);
  expect(screen.getByRole("button", { name: /generate script/i })).toBeInTheDocument();
});
