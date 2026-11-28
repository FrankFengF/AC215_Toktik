// GrainBackground: the grain band on the brief screen (spec 5.2), and its fallbacks.
import { render, screen } from "@testing-library/react";
import GrainBackground from "@/components/GrainBackground";

const env = vi.hoisted(() => ({ webgl: true }));
vi.mock("@/lib/env", () => ({ hasWebGL2: () => env.webgl }));

function reduceMotion(on: boolean) {
  window.matchMedia = ((query: string) => ({
    matches: on && query.includes("prefers-reduced-motion"),
    media: query,
    addEventListener() {},
    removeEventListener() {},
  })) as unknown as typeof window.matchMedia;
}

afterEach(() => {
  env.webgl = true;
  reduceMotion(false);
});

test("GrainBackground renders the shader, still under reduced motion", () => {
  const { unmount } = render(<GrainBackground visible />);
  expect(screen.getByTestId("mesh")).toHaveAttribute("data-speed", "0.25");
  unmount();
  reduceMotion(true);
  render(<GrainBackground visible />);
  expect(screen.getByTestId("mesh")).toHaveAttribute("data-speed", "0");
});

test("GrainBackground stops when hidden", () => {
  render(<GrainBackground visible={false} />);
  expect(screen.getByTestId("mesh")).toHaveAttribute("data-speed", "0");
});

test("GrainBackground falls back without WebGL2", () => {
  env.webgl = false;
  render(<GrainBackground visible />);
  expect(screen.getByTestId("grain-fallback")).toBeInTheDocument();
  expect(screen.queryByTestId("mesh")).not.toBeInTheDocument();
});
