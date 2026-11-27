// Vitest setup, run before every test file (vite.config.ts `test.setupFiles`).
import "@testing-library/jest-dom/vitest"; // toBeInTheDocument(), toBeDisabled(), ...
import { createElement } from "react";
import { vi } from "vitest";

// 1. The grain effects draw with WebGL, which jsdom does not have. Tests replace the shader with a
//    plain div that exposes the props they check (speed 0 = frozen).
vi.mock("@paper-design/shaders-react", () => ({
  MeshGradient: (props: { speed?: number }) =>
    createElement("div", { "data-testid": "mesh", "data-speed": String(props.speed) }),
}));
// jsdom has no WebGL either, so by default tests act as if the browser had WebGL2
// (tests of the fallback mock "@/lib/env" themselves).
vi.mock("@/lib/env", () => ({ hasWebGL2: () => true }));

// 2. jsdom has no matchMedia; components ask it for prefers-reduced-motion.
//    Tests that need "reduce" override window.matchMedia themselves.
Object.defineProperty(window, "matchMedia", {
  writable: true,
  value: (query: string) => ({
    matches: false,
    media: query,
    addEventListener() {},
    removeEventListener() {},
  }),
});

// 3. Radix menus (shadcn Select) call pointer-capture and scrollIntoView, which jsdom lacks.
Element.prototype.hasPointerCapture = () => false;
Element.prototype.setPointerCapture = () => {};
Element.prototype.releasePointerCapture = () => {};
Element.prototype.scrollIntoView = () => {};
