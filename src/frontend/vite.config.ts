// Vite config. `npm run dev` serves on :5173 (allowed by the API's CORS_ORIGINS);
// the Docker image serves the built files with nginx on :3000.
// The `test` block configures Vitest (`npm test`), which reuses this file.
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    // `@/components/...` instead of long relative paths (shadcn/ui expects this alias)
    alias: { "@": path.resolve(import.meta.dirname, "src") },
  },
  server: { port: 5173 },
  test: {
    environment: "jsdom", // a fake browser DOM for component tests
    globals: true, // test(), expect(), vi without imports
    setupFiles: ["./tests/setup.ts"], // mocks the WebGL shader, adds jest-dom matchers
    include: ["tests/**/*.test.{ts,tsx}"],
  },
});
