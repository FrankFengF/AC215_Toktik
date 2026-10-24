// Vite config. `npm run dev` serves on :5173 (allowed by the API's CORS_ORIGINS);
// the Docker image serves the built files with nginx on :3000.
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
});
