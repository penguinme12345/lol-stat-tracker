import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The production build is served by FastAPI from lol_stat_tracker/web/ui.
// In development, `npm run dev` proxies API calls to the backend on :8000.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    outDir: "../lol_stat_tracker/web/ui",
    emptyOutDir: true,
  },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
  test: {
    environment: "jsdom",
  },
});
