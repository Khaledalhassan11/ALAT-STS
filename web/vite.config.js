import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const here = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  root: here,
  plugins: [react(), tailwindcss()],
  build: {
    // Served by alat/server.py. The audio worklets and widget.js come from
    // public/ as they are: a worklet is fetched by address inside the audio
    // thread, so it cannot be part of a bundle.
    outDir: resolve(here, "dist"),
    emptyOutDir: true,
    rollupOptions: {
      input: {
        main: resolve(here, "index.html"),
        dashboard: resolve(here, "dashboard.html"),
      },
    },
  },
  server: {
    port: 5173,
    // `npm run dev` talks to the running Python server.
    proxy: {
      "/api": "http://127.0.0.1:7870",
      "/v1/realtime": {
        target: "ws://127.0.0.1:7870",
        ws: true,
        // The server only accepts a socket opened from its own page.
        headers: { origin: "http://127.0.0.1:7870" },
        changeOrigin: true,
      },
    },
  },
});
