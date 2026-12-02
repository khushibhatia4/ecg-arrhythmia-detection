import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server on 5173; proxy /api to the FastAPI backend on 8000 so the
// frontend can call it without CORS fuss during development.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
