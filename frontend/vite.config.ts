import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs on :8000; in Docker nginx proxies /api to the backend.
export default defineConfig({
  plugins: [react()],
  base: "./", // relative asset URLs; index.html sets <base> (works behind proxies)
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
});
