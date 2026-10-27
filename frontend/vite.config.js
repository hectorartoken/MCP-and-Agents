import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "/ui/",
  server: {
    allowedHosts: ["terminal.local"],
    proxy: {
      "/agent-api": {
        target: process.env.LANGGRAPH_API_URL || "http://127.0.0.1:2024",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/agent-api/, ""),
      },
    },
  },
});
