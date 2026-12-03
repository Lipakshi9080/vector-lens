import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
  },
  build: {
    sourcemap: true,
    rollupOptions: {
      output: {
        manualChunks: {
          plotly: ["react-plotly.js", "plotly.js-gl2d-dist-min"],
          vendor: ["react", "react-dom", "zustand", "@tanstack/react-query"],
        },
      },
    },
  },
});
