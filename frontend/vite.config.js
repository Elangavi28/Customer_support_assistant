import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

function readRootEnv() {
  const envPath = path.resolve(__dirname, "..", ".env");
  const values = {};
  if (!fs.existsSync(envPath)) return values;
  const lines = fs.readFileSync(envPath, "utf-8").split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eqIndex = trimmed.indexOf("=");
    if (eqIndex === -1) continue;
    const key = trimmed.slice(0, eqIndex).trim();
    const val = trimmed.slice(eqIndex + 1).trim();
    values[key] = val;
  }
  return values;
}

const rootEnv = readRootEnv();
const backendUrl = rootEnv.BACKEND_URL || "http://localhost:8000";
const apiKey = rootEnv.API_KEY || "";

export default defineConfig({
  plugins: [react()],
  define: {
    __LANGSMITH_TRACING__: JSON.stringify(
      (rootEnv.LANGSMITH_TRACING || "false").toLowerCase() === "true"
    ),
    __LANGSMITH_PROJECT__: JSON.stringify(
      rootEnv.LANGSMITH_PROJECT || "support-chatbot-memory"
    ),
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: backendUrl,
        changeOrigin: true,
        rewrite: (reqPath) => reqPath.replace(/^\/api/, ""),
        headers: apiKey ? { "X-API-Key": apiKey } : {},
      },
    },
  },
});
