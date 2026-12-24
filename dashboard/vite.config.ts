import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

const DEFAULT_HF_ORIGIN = "https://cmd-hmn-atmos.hf.space";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  const target = (env.HF_SPACE_URL?.trim() || DEFAULT_HF_ORIGIN).replace(
    /\/$/,
    "",
  );
  const token = (env.HF_TOKEN ?? "").trim();
  const proxy = {
    target,
    changeOrigin: true,
    secure: true,
    ...(token ? { headers: { Authorization: `Bearer ${token}` } } : {}),
  };

  return {
    plugins: [react()],
    build: {
      // Keep Vite's hashed JS/CSS out of /assets so backend /assets/* can be
      // proxied on Vercel without colliding with the built app.
      assetsDir: "static",
    },
    server: {
      port: 5173,
      proxy: {
        "/api": { ...proxy },
        "/assets": { ...proxy },
      },
    },
  };
});
