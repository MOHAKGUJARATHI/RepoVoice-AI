import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
} from "node:fs";
import path from "node:path";

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

// Serve and bundle @ricky0123/vad-web + onnxruntime-web assets under /vad/
// per https://docs.vad.ricky0123.com/user-guide/bundler/
const VAD_ASSET_PREFIX = "/vad/";
const VAD_FILES = [
  "vad.worklet.bundle.min.js",
  "silero_vad_legacy.onnx",
  "silero_vad_v5.onnx",
  "silero_vad_v6.onnx",
];

function resolveVadSourceDirs(rootDir: string): {
  vadDir: string;
  ortDir: string;
} {
  const vadDir = path.resolve(rootDir, "node_modules/@ricky0123/vad-web/dist");
  const directOrt = path.resolve(rootDir, "node_modules/onnxruntime-web/dist");
  if (existsSync(directOrt)) {
    return { vadDir, ortDir: directOrt };
  }
  const pnpmDir = path.resolve(rootDir, "node_modules/.pnpm");
  if (existsSync(pnpmDir)) {
    const match = readdirSync(pnpmDir).find((entry) =>
      entry.startsWith("onnxruntime-web@"),
    );
    if (match) {
      return {
        vadDir,
        ortDir: path.join(pnpmDir, match, "node_modules/onnxruntime-web/dist"),
      };
    }
  }
  return { vadDir, ortDir: directOrt };
}

function listOrtWasmAssets(ortDir: string): string[] {
  if (!existsSync(ortDir)) return [];
  return readdirSync(ortDir).filter(
    (name) =>
      name.startsWith("ort-wasm") &&
      (name.endsWith(".wasm") || name.endsWith(".mjs")),
  );
}

function mimeTypeFor(filename: string): string {
  if (filename.endsWith(".wasm")) return "application/wasm";
  if (filename.endsWith(".mjs") || filename.endsWith(".js"))
    return "text/javascript";
  return "application/octet-stream";
}

function vadAssetsPlugin(): Plugin {
  let rootDir = process.cwd();
  let outDir = "dist";
  return {
    name: "vad-assets-plugin",
    configResolved(config) {
      rootDir = config.root;
      outDir = config.build.outDir;
    },
    configureServer(server) {
      const { vadDir, ortDir } = resolveVadSourceDirs(rootDir);
      const ortFiles = new Set(listOrtWasmAssets(ortDir));
      const vadFiles = new Set(VAD_FILES);
      server.middlewares.use((req, res, next) => {
        const reqUrl = req.url?.split("?")[0] ?? "";
        if (!reqUrl.startsWith(VAD_ASSET_PREFIX)) {
          next();
          return;
        }
        const filename = path.basename(reqUrl.slice(VAD_ASSET_PREFIX.length));
        const srcPath = vadFiles.has(filename)
          ? path.join(vadDir, filename)
          : ortFiles.has(filename)
            ? path.join(ortDir, filename)
            : "";
        if (!srcPath || !existsSync(srcPath)) {
          next();
          return;
        }
        res.setHeader("Content-Type", mimeTypeFor(filename));
        res.end(readFileSync(srcPath));
      });
    },
    writeBundle() {
      const { vadDir, ortDir } = resolveVadSourceDirs(rootDir);
      const targetDir = path.resolve(rootDir, outDir, "vad");
      mkdirSync(targetDir, { recursive: true });
      for (const file of VAD_FILES) {
        const src = path.join(vadDir, file);
        if (existsSync(src)) copyFileSync(src, path.join(targetDir, file));
      }
      for (const file of listOrtWasmAssets(ortDir)) {
        const src = path.join(ortDir, file);
        if (existsSync(src)) copyFileSync(src, path.join(targetDir, file));
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), vadAssetsPlugin()],
  server: {
    port: 5173,
  },
  test: {
    environment: "jsdom",
    setupFiles: "./src/test-setup.ts",
  },
});
