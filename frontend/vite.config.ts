import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig, loadEnv } from 'vite';

// Dev server proxies the API and Socket.io so the browser talks to ONE origin.
// That keeps CORS simple and lets a single HTTPS certificate cover LAN testing.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const https =
    env.VITE_HTTPS_KEY && env.VITE_HTTPS_CERT
      ? { key: readFileSync(env.VITE_HTTPS_KEY), cert: readFileSync(env.VITE_HTTPS_CERT) }
      : undefined;
  return {
    plugins: [react(), tailwindcss()],
    server: {
      port: 5173,
      https,
      // allow importing ../shared/feature_spec.json (single source of truth with Python)
      fs: { allow: [fileURLToPath(new URL('..', import.meta.url))] },
      proxy: {
        '/api': { target: env.BACKEND_URL || 'http://127.0.0.1:8000', changeOrigin: true },
        '/socket.io': { target: env.SIGNALING_URL || 'http://127.0.0.1:4000', ws: true, changeOrigin: false },
      },
    },
    preview: {
      port: 4173,
      proxy: {
        '/api': { target: env.BACKEND_URL || 'http://127.0.0.1:8000', changeOrigin: true },
        '/socket.io': { target: env.SIGNALING_URL || 'http://127.0.0.1:4000', ws: true },
      },
    },
    // onnxruntime-web locates its wasm at runtime; pre-bundling breaks that.
    optimizeDeps: { exclude: ['onnxruntime-web'] },
    worker: { format: 'es' },
    build: {
      target: 'es2022',
      chunkSizeWarningLimit: 900,
      rollupOptions: {
        output: {
          manualChunks(id: string) {
            if (id.includes('@mediapipe')) return 'mediapipe';
            if (id.includes('socket.io') || id.includes('engine.io')) return 'socketio';
            if (id.includes('node_modules/react') || id.includes('react-router')) return 'react';
            return undefined;
          },
        },
      },
    },
  };
});
