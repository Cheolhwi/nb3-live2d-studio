import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  worker: {
    format: 'es',
  },
  server: {
    watch: {
      // Prevent Vite/Tailwind from triggering page reloads when the local NB3 backend
      // writes generated hand-swap PNGs, rig.json updates, or temporary job files.
      ignored: [
        '**/public/model/**',
        '**/public/models/**',
        '**/.jobs/**',
      ],
    },
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8787',
        changeOrigin: true,
      },
    },
  },
});
