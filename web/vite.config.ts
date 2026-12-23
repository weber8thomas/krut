import { rmSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig } from 'vite'

// Le bloc d'essai (models-test) ne part pas en ligne, sauf KRUT_TEST=1.
export default defineConfig({
  base: './',
  build: { target: 'es2022', chunkSizeWarningLimit: 1200 },
  worker: { format: 'es' },
  plugins: [
    {
      name: 'sans-essais',
      closeBundle() {
        if (!process.env.KRUT_TEST) rmSync(resolve(import.meta.dirname, 'dist/models-test'), { recursive: true, force: true })
      },
    },
  ],
})
