import { globSync, rmSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig } from 'vite'

// Le bloc d'essai (models-test) ne part pas en ligne, sauf KRUT_TEST=1. Les verrous de l'assemblage (*.lock) non plus.
let out = ''

export default defineConfig({
  base: './',
  build: { target: 'es2022', chunkSizeWarningLimit: 1200 },
  worker: { format: 'es' },
  plugins: [
    {
      name: 'sans-essais',
      configResolved(c) {
        out = resolve(c.root, c.build.outDir)
      },
      closeBundle() {
        if (!process.env.KRUT_TEST) rmSync(resolve(out, 'models-test'), { recursive: true, force: true })
        for (const f of globSync('models/**/*.lock', { cwd: out })) rmSync(resolve(out, f))
      },
    },
  ],
})
