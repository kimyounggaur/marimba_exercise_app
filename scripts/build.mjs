import { cp, mkdir, readFile, writeFile } from 'node:fs/promises'
import { build } from 'esbuild'

await mkdir('dist', { recursive: true })
await cp('public', 'dist', { recursive: true })
await cp('src/style.css', 'dist/style.css')
await build({ entryPoints: ['src/main.js'], bundle: true, format: 'esm', target: 'es2020', outfile: 'dist/app.js', legalComments: 'inline' })
const html = await readFile('src/index.html', 'utf8')
await writeFile('dist/index.html', html)
console.log('Built dist/')
