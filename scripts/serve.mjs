import { createServer } from 'node:http'
import { createReadStream } from 'node:fs'
import { stat } from 'node:fs/promises'
import { resolve, extname, sep } from 'node:path'

const root = resolve('dist')
const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.glb': 'model/gltf-binary', '.wav': 'audio/wav', '.txt': 'text/plain; charset=utf-8' }
const port = Number(process.env.PORT || 4173)
createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost')
    const filename = resolve(root, '.' + decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname))
    if (!filename.startsWith(root + sep) || !(await stat(filename)).isFile()) throw new Error('not found')
    res.writeHead(200, { 'Content-Type': types[extname(filename)] || 'application/octet-stream' })
    createReadStream(filename).pipe(res)
  } catch {
    res.writeHead(404); res.end('Not found')
  }
}).listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}`))
