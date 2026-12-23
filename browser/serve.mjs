// Serves the harness and one bundle to this computer. A plain file server; it never sees a photo.
//
//   node browser/serve.mjs releases/possessions-v1 [port]
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm", ".png": "image/png", ".jpg": "image/jpeg" };
const home = fileURLToPath(new URL(".", import.meta.url));

export async function serve(bundle, port = 0, host = "127.0.0.1") {
  const roots = { "/bundle/": resolve(bundle), "/": resolve(home) };
  const requests = [];
  const server = createServer(async (request, response) => {
    const path = decodeURIComponent(new URL(request.url, "http://x").pathname);
    const prefix = path.startsWith("/bundle/") ? "/bundle/" : "/";
    const file = resolve(join(roots[prefix], path.slice(prefix.length) || "index.html"));
    const info = file.startsWith(roots[prefix] + sep) ? await stat(file).catch(() => null) : null;
    requests.push({ method: request.method, path, bytes: info?.size ?? 0 });
    // The same kind of policy a careful website uses: this origin only, plus WebAssembly.
    const headers = { "Cache-Control": "no-store", "Content-Security-Policy": "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:" };
    if (request.method !== "GET" || !info?.isFile()) return response.writeHead(404, headers).end("not found");
    response.writeHead(200, { ...headers, "Content-Type": types[extname(file)] ?? "application/octet-stream", "Content-Length": info.size });
    createReadStream(file).pipe(response);
  });
  await new Promise((done) => server.listen(port, host, done));
  return { url: `http://localhost:${server.address().port}/`, requests, close: () => new Promise((done) => { server.close(done); server.closeAllConnections(); }) };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [bundle, port = "8080"] = process.argv.slice(2);
  if (!bundle) { console.error("usage: node browser/serve.mjs BUNDLE [PORT]"); process.exit(2); }
  console.log(`Open ${(await serve(bundle, +port)).url}`);
}
