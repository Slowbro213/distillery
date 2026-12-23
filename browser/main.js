import { centerSquare, decide, openBundle } from "./distillery.js";
import * as ort from "./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs";

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const row = (cells, kind = "td") => {
  const tr = document.createElement("tr");
  for (const text of cells) tr.append(Object.assign(document.createElement(kind), { textContent: text }));
  return tr;
};

/** Compares this browser with the answers stored in the bundle. */
export async function replay(bundle) {
  const { fixtures, tolerance, decisions } = await bundle.fixtures();
  const rows = decisions.map((c) => {
    const got = decide(c.logits, bundle.decision);
    return { file: c.about, ok: got.decision === c.decision && got.reason === c.reason, inputGap: 0, logitGap: 0, decision: got.decision, expected: c.decision, score: got.score };
  });
  for (const f of fixtures) {
    const pixels = await bundle.prepare(await bundle.fixture(f.file));
    const got = await bundle.classify(await bundle.fixture(f.file));
    const want = f.expected[bundle.precision];
    const inputGap = Math.max(...Object.entries(f.input_samples).map(([i, v]) => Math.abs(pixels[i] - v)));
    const logitGap = Math.max(...want.logits.map((v, i) => Math.abs(v - got.logits[i])));
    const kind = f.lossless ? "lossless" : "lossy";
    const logitLimit = bundle.precision === "int8" ? tolerance.browser_logits_int8 : tolerance[`browser_logits_${kind}`];
    const ok = inputGap <= tolerance[`browser_input_${kind}`] && logitGap <= logitLimit && got.decision === want.decision;
    rows.push({ file: f.file, ok, inputGap, logitGap, decision: got.decision, expected: want.decision, score: got.score });
  }
  return rows;
}

/** Warm, one photo at a time. Preprocessing and inference are kept apart. */
export async function measure(bundle, runs = 40, warmup = 5) {
  const { fixtures } = await bundle.fixtures();
  const photo = await bundle.fixture((fixtures.find((f) => /\.jpe?g$/.test(f.file) && !f.file.startsWith("synthetic")) ?? fixtures[0]).file);
  const pre = [], run = [];
  for (let i = 0; i < runs + warmup; i++) {
    const { timing } = await bundle.classify(photo);
    if (i >= warmup) { pre.push(timing.preprocessMs); run.push(timing.inferenceMs); }
  }
  const at = (list, q) => [...list].sort((a, b) => a - b)[Math.min(list.length - 1, Math.floor(q * list.length))];
  const both = (list) => ({ median: +at(list, 0.5).toFixed(2), p95: +at(list, 0.95).toFixed(2) });
  return { browser: navigator.userAgent, backend: "wasm", threads: ort.env.wasm.numThreads, precision: bundle.precision,
    size: bundle.preprocess.size, runs, warmup, preprocessMs: both(pre), inferenceMs: both(run) };
}

try {
  const started = performance.now();
  const bundle = await openBundle(query.get("bundle") ?? "/bundle/", ort, { precision: query.get("precision") ?? undefined, threads: +(query.get("threads") ?? 1) });
  const coldMs = performance.now() - started;
  const names = Object.fromEntries(bundle.manifest.classes.map((c) => [c.id, c.name]));
  window.harness = { bundle, coldMs, refusesNaN: () => { try { decide(bundle.manifest.outputs.map(() => NaN), bundle.decision); return false; } catch (error) { return error.name === "InvalidOutput"; } }, replay: () => replay(bundle), measure: (n) => measure(bundle, n) };
  $("state").textContent = `${bundle.manifest.release} is ready (${bundle.precision}, ${(bundle.downloadBytes / 1e6).toFixed(1)} MB, ${Math.round(coldMs)} ms to load). It knows: ${Object.values(names).join(", ")}.`;
  $("file").disabled = $("replay").disabled = $("speed").disabled = false;
  $("file").onchange = async () => {
    const file = $("file").files[0];
    if (!file) return;
    try {
      const r = await bundle.classify(file);
      const { side, rgba } = await centerSquare(file, bundle.preprocess.max_pixels);
      const full = Object.assign(document.createElement("canvas"), { width: side, height: side });
      full.getContext("2d").putImageData(new ImageData(rgba, side, side), 0, 0);
      $("view").getContext("2d").drawImage(full, 0, 0, 224, 224);
      $("answer").textContent = r.decision === "unknown" ? `Not sure (${r.reason.replace("_", " ")}). Closest: ${names[r.top]}.` : names[r.decision];
      $("scores").replaceChildren(row(["Output", "Score, not a calibrated probability"], "th"),
        ...Object.entries(r.probabilities).sort((a, b) => b[1] - a[1]).map(([k, v]) => row([names[k] ?? "Something else", v.toFixed(3)])),
        row(["Prepare / run", `${r.timing.preprocessMs.toFixed(1)} / ${r.timing.inferenceMs.toFixed(1)} ms`]));
      $("result").hidden = false;
    } catch (error) {
      $("result").hidden = true;
      $("state").textContent = error.message;
    }
  };
  $("replay").onclick = async () => {
    const rows = await replay(bundle);
    $("log").replaceChildren(row(["Fixture", "Result", "Decision", "Largest output difference"], "th"),
      ...rows.map((r) => row([r.file, r.ok ? "matches" : "DIFFERS", r.decision, r.logitGap.toFixed(4)])));
  };
  $("speed").onclick = async () => {
    $("log").replaceChildren(row(["Measuring…"]));
    const m = await measure(bundle);
    $("log").replaceChildren(...Object.entries(m).map(([k, v]) => row([k, typeof v === "object" ? `median ${v.median}, p95 ${v.p95}` : v])));
  };
} catch (error) {
  window.harness = { error: `${error.name}: ${error.message}` };
  $("state").textContent = `This bundle cannot be used. ${error.message}`;
}
