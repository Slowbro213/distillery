// Reads a Distillery bundle and classifies a photo on this device. No dependencies apart from
// the onnxruntime-web module you pass in, and no knowledge of any website.
//
//   import * as ort from "./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs";
//   const bundle = await openBundle("/bundle/", ort);
//   const { decision } = await bundle.classify(file);   // a class ID, or "unknown"

const SCHEMA = 1;
const BACKGROUND = "__background__";
const REQUIRED = ["model.onnx", "preprocess.json", "decision.json", "fixtures/index.json"];

export class InvalidBundle extends Error { name = "InvalidBundle"; }
export class UnreadableImage extends Error { name = "UnreadableImage"; }
/** The model returned something that is not a score. Never treat this as "unknown". */
export class InvalidOutput extends Error { name = "InvalidOutput"; }

const fail = (message) => { throw new InvalidBundle(message); };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

async function download(base, name, signal) {
  if (name.startsWith("/") || name.split("/").includes("..") || name.includes("\\")) fail(`${name}: points outside the bundle`);
  let response;
  try {
    response = await fetch(new URL(name, base), { signal });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    fail(`${name}: could not be downloaded`);
  }
  if (!response.ok) fail(`${name}: missing (${response.status})`);
  return response.arrayBuffer();
}

function parse(name, bytes) {
  let value;
  try {
    value = JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    fail(`${name}: not valid JSON`);
  }
  if (value?.schema_version !== SCHEMA) fail(`${name}: schema version ${value?.schema_version}, this code reads ${SCHEMA}`);
  return value;
}

async function verified(base, manifest, name, signal) {
  const entry = manifest.files?.[name] ?? fail(`${name}: not listed in manifest.json`);
  const bytes = await download(base, name, signal);
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const hex = Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("");
  if (bytes.byteLength !== entry.bytes || hex !== entry.sha256) fail(`${name}: does not match its digest`);
  return bytes;
}

function checkContract(manifest, preprocess, decision) {
  const ids = manifest.classes.map((c) => c.id);
  if (new Set(ids).size !== ids.length || ids.includes("unknown")) fail("class IDs must be unique, and 'unknown' is reserved");
  if (manifest.classes.some((c, i) => c.index !== i)) fail("class indexes must follow the output order");
  if (!same(manifest.outputs, ids) && !same(manifest.outputs, [...ids, BACKGROUND])) fail("outputs do not match the class order");
  if (!same(manifest.outputs, decision.outputs)) fail("decision.json lists the outputs in a different order than manifest.json");
  if (decision.background_output !== (manifest.outputs.includes(BACKGROUND) ? BACKGROUND : null)) fail("the files disagree about the background output");
  if (!same(manifest.model.input.shape, [1, 3, preprocess.size, preprocess.size])) fail("preprocess.json produces a different size than the model accepts");
  if (!same(manifest.model.output.shape, [1, manifest.outputs.length])) fail("output shape does not match the outputs");
  // Refuse any recipe this code does not implement, rather than approximate it.
  const known = { orientation: "apply_exif", color: "rgb_ignore_profile", alpha: "composite_over_white", frame: "first",
    crop: "center_square", interpolation: "triangle_antialiased", layout: "NCHW", rounding: "none" };
  for (const [key, value] of Object.entries(known)) if (preprocess[key] !== value) fail(`preprocess.json: ${key} ${preprocess[key]} is not supported`);
  if (decision.transform !== "softmax" || decision.accept_when !== "score >= threshold" || decision.ties !== "unknown") fail("decision.json: unsupported rule");
  if (!["probability", "margin"].includes(decision.rule)) fail(`decision.json: rule ${decision.rule} is not supported`);
  if (!(decision.threshold >= 0 && decision.threshold <= 1) || !(decision.temperature > 0)) fail("decision.json: threshold or temperature out of range");
}

/** The centred square of a photo as RGB bytes: upright, first frame, transparency over white. */
export async function centerSquare(source, maxPixels) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(source, { imageOrientation: "from-image", premultiplyAlpha: "none", colorSpaceConversion: "none" });
  } catch {
    throw new UnreadableImage("This file is not a picture the browser can open.");
  }
  try {
    const { width, height } = bitmap;
    if (width * height > maxPixels) throw new UnreadableImage(`This picture is too large (${width}x${height}).`);
    const side = Math.min(width, height), left = Math.floor((width - side) / 2), top = Math.floor((height - side) / 2);
    const canvas = typeof OffscreenCanvas === "undefined" ? Object.assign(document.createElement("canvas"), { width: side, height: side }) : new OffscreenCanvas(side, side);
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.fillStyle = "#fff";
    context.fillRect(0, 0, side, side);
    context.imageSmoothingEnabled = false;
    context.drawImage(bitmap, left, top, side, side, 0, 0, side, side);
    return { side, rgba: context.getImageData(0, 0, side, side).data };
  } finally {
    bitmap.close();
  }
}

/** Triangle filter, widened when shrinking. Returns, per output pixel, where to start and the weights. */
function weights(source, target) {
  const scale = source / target, support = Math.max(scale, 1), out = [];
  for (let i = 0; i < target; i++) {
    const center = (i + 0.5) * scale;
    const from = Math.max(0, Math.floor(center - support - 0.5)), to = Math.min(source - 1, Math.ceil(center + support - 0.5));
    const w = [];
    for (let j = from; j <= to; j++) w.push(Math.max(0, 1 - Math.abs(j + 0.5 - center) / support));
    const sum = w.reduce((a, b) => a + b, 0);
    out.push({ from, w: w.map((v) => v / sum) });
  }
  return out;
}

export function toInput({ side, rgba }, { size, mean, std }) {
  const table = weights(side, size);
  const rows = new Float64Array(size * side * 3);
  table.forEach(({ from, w }, y) => {
    for (let k = 0; k < w.length; k++) {
      const f = w[k];
      if (!f) continue;
      let at = (from + k) * side * 4, to = y * side * 3;
      for (let x = 0; x < side; x++, at += 4, to += 3) {
        rows[to] += f * rgba[at];
        rows[to + 1] += f * rgba[at + 1];
        rows[to + 2] += f * rgba[at + 2];
      }
    }
  });
  const out = new Float32Array(3 * size * size);
  for (let y = 0; y < size; y++) {
    table.forEach(({ from, w }, x) => {
      for (let c = 0; c < 3; c++) {
        let v = 0, at = (y * side + from) * 3 + c;
        for (let k = 0; k < w.length; k++, at += 3) v += w[k] * rows[at];
        out[(c * size + y) * size + x] = (v / 255 - mean[c]) / std[c];
      }
    });
  }
  return out;
}

export function decide(logits, { outputs, rule, threshold, temperature }) {
  if (logits.length !== outputs.length) throw new InvalidOutput(`expected ${outputs.length} outputs, the model returned ${logits.length}`);
  if (!logits.every(Number.isFinite)) throw new InvalidOutput("the model returned a value that is not a number");
  const z = Array.from(logits, (v) => v / temperature), max = Math.max(...z);
  const e = z.map((v) => Math.exp(v - max)), sum = e.reduce((a, b) => a + b, 0), p = e.map((v) => v / sum);
  let top = -1;
  outputs.forEach((o, i) => { if (o !== BACKGROUND && (top < 0 || p[i] > p[top])) top = i; });
  const rest = Math.max(...p.filter((_, i) => i !== top)), best = Math.max(...p);
  const score = rule === "margin" ? p[top] - rest : p[top];
  const reason = p.filter((v) => v === best).length > 1 ? "tie"
    : outputs[p.indexOf(best)] === BACKGROUND ? "background"
    : score < threshold ? "below_threshold" : null;
  return { decision: reason ? "unknown" : outputs[top], reason, top: outputs[top], score,
    probabilities: Object.fromEntries(outputs.map((o, i) => [o, p[i]])) };
}

/** Downloads and checks a bundle. `precision` picks a model file; by default the bundle decides. */
export async function openBundle(url, ort, { precision, signal, threads = 1 } = {}) {
  const base = new URL(url.endsWith("/") ? url : `${url}/`, location.href);
  const manifest = parse("manifest.json", await download(base, "manifest.json", signal));
  for (const name of REQUIRED) if (!manifest.files?.[name]) fail(`${name}: not listed in manifest.json`);
  const kind = precision ?? manifest.model.default, file = manifest.model.files[kind] ?? fail(`this bundle has no ${kind} model`);
  const [preprocessBytes, decisionBytes, model] = await Promise.all(
    ["preprocess.json", "decision.json", file].map((name) => verified(base, manifest, name, signal)));
  const preprocess = parse("preprocess.json", preprocessBytes), decision = parse("decision.json", decisionBytes);
  checkContract(manifest, preprocess, decision);
  ort.env.wasm.numThreads = threads;
  let session;
  try {
    session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  } catch (error) {
    fail(`${file}: the runtime cannot open it (${error.message})`);
  }
  const { input, output } = manifest.model;
  if (!same([...session.inputNames], [input.name]) || !same([...session.outputNames], [output.name])) fail(`${file}: its tensors differ from manifest.json`);

  const infer = async (pixels) => {
    const tensor = new ort.Tensor("float32", pixels, input.shape);
    const results = await session.run({ [input.name]: tensor });
    return Array.from(results[output.name].data);
  };
  return {
    manifest, preprocess, decision, precision: kind, infer,
    downloadBytes: model.byteLength + preprocessBytes.byteLength + decisionBytes.byteLength,
    prepare: async (source) => toInput(await centerSquare(source, preprocess.max_pixels), preprocess),
    /** `source` is a File, Blob, canvas or image element. Nothing leaves the device. */
    async classify(source) {
      const start = performance.now();
      const pixels = toInput(await centerSquare(source, preprocess.max_pixels), preprocess);
      const ready = performance.now();
      const logits = await infer(pixels);
      const done = performance.now();
      return { ...decide(logits, decision), logits, calibrated: decision.calibrated, release: manifest.release,
        timing: { preprocessMs: ready - start, inferenceMs: done - ready } };
    },
    fixtures: async () => parse("fixtures/index.json", await verified(base, manifest, "fixtures/index.json", signal)),
    fixture: async (name) => new Blob([await verified(base, manifest, `fixtures/${name}`, signal)]),
    close: () => session.release(),
  };
}
