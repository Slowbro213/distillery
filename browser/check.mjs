// Replays a bundle's fixtures in a real browser, then damages copies of it to see them refused.
//
//   node browser/check.mjs releases/possessions-v1 [--json report.json]
import { cp, mkdtemp, readFile, rm, unlink, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openFirefox } from "./firefox.mjs";
import { serve } from "./serve.mjs";

const [bundle, flag, target] = process.argv.slice(2);
if (!bundle) { console.error("usage: node browser/check.mjs BUNDLE [--json FILE]"); process.exit(2); }
const manifest = JSON.parse(await readFile(join(bundle, "manifest.json"), "utf8"));
const work = await mkdtemp(join(tmpdir(), "distillery-bundles-"));
const problems = [], report = { release: manifest.release, precisions: {} };
const ready = "for(let i=0;i<600&&!window.harness;i++)await new Promise(r=>setTimeout(r,50));if(!window.harness)return{error:'the page never finished loading'};";
const firefox = await openFirefox();

async function visit(root, search, body) {
  const site = await serve(root);
  try {
    await firefox.goto(`${site.url}?${search}`);
    return { value: await firefox.run(ready + body), requests: site.requests };
  } finally {
    await site.close();
  }
}

const editJson = async (root, name, change) => {
  const value = JSON.parse(await readFile(join(root, name), "utf8"));
  change(value);
  const text = JSON.stringify(value);
  await writeFile(join(root, name), text);
  if (name === "manifest.json") return;
  await editJson(root, "manifest.json", (m) => { m.files[name] = { sha256: createHash("sha256").update(text).digest("hex"), bytes: Buffer.byteLength(text) }; });
};
const swap = (list) => { [list[0], list[1]] = [list[1], list[0]]; };

try {
  for (const precision of Object.keys(manifest.model.files)) {
    const { value, requests } = await visit(bundle, `precision=${precision}`,
      "if(harness.error)return harness;return{nan:harness.refusesNaN(),rows:await harness.replay(),speed:await harness.measure(40),coldMs:harness.coldMs}");
    if (value.error) { problems.push(`${precision}: ${value.error}`); continue; }
    if (!value.nan) problems.push(`${precision}: an output that is not a number was not refused`);
    for (const r of value.rows) {
      console.log(`${r.ok ? "ok  " : "FAIL"} ${precision.padEnd(8)} ${r.file.padEnd(32)} ${r.decision.padEnd(16)} input ±${r.inputGap.toFixed(4)}  output ±${r.logitGap.toFixed(4)}`);
      if (!r.ok) problems.push(`${precision}: ${r.file} decided ${r.decision}, expected ${r.expected}; input ±${r.inputGap}, output ±${r.logitGap}`);
    }
    if (requests.some((r) => r.method !== "GET")) problems.push("the page sent something to the server");
    const once = new Map(requests.filter((r) => !r.path.includes("fixtures")).map((r) => [r.path, r.bytes]));
    const sum = (test) => [...once].filter(([path]) => test(path)).reduce((n, [, bytes]) => n + bytes, 0);
    report.precisions[precision] = { fixtures: value.rows, speed: value.speed, loadMs: Math.round(value.coldMs),
      transferBytes: { runtime: sum((p) => p.includes("onnxruntime")), bundle: sum((p) => p.startsWith("/bundle/")) } };
    console.log(`     ${precision}: median ${value.speed.inferenceMs.median} ms to run, ${value.speed.preprocessMs.median} ms to prepare`);
  }
  const broken = {
    "missing model": [(root) => unlink(join(root, "model.onnx")), /model\.onnx: missing/],
    "damaged model": [async (root) => { const b = await readFile(join(root, "model.onnx")); b[b.length >> 1] ^= 1; await writeFile(join(root, "model.onnx"), b); }, /digest/],
    "swapped label order": [(root) => editJson(root, "decision.json", (d) => swap(d.outputs)), /different order/],
    "future schema": [(root) => editJson(root, "manifest.json", (m) => { m.schema_version = 2; }), /schema version 2/],
    "unsupported preprocessing": [(root) => editJson(root, "preprocess.json", (p) => { p.crop = "letterbox"; }), /not supported/],
  };
  for (const [name, [damage, message]] of Object.entries(broken)) {
    const root = join(work, name.replaceAll(" ", "-"));
    await cp(bundle, root, { recursive: true });
    await damage(root);
    const { value } = await visit(root, "precision=float32", "return{error:harness.error??null}");
    const ok = message.test(value.error ?? "");
    console.log(`${ok ? "ok  " : "FAIL"} refuses ${name}: ${value.error}`);
    if (!ok) problems.push(`${name} was not refused correctly: ${value.error}`);
  }
  // Labels swapped consistently everywhere can only be noticed by replaying the fixtures.
  const root = join(work, "consistent-swap");
  await cp(bundle, root, { recursive: true });
  await editJson(root, "decision.json", (d) => swap(d.outputs));
  await editJson(root, "manifest.json", (m) => { swap(m.outputs); swap(m.classes); m.classes.forEach((c, i) => { c.index = i; }); });
  const { value } = await visit(root, "precision=float32", "return harness.error?harness:{rows:await harness.replay()}");
  const caught = value.rows?.some((r) => !r.ok);
  console.log(`${caught ? "ok  " : "note"} fixtures ${caught ? "expose" : "do not expose"} a consistent label swap`);
  if (!caught) problems.push("no fixture exposes a consistent label swap; add photos of the first two classes");
  report.refusals = Object.keys(broken);
} finally {
  await firefox.close();
  await rm(work, { recursive: true, force: true });
}
report.problems = problems;
if (flag === "--json" && target) await writeFile(target, JSON.stringify(report, null, 2) + "\n");
console.log(problems.length ? `\n${problems.length} problem(s):\n${problems.join("\n")}` : "\nThe browser agrees with Python.");
process.exit(problems.length ? 1 : 0);
