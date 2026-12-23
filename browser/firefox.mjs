// A headless Firefox controlled through WebDriver BiDi, so the check needs no test framework.
import { spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

export async function openFirefox(command = process.env.FIREFOX ?? "firefox") {
  const profile = await mkdtemp(join(tmpdir(), "distillery-firefox-"));
  const child = spawn(command, ["--headless", "--no-remote", "--profile", profile, "--remote-debugging-port=0"], {
    stdio: ["ignore", "ignore", "pipe"],
    env: { ...process.env, LD_LIBRARY_PATH: undefined }, // set for Python wheels on NixOS, and wrong for Firefox
  });
  const gone = new Promise((done) => child.once("exit", done));
  const close = async () => { child.kill(); await gone; await rm(profile, { recursive: true, force: true }); };
  try {
    const address = await new Promise((found, reject) => {
      let text = "";
      const late = setTimeout(() => reject(new Error(`Firefox did not start:\n${text}`)), 30_000);
      child.once("error", reject);
      gone.then(() => reject(new Error(`Firefox closed early:\n${text}`)));
      child.stderr.on("data", (data) => {
        const m = (text += data).match(/WebDriver BiDi listening on (ws:\S+)\s/);
        if (m) { clearTimeout(late); found(m[1]); }
      });
    });
    const socket = new WebSocket(`${address}/session`);
    await new Promise((ok, no) => { socket.onopen = ok; socket.onerror = () => no(new Error("no connection to Firefox")); });
    const waiting = new Map();
    let last = 0;
    socket.onmessage = ({ data }) => {
      const m = JSON.parse(data), w = waiting.get(m.id);
      waiting.delete(m.id);
      if (m.type === "error") w?.no(new Error(m.message)); else w?.ok(m.result);
    };
    socket.onclose = () => { for (const w of waiting.values()) w.no(new Error("Firefox closed")); };
    const send = (method, params) => new Promise((ok, no) => { waiting.set(++last, { ok, no }); socket.send(JSON.stringify({ id: last, method, params })); });
    await send("session.new", { capabilities: {} });
    const { context } = await send("browsingContext.create", { type: "tab" });
    return {
      close,
      goto: (url) => send("browsingContext.navigate", { context, url, wait: "complete" }),
      shot: async () => (await send("browsingContext.captureScreenshot", { context })).data,
      /** Runs an async function body in the page and returns its JSON result. */
      async run(body) {
        const r = await send("script.evaluate", { target: { context }, awaitPromise: true, expression: `(async()=>JSON.stringify(await(async()=>{${body}})()))()` });
        if (r.type === "exception") throw new Error(r.exceptionDetails.text);
        return r.result.value === undefined ? undefined : JSON.parse(r.result.value);
      },
    };
  } catch (error) {
    await close();
    throw error;
  }
}
