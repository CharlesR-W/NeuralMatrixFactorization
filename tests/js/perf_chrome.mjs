// Performance check of the engine in headless Chrome under 4x CPU throttling (a phone stand-in).
// Not part of the parity suite. Run:  node tests/js/perf_chrome.mjs [--rate 4] [--frame-ms 8] [--seeds slowest|all]
// Needs Google Chrome and the Playwright library (PLAYWRIGHT=<path to playwright/index.mjs>, default: the
// copy bundled with the globally installed @playwright/cli).
//
// For every live state it measures, in the throttled page: the time to create the run (for warm-init
// states this includes computing the source's endpoint), the engine time per batch step to the
// criterion from the reference's slowest validation seed, and the wall-clock time to the criterion of
// a requestAnimationFrame loop that calls sim.stepFor(frameMs) once per frame and takes a snapshot.
// Online states: time per epoch.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { execSync } from "node:child_process";
import { ROOT } from "./helpers.mjs";

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const RATE = +arg("--rate", 4), FRAME_MS = +arg("--frame-ms", 8), SEEDS = arg("--seeds", "slowest");
const only = arg("--only", null);

const pwPath = process.env.PLAYWRIGHT ||
  path.join(execSync("npm root -g").toString().trim(), "@playwright/cli/node_modules/playwright/index.mjs");
const { chromium } = await import(pwPath);

const SITE = path.join(ROOT, "site");
const TYPES = { ".js": "text/javascript", ".json": "application/json", ".html": "text/html" };
const server = http.createServer((req, res) => {
  const url = new URL(req.url, "http://x");
  if (url.pathname === "/__bench.html") {
    res.writeHead(200, { "content-type": "text/html" });
    return res.end("<!doctype html><meta charset=utf-8><title>bench</title><body>bench</body>");
  }
  const file = path.join(SITE, decodeURIComponent(url.pathname));
  if (!file.startsWith(SITE) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "cache-control": "no-store" });
  fs.createReadStream(file).pipe(res);
});
await new Promise(r => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage();
page.on("console", m => { if (m.type() === "error") console.error("console:", m.text()); });
await page.goto(`http://127.0.0.1:${port}/__bench.html`);
const cdp = await page.context().newCDPSession(page);
await cdp.send("Emulation.setCPUThrottlingRate", { rate: RATE });

const manifest = JSON.parse(fs.readFileSync(path.join(SITE, "data", "presets.json"), "utf8"));
const rows = [];
for (const st of manifest.states.filter(s => s.status === "live" && (!only || s.id.includes(only)))) {
  const steps = st.expected["steps_to_1e-04"].all;
  const seeds = SEEDS === "all" ? [0, 1, 2, 3, 4] : [steps.indexOf(Math.max(...steps))];
  for (const seed of seeds) {
    const r = await page.evaluate(async ({ id, seed, frameMs }) => {
      const E = await import("/js/engine/index.js");
      const m = await E.loadManifest("/data/");
      await m.dataset(m.state(id).dataset);
      // 1. creation (warm states compute their source endpoint here)
      let t0 = performance.now();
      let sim = await E.createSim(m, id, { seed });
      const createMs = performance.now() - t0;
      // 2. engine time per step, synchronous, to the criterion
      t0 = performance.now();
      sim.runToCriterion(m.state(id).live_budget_steps);
      const runMs = performance.now() - t0, nSteps = sim.n, reason = sim.reason;
      // 3. an animation loop: stepFor(frameMs) + snapshot per frame
      sim = await E.createSim(m, id, { seed });
      let frames = 0, worstFrame = 0;
      t0 = performance.now();
      await new Promise(resolve => {
        const tick = () => {
          const f0 = performance.now();
          const sn = sim.stepFor(frameMs);
          frames++;
          worstFrame = Math.max(worstFrame, performance.now() - f0);
          if (sn.reason !== "running" || frames > 20000) return resolve();
          requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      });
      const wallMs = performance.now() - t0;
      // 4. online epochs
      let epochMs = null;
      if (m.state(id).online) {
        const on = await E.createSim(m, id, { seed, mode: "online" });
        const e0 = performance.now();
        on.step(5);
        epochMs = (performance.now() - e0) / 5;
      }
      return { createMs, msPerStep: runMs / nSteps, nSteps, reason, frames, wallMs, worstFrame, animReason: sim.reason,
        animSteps: sim.n, epochMs };
    }, { id: st.id, seed, frameMs: FRAME_MS });
    rows.push({ id: st.id, seed, budget: st.live_budget_steps, ...r });
    console.log([st.id, `seed ${seed}`, `${r.nSteps} steps (${r.reason}; budget ${st.live_budget_steps})`,
      `${r.msPerStep.toFixed(3)} ms/step`, `create ${r.createMs.toFixed(0)} ms`,
      `anim ${(r.wallMs / 1000).toFixed(2)} s, ${r.frames} frames, ${(r.animSteps / r.frames).toFixed(1)} steps/frame, worst frame ${r.worstFrame.toFixed(1)} ms`,
      r.epochMs ? `online ${r.epochMs.toFixed(1)} ms/epoch` : ""].join(" | "));
  }
}
console.log(JSON.stringify({ rate: RATE, frameMs: FRAME_MS, rows }));
await browser.close();
server.close();
