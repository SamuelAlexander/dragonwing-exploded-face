// Presses Space at awkward moments on the live page and watches for jumps:  node tools/livesteps.mjs CLIP [shot.jpg]   (starts its own live.py on a clip; about 55 s)
import { chromium } from "playwright-core"; import { spawn } from "node:child_process"; import assert from "node:assert/strict";
const clip = process.argv[2], run = () => spawn(".venv/bin/python", ["scripts/live.py", "--no-page", "--source", clip], { stdio: "ignore" }); let srv = run();
const b = await chromium.launch({ channel: "chrome", headless: true, args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"] }); const errors = [];
try {
  const p = await b.newPage({ viewport: { width: 960, height: 540 } }); p.on("pageerror", (e) => errors.push(String(e)));
  for (let i = 0; ; i++) { try { await p.goto("http://localhost:8780/web/?live"); break; } catch (e) { if (i > 40) throw e; await p.waitForTimeout(250); } }
  await p.waitForFunction("window.now && now.size > 0", null, { timeout: 30000 });
  // the largest step of the camera's swing between two pictures, in degrees
  await p.evaluate(() => { window.steps = 0; let y = now.yaw; const f = () => { steps = Math.max(steps, Math.abs(now.yaw - y)); y = now.yaw; requestAnimationFrame(f); }; f(); }); const step = async () => p.evaluate(() => { const s = steps; steps = 0; return s; }), space = () => p.keyboard.press("Space");
  await space(); await p.waitForTimeout(1500); await space(); await p.waitForFunction("now.dir === 0", null, { timeout: 5000 }); const half = await step(); console.log("closed half way, largest step", half.toFixed(1), "degrees");
  await space(); await p.waitForFunction("now.t > 11.4", null, { timeout: 20000 }); await p.waitForTimeout(1500); const opened = await step(); console.log("opened, largest step", opened.toFixed(1), "degrees"); await space(); await p.waitForTimeout(250); const start = await step(); await p.waitForFunction("now.dir === 0", null, { timeout: 8000 }); console.log("closed from fully open, step at the start", start.toFixed(1), "degrees");
  srv.kill(); await p.waitForTimeout(500); srv = run(); await p.waitForFunction("window.now.size === 0", null, { timeout: 5000 }).catch(() => {}); await p.waitForFunction("now.size > 300 && now.size < 700", null, { timeout: 25000 }); console.log("server restarted, face followed again, size", (await p.evaluate("now.size")).toFixed(0));
  // his gaze takes the surface's place while the view stands open; closing from there
  await p.goto("http://localhost:8780/web/?live&open=4.5"); await p.waitForFunction("window.now && now.size > 0 && now.eyes === 1", null, { timeout: 15000 }); await p.waitForTimeout(700); if (process.argv[3]) await p.screenshot({ path: process.argv[3], type: "jpeg", quality: 90 });
  await p.evaluate(() => { window.steps = 0; let y = now.yaw; const f = () => { steps = Math.max(steps, Math.abs(now.yaw - y)); y = now.yaw; requestAnimationFrame(f); }; f(); }); await space(); await p.waitForTimeout(250); const gaze = await step(); await p.waitForFunction("now.dir === 0", null, { timeout: 8000 }); console.log("closed from the gaze turn, step at the start", gaze.toFixed(1), "degrees");
  assert.ok(half < 6 && opened < 3 && start < 3 && gaze < 3, "the camera jumps"); assert.deepEqual(errors, []); console.log("live steps: passed");
} finally { srv.kill(); await b.close(); }
