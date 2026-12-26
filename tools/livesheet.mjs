// Six pictures from the open live view, with a clip as the camera:  node tools/livesheet.mjs outdir CLIP   (starts its own live.py; about 25 s)
import { chromium } from "playwright-core"; import { spawn } from "node:child_process"; import { mkdirSync } from "node:fs";
const dir = process.argv[2], clip = process.argv[3], srv = spawn(".venv/bin/python", ["scripts/live.py", "--no-page", "--source", clip], { stdio: "ignore" }); mkdirSync(dir, { recursive: true });
const b = await chromium.launch({ channel: "chrome", headless: true, args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"] });
try { const p = await b.newPage({ viewport: { width: 960, height: 540 } }); for (let i = 0; ; i++) { try { await p.goto("http://localhost:8780/web/?live&open"); break; } catch (e) { if (i > 40) throw e; await p.waitForTimeout(250); } }
  await p.waitForFunction("window.now && now.size > 0", null, { timeout: 30000 }); for (let i = 0; i < 6; i++) { await p.waitForTimeout(2200); await p.screenshot({ path: `${dir}/${i}.jpg`, type: "jpeg", quality: 88 }); console.log(i, JSON.stringify(await p.evaluate("window.rate"))); }
} finally { srv.kill(); await b.close(); }
