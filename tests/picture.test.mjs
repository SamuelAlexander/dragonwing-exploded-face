// The picture's own checks. node --test tests/*.test.mjs   (all but the first need Chrome and the author's clip, which is not in the repo; without it they are skipped)
import test, { before, after } from "node:test"; import assert from "node:assert/strict"; import { existsSync, readFileSync, writeFileSync } from "node:fs";
const clip = existsSync(new URL("../data/sample-gaze/layout.json", import.meta.url)), skip = clip ? false : "needs the author's clip";
let p, close; before(async () => { if (clip) ({ p, close } = await (await import("../tools/shot.mjs")).open(9900 + (process.pid % 90))); }); after(async () => close?.());
const A = JSON.parse(readFileSync(new URL("../web/assign.json", import.meta.url)));

test("every point keeps its number: each figure uses all 468 travellers", () => {
  assert.equal(new Set(A.arc).size, 468); assert.equal(A.p68.length, 468); assert.equal(A.eyes.length, 468); assert.equal(A.num.length, 468); assert.equal(new Set(A.num).size, 128); assert.equal(new Set(A.p68.map(String)).size, 468);
});
test("closed up, every layer lies on the pixels its model gave", { skip }, async () => {
  const rows = []; for (const f of [5, 60, 100, 190, 225, 280, 300, 360, 440, 500, 540, 560]) rows.push({ frame: f, ...(await p.evaluate((f) => check.glue(f), f)) });
  const worst = Math.max(...rows.flatMap((r) => Object.values(r).slice(1))); writeFileSync(new URL("../results/glue-picture.json", import.meta.url), JSON.stringify({ what: "largest distance between a drawn point and its model's pixel with the view closed, 1920 x 1080 source pixels", worst, rows }, null, 1) + "\n"); assert.ok(worst < 0.5, `worst ${worst} px`);
});
test("the film starts and ends as the plain camera picture", { skip }, async () => { for (const t of [0, 0.7, 17.6, 18.8]) { const d = await p.evaluate((t) => check.plain(t), t); assert.ok(d.mean < 1 && d.max < 24, `${t} s: ${JSON.stringify(d)}`); } });
