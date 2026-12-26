// The film's order, without a browser. node --test tests/timeline.test.mjs
import test from "node:test"; import assert from "node:assert/strict"; import { state, turn, CUTS } from "../web/js/timeline.js";
const c = CUTS.bench, STEPS = ["open", "p68", "mesh", "head", "eyes"];

test("a single layer changes at a time", () => { for (let i = 1; i < STEPS.length; i++) assert.ok(c[STEPS[i]][0] >= c[STEPS[i - 1]][1], STEPS[i]); });
test("nothing else moves during the gaze turn: camera, layers, depth", () => {
  const still = (t) => { const s = state(t), { eyes, gaze, ...on } = s.on; return JSON.stringify([s.view, s.openOf, s.depth, on], (_, v) => (typeof v === "number" ? +v.toFixed(6) : v)); }; const first = still(c.eyes[0]); for (let t = c.eyes[0]; t < c.close[0]; t += 0.1) assert.equal(still(t), first, `${t} s`); });
test("the rays stand for two seconds at least", () => assert.ok(c.close[0] - c.gaze[1] >= 2));
test("live: the turn starts and ends with the surface and never jumps", () => { let o = turn(0); assert.deepEqual(o, { face: 0, eyes: 0, gaze: 0 }); let seen = 0; for (let u = 0; u < 55; u += 1 / 60) { const n = turn(u); assert.ok(Math.abs(n.eyes - o.eyes) < 0.05 && Math.abs(n.gaze - o.gaze) < 0.05 && Math.abs(n.face - o.face) < 0.05); assert.ok(n.gaze === 0 || n.eyes > 0.7); seen = Math.max(seen, n.gaze); o = n; } assert.equal(seen, 1); });
