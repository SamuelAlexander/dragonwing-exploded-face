// The rule "an unsure layer goes flat back onto him", on made-up records. node --test tests/sure.test.mjs
import test from "node:test"; import assert from "node:assert/strict"; import { Sure, overClip, signs } from "../web/js/sure.js";
const PAIRS = [[33, 36], [133, 39], [362, 42], [263, 45], [61, 48], [291, 54], [1, 30]], fps = 30;
const rec = ({ ok = 1, apart = 0, turn = 0, jaw = 5 } = {}) => { const mesh = new Float32Array(468 * 3), p68 = new Float32Array(136); mesh[152 * 3 + 1] = 600; for (const [i, j] of PAIRS) { mesh[i * 3] = 100 + i; p68[j * 2] = 100 + i + apart * 6; } [5, 6, 7, 8, 9, 10, 11].forEach((j, i) => { p68[j * 2] = 300 + i * 50; p68[j * 2 + 1] = 600 + (3 - Math.abs(i - 3)) * 10 + (j === 8 ? (jaw * 6 - 10) : 0); }); const rot = new Float32Array(9); rot[8] = Math.cos(turn * Math.PI / 180); return { ok: [ok], mesh, p68, rot }; };
const run = (list) => { const s = new Sure(); return list.map((o) => s.next(rec(o), 1 / fps).value); }, times = (n, o) => Array.from({ length: n }, () => o);

test("signs reads distance in percent of the face and the turn in degrees", () => { const s = signs(rec({ apart: 5, turn: 30 })); assert.ok(Math.abs(s.apart - 5) < 1e-3 && Math.abs(s.turn - 30) < 1e-3); });
test("a calm face keeps its layers", () => assert.ok(run(times(90, { apart: 2.4, turn: 30 })).every((v) => v === 1)));
test("a single bad frame changes nothing", () => assert.ok(run([...times(10, {}), { ok: 0 }, ...times(30, {})]).every((v) => v === 1)));
for (const [name, o] of [["no face", { ok: 0 }], ["models apart", { apart: 8 }], ["head turned away", { turn: 60 }]]) test(`${name}: flat within 0.7 s, back within 1.5 s, never a jump`, () => {
  const v = run([...times(30, {}), ...times(30, o), ...times(60, {})]); assert.equal(v[30 + 21], 0); assert.equal(v[60 + 45], 1); for (let i = 1; i < v.length; i++) assert.ok(Math.abs(v[i] - v[i - 1]) < 0.15); });
test("at 10 results a second a single bad frame changes nothing either", () => { const s = new Sure(); for (let i = 0; i < 30; i++) assert.equal(s.next(rec({ ok: i === 10 ? 0 : 1 }), 0.1).value, 1); });
test("a folded jaw takes only the jaw line", () => { assert.ok(Math.abs(signs(rec({ jaw: -4 })).jaw + 4) < 1e-3); const s = new Sure(); let v; for (let i = 0; i < 40; i++) v = s.next(rec({ jaw: -4 }), 1 / fps); assert.equal(v.jaw, 0); assert.equal(v.value, 1); });
test("a recorded clip is flat before the bad part has lasted", () => { const v = overClip([...times(60, {}), ...times(60, { ok: 0 }), ...times(60, {})].map(rec), fps); assert.equal(v[0].value, 1); assert.ok(v[60].value < 0.6 && v[70].value === 0 && v[179].value === 1); });
test("his gaze rays go in while he blinks", () => { const s = new Sure(); let v; const r = (closed) => ({ ...rec(), attr: [closed, 0, 0, 0] }); for (let i = 0; i < 10; i++) v = s.next(r(0), 1 / fps).lids; assert.ok(v > 0.99); for (let i = 0; i < 6; i++) v = s.next(r(1), 1 / fps).lids; assert.ok(v < 0.1); });
