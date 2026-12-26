// The words under the expression layer, without a browser. node --test tests/does.test.mjs
import test from "node:test"; import assert from "node:assert/strict"; import { readFileSync } from "node:fs"; import { Does, NAMES, MOVES } from "../web/js/does.js";
const at = (n) => NAMES.indexOf(n), rec = (o = {}, ok = 1) => { const f = new Float32Array(52).fill(0.02); f[at("mouthPucker")] = 0.48; f[at("eyeSquintLeft")] = f[at("eyeSquintRight")] = 0.4; for (const k in o) f[at(k)] = o[k]; return { face: f, ok: [ok] }; };
const run = (D, r, s) => { for (let t = 0; t < s; t += 1 / 30) D.next(r, 1 / 30); return D; }, SMILE = { mouthSmileLeft: 0.8, mouthSmileRight: 0.8 };

test("the names are the chain's, in its order", () => { const py = readFileSync(new URL("../scripts/decode.py", import.meta.url), "utf8").split("FACE_NAMES = (")[1].split(")")[0].match(/\w+/g); assert.deepEqual(NAMES, py); });
test("every movement reads names that exist", () => { for (const m of MOVES) assert.ok(Number.isFinite(m.of(new Float32Array(52))), m.word); });
test("a resting pout or squint is no movement", () => { const D = run(new Does(), rec(), 3); assert.equal(D.word, ""); assert.equal(D.strength, 0); });
test("a smile shows within 0.2 s, and is gone a second after it ends", () => { const D = run(new Does(), rec(), 2); run(D, rec(SMILE), 0.2); assert.equal(D.word, "Smile"); assert.ok(D.strength > 0.8); run(D, rec(), 1); assert.equal(D.word, ""); });
test("a held smile stays a smile for ten seconds", () => { const D = run(new Does(), rec(), 2); run(D, rec(SMILE), 10); assert.equal(D.word, "Smile"); assert.ok(D.strength > 0.6, String(D.strength)); });
test("a wink names the right side, a blink is no wink", () => { const D = run(new Does(), rec(), 2); run(D, rec({ eyeBlinkLeft: 0.9 }), 0.4); assert.equal(D.word, "Left eye closed"); const E = run(new Does(), rec(), 2); run(E, rec({ eyeBlinkLeft: 0.8, eyeBlinkRight: 0.75 }), 0.2); assert.equal(E.word, "Eyes closed"); });
test("without a face nothing changes", () => { const D = run(new Does(), rec(), 2); run(D, rec(SMILE, 0), 1); assert.equal(D.word, ""); });
test("no word stands over an empty bar, and between words nothing flashes", () => { const D = run(new Does(), rec(), 2); assert.ok(D.show > 0.9); run(D, rec(SMILE), 0.4); assert.ok(D.show > 0.9); let empty = 0; for (let t = 0; t < 1; t += 1 / 30) { D.next(rec(), 1 / 30); if (D.word && D.strength < 0.1 && D.show > 0.5) empty += 1 / 30; } assert.ok(empty < 0.07, `${empty.toFixed(2)} s`); run(D, rec(), 0.5); assert.ok(D.show > 0.9 && D.word === ""); });
