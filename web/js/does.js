// What his face does, from the expression model's 52 strengths: a few plain movements, each 0 to 1. Never what he feels.
// His resting face counts as nothing: the model gives some people a lasting pout or squint.
import { clamp, smooth } from "./scene.js";
export const NAMES = (
  "_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight " +
  "eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight " +
  "eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel " +
  "mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower " +
  "mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight").split(" ");
const at = Object.fromEntries(NAMES.map((n, i) => [n, i])), both = (n) => (v) => (v[at[n + "Left"]] + v[at[n + "Right"]]) / 2, one = (...n) => (v) => Math.max(...n.map((k) => v[at[k]]));
// eyes that look down have low lids and count as closed only when the model is quite sure
const shut = (v) => { const m = Math.min(v[at.eyeBlinkLeft], v[at.eyeBlinkRight]); return m > 0.6 ? m : m - 0.6 * both("eyeLookDown")(v); };
// from, full: where a movement starts to count and where it is complete, above the resting face. on: the mesh points it is drawn around (his right, his left)
export const MOVES = [
  { word: "Smile", of: both("mouthSmile"), from: 0.15, full: 0.75, on: [[61, 0.07], [291, 0.07], [205, 0.09], [425, 0.09]] },
  { word: "Brows up", of: (v) => Math.max(v[at.browInnerUp], both("browOuterUp")(v)), from: 0.12, full: 0.7, on: [[105, 0.07], [334, 0.07], [66, 0.07], [296, 0.07], [70, 0.06], [300, 0.06]] },
  { word: "Brows down", of: both("browDown"), from: 0.12, full: 0.6, on: [[107, 0.09], [336, 0.09], [9, 0.08]] },
  { word: "Mouth open", of: one("jawOpen"), from: 0.15, full: 0.6, on: [[17, 0.07], [200, 0.08], [152, 0.09]] },
  { word: "Lips forward", of: one("mouthPucker", "mouthFunnel"), from: 0.45, full: 0.85, on: [[0, 0.055], [17, 0.055], [13, 0.06], [61, 0.045], [291, 0.045]] },
  { word: "Lips to the side", of: one("mouthLeft", "mouthRight"), from: 0.15, full: 0.6, on: [[61, 0.09], [291, 0.09], [13, 0.08]] },
  { word: "Eyes wide", of: both("eyeWide"), from: 0.1, full: 0.4, on: [[159, 0.08], [386, 0.08]] },
  { word: "Squint", of: (v) => both("eyeSquint")(v) - 1.5 * Math.abs(v[at.eyeBlinkLeft] - v[at.eyeBlinkRight]) - 2 * Math.max(0, Math.min(v[at.eyeBlinkLeft], v[at.eyeBlinkRight]) - 0.5), from: 0.25, full: 0.5, on: [[145, 0.08], [374, 0.08]] },
  { word: "Eyes closed", of: shut, from: 0.25, full: 0.5, on: [[159, 0.08], [386, 0.08], [145, 0.07], [374, 0.07]] },
  { word: "Right eye closed", of: (v) => v[at.eyeBlinkRight] - v[at.eyeBlinkLeft], from: 0.2, full: 0.4, on: [[159, 0.08], [145, 0.07]] },
  { word: "Left eye closed", of: (v) => v[at.eyeBlinkLeft] - v[at.eyeBlinkRight], from: 0.2, full: 0.4, on: [[386, 0.08], [374, 0.07]] },
];
const TAU = { up: 0.05, down: 0.14, down0: 1.2, up0: 30, hold: 0.7 };   // seconds: a movement shows, fades; the resting face follows down quickly and up very slowly; a word stands

export class Does {
  constructor(rest) { this.rest = rest ? Float32Array.from(rest) : null; this.v = new Float32Array(MOVES.length); this.word = this.also = ""; this.strength = this.more = 0; this.show = 1; this.since = 9; this.t = 0; }
  next(r, dt) {
    const f = r.face; if (!f || !(r.ok[0] > 0)) return this; const e = (tau) => 1 - Math.exp(-dt / tau); this.t += dt;
    if (!this.rest) this.rest = Float32Array.from(f); else for (let i = 0; i < f.length; i++) this.rest[i] += (f[i] - this.rest[i]) * e(f[i] < this.rest[i] ? TAU.down0 : TAU.up0);
    const base = this.rest; let top = -1; MOVES.forEach((m, i) => { const x = smooth((m.of(f) - m.of(base) - m.from) / (m.full - m.from)); this.v[i] += (x - this.v[i]) * e(x > this.v[i] ? TAU.up : TAU.down); if (top < 0 || this.v[i] > this.v[top]) top = i; });
    // the strongest gives the word; a word stands for a moment, and changes only for a clearly stronger movement
    this.since += dt; const now = MOVES.findIndex((m) => m.word === this.word), cur = now < 0 ? 0 : this.v[now];
    if (this.v[top] > 0.25 && top !== now && (cur < 0.12 || this.v[top] > cur + 0.25) && (this.since > TAU.hold || cur < 0.2 /* faded out: the stronger movement moves up */)) { this.word = MOVES[top].word; this.since = 0; } else if (now >= 0 && this.v[top] < 0.08 && this.since > TAU.hold) this.word = "";
    const k = MOVES.findIndex((m) => m.word === this.word); this.strength = k < 0 ? 0 : this.v[k];
    // a word goes with its movement: it never stands over an empty bar. The plain name of the layer comes back only when the face has been calm for a moment
    this.calm = k < 0 ? (this.calm ?? 9) + dt : 0; const seen = k < 0 ? this.calm > 0.35 : this.strength > (this.show > 0.5 ? 0.2 : 0.3); this.show += ((seen ? 1 : 0) - this.show) * e(0.07);
    // a second movement at the same time gets a line of its own, above 0.6, and keeps it down to 0.25
    let j = MOVES.findIndex((m) => m.word === this.also); if (j >= 0 && (j === k || k < 0 || this.v[j] < 0.25)) { this.also = ""; j = -1; } if (j < 0 && k >= 0) { this.v.forEach((x, i) => { if (i !== k && x > 0.6 && (j < 0 || x > this.v[j])) j = i; }); if (j >= 0) this.also = MOVES[j].word; } this.more = j < 0 ? 0 : this.v[j]; return this;
  }
  get now() { return { v: Float32Array.from(this.v), word: this.word, strength: this.strength, show: this.show, also: this.also, more: this.more }; }
}
// a clip knows his resting face from the start: the low third of every strength over all its frames
export function doesOverClip(recs, fps) {
  if (!recs[0].face) return recs.map(() => null); const good = recs.filter((r) => r.ok[0] > 0), rest = Float32Array.from({ length: NAMES.length }, (_, i) => good.map((r) => r.face[i]).sort((a, b) => a - b)[Math.floor(good.length * 0.3)]), D = new Does(rest); return recs.map((r) => D.next(r, 1 / fps).now);
}
