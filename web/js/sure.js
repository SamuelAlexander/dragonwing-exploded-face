// How far the drawings on his face can be trusted, from what the models say. Two landmark models look at the same face on
// their own; where they part, or the head is turned too far, or no face is found, the drawings go flat back onto him.
// The 68 landmarks have a fault of their own: their jaw folds inwards when he looks far up. Then only the jaw line goes.
import { clamp, smooth } from "./scene.js";
const PAIRS = [[33, 36], [133, 39], [362, 42], [263, 45], [61, 48], [291, 54], [1, 30]];   // the same spots: 468 points, 68 points
export const LIMITS = { apart: [3.2, 4.2], turn: [38, 46], jaw: [-1, -2], bad: 0.07, good: 0.45, down: 0.5, up: 0.9, ahead: 0.35, slow: 0.6, blink: 0.04 };

// apart: mean distance between the two models. turn: degrees away from the lens. jaw: how far the chin stands out from the
// jaw on both sides, below 0 when it is folded in. Distances in percent of the face's height.
export function signs(r) {
  const m = r.mesh, q = r.p68, d = (i, j) => Math.hypot(m[i * 3] - m[j * 3], m[i * 3 + 1] - m[j * 3 + 1], m[i * 3 + 2] - m[j * 3 + 2]), size = d(10, 152) || 1;
  let a = 0; for (const [i, j] of PAIRS) a += Math.hypot(m[i * 3] - q[j * 2], m[i * 3 + 1] - q[j * 2 + 1]) / PAIRS.length;
  const ux = q[22] - q[10], uy = q[23] - q[11], l = Math.hypot(ux, uy) || 1, side = Math.sign(-(q[60] - q[10]) * uy + (q[61] - q[11]) * ux) || 1, out = (j) => side * ((q[j * 2] - q[10]) * uy - (q[j * 2 + 1] - q[11]) * ux) / l;
  return { ok: r.ok[0] > 0, apart: a / size * 100, turn: Math.acos(clamp(r.rot[8], -1, 1)) * 180 / Math.PI, jaw: (out(8) - Math.max(out(6), out(7), out(9), out(10))) / size * 100, size, x: (m[10 * 3] + m[152 * 3]) / 2, y: (m[10 * 3 + 1] + m[152 * 3 + 1]) / 2 };
}

class Hold { // 1 while trusted, 0 when not: quick to doubt, slower to trust again, never a jump
  constructor() { this.u = 1; this.want = 1; this.since = 0; this.n = 0; this.value = 1; }
  next(bad, good, dt) {
    const L = LIMITS, turn = this.want ? bad : good; this.since = turn ? this.since + dt : 0; this.n = turn ? this.n + 1 : 0;   // two frames at least: at a low rate a single one already lasts long
    if (this.n > 1 && this.since >= (this.want ? L.bad : L.good) - 1e-6) { this.want = 1 - this.want; this.since = this.n = 0; }
    this.u = clamp(this.u + (this.want ? dt / L.up : -dt / L.down)); return (this.value = smooth(this.u));
  }
}

// Frame by frame. value: all drawings, jaw: the jaw line of the landmark layer.
// lids: 1 open, 0 closed (his gaze rays go in while he blinks). size, x, y: the face's height and middle in pixels, slowly followed; labels and scale hang on them.
export class Sure {
  constructor() { this.all = new Hold(); this.low = new Hold(); this.value = this.jaw = this.lids = 1; this.size = this.x = this.y = this.lost = 0; }
  next(r, dt) {
    const L = LIMITS, s = signs(r), bad = !s.ok || s.apart > L.apart[1] || s.turn > L.turn[1];
    this.value = this.all.next(bad, s.ok && s.apart < L.apart[0] && s.turn < L.turn[0], dt); this.jaw = this.low.next(s.jaw < L.jaw[1], s.jaw > L.jaw[0], dt); this.lost = s.ok ? 0 : this.lost + dt; if (r.attr) this.lids += (1 - smooth((r.attr[0] - 0.35) / 0.3) - this.lids) * (1 - Math.exp(-dt / L.blink));
    if (!bad) { const k = this.size ? 1 - Math.exp(-dt / L.slow) : 1; for (const n of ["size", "x", "y"]) this[n] += (s[n] - this[n]) * k; } return this;
  }
}

// A recorded clip knows what comes: the layers leave a moment before the models lose him.
export function overClip(recs, fps) {
  const S = new Sure(), v = recs.map((r) => { S.next(r, 1 / fps); return { value: S.value, jaw: S.jaw, lids: S.lids, size: S.size, x: S.x, y: S.y }; }), k = Math.round(LIMITS.ahead * fps);
  return v.map((o, i) => { const n = v[Math.min(v.length - 1, i + k)]; return { ...o, value: n.value, jaw: n.jaw }; });
}
