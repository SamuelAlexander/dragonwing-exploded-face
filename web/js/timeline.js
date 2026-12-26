// The opening and closing as a function of time: state(t) is all the scene needs. Scrub it anywhere.
import { smooth, clamp, mix } from "./scene.js";
const ramp = (t, a, b) => smooth((t - a) / (b - a));
const lin = (t, a, b) => clamp((t - a) / (b - a));
const snap = (t, a, b) => { const x = clamp((t - a) / (b - a)); return x < 1 ? 1 - Math.pow(1 - x, 3) * Math.cos(x * 1.2) : 1; };
// smooth path through camera keys [time, {yaw, pitch, half, x, y, z}]
const path = (keys, t) => {
  let i = 0; while (i < keys.length - 2 && t > keys[i + 1][0]) i++; const [t0, a] = keys[i], [t1, b] = keys[i + 1], h = t1 - t0, u = clamp((t - t0) / h), o = {};
  for (const k of Object.keys(a)) { const g = (k === "half") ? Math.log : (v) => v, G = k === "half" ? Math.exp : (v) => v; const p = g(a[k]), q = g(b[k]); const slope = (j) => (j <= 0 || j >= keys.length - 1 ? 0 : (g(keys[j + 1][1][k]) - g(keys[j - 1][1][k])) / (keys[j + 1][0] - keys[j - 1][0])); let m0 = slope(i) * h, m1 = slope(i + 1) * h, d = q - p; if (d === 0) m0 = m1 = 0; else { m0 = clamp(m0 / d, 0, 3) * d; m1 = clamp(m1 / d, 0, 3) * d; }
    const u2 = u * u, u3 = u2 * u; o[k] = G((2 * u3 - 3 * u2 + 1) * p + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * q + (u3 - u2) * m1); }
  return o;
};

// T: times in seconds of the clip. order: which figure each step makes.
const NEVER = [1e6, 1e6 + 1];
export const CUTS = {
  // out: the outline; open: he lifts off; depth: his sheet turns into the depth map and back; then a layer at a time. full: the whole row stands;
  // eyes, gaze: the surface turns into his eyes, and the rays come out
  bench: { out: [0.8, 1.6], open: [1.4, 2.8], depth: [2.9, 3.7, 4.8, 5.9], p68: [4.9, 6.6], mesh: [6.9, 8.7], head: [8.9, 10.6], full: 11.5, eyes: [11.5, 13.0], gaze: [12.7, 13.2], num: NEVER, close: [15.9, 17.2], end: 18.9,
    keys: [[1.4, { yaw: 0, pitch: 0, half: 0.5, x: 0, y: 0, z: 0, fov: 28 }], [3.1, { yaw: -30, pitch: 7, half: 0.67, x: 0.10, y: -0.03, z: 0.36, fov: 25 }], [4.9, { yaw: -32, pitch: 7, half: 0.68, x: 0.16, y: -0.03, z: 0.48, fov: 24 }], [6.9, { yaw: -34, pitch: 8, half: 0.69, x: 0.29, y: -0.06, z: 0.84, fov: 23 }], [9.0, { yaw: -35, pitch: 8, half: 0.73, x: 0.37, y: -0.09, z: 1.14, fov: 22 }], [11.4, { yaw: -37, pitch: 9, half: 0.78, x: 0.42, y: -0.11, z: 1.36, fov: 22 }], [15.9, { yaw: -37, pitch: 9, half: 0.78, x: 0.42, y: -0.11, z: 1.36, fov: 22 }]] },
};
CUTS.shells = CUTS.bench;
// The film's take, from second 1.0 of it: quicker, and nothing leaves again: the row is whole when he first smiles and looks aside
CUTS.wide = { out: [0.3, 0.9], open: [0.7, 1.9], depth: [1.9, 2.4, 2.9, 3.5], p68: [2.6, 3.6], mesh: [3.6, 4.7], head: [4.7, 5.7], face: [5.6, 6.0], eyes: [5.9, 6.8], gaze: [6.6, 6.9], full: 6.9, num: NEVER, close: [18.5, 19.7], end: 21.3,
  keys: [[0.7, { yaw: 0, pitch: 0, half: 0.5, x: 0, y: 0, z: 0, fov: 28 }], [2.2, { yaw: -30, pitch: 7, half: 0.72, x: 0.10, y: -0.07, z: 0.36, fov: 25 }], [3.4, { yaw: -33, pitch: 7, half: 0.73, x: 0.22, y: -0.09, z: 0.66, fov: 24 }], [4.7, { yaw: -35, pitch: 8, half: 0.79, x: 0.41, y: -0.12, z: 1.02, fov: 22 }], [6.8, { yaw: -36, pitch: 8, half: 0.92, x: 0.57, y: -0.19, z: 1.44, fov: 22 }], [12.5, { yaw: -32, pitch: 6.5, half: 0.91, x: 0.585, y: -0.19, z: 1.44, fov: 22 }], [18.5, { yaw: -37, pitch: 8, half: 0.92, x: 0.57, y: -0.19, z: 1.44, fov: 22 }]] };

// the same times, upright: the camera steps back and down as the lower row fills
CUTS.tall = { ...CUTS.wide, keys: [[0.7, { yaw: 0, pitch: 0, half: 0.625, x: 0, y: 0, z: 0, fov: 28 }], [2.2, { yaw: -30, pitch: 7, half: 0.86, x: 0.02, y: -0.04, z: 0.30, fov: 25 }], [3.4, { yaw: -33, pitch: 7, half: 1.03, x: 0.09, y: -0.08, z: 0.55, fov: 24 }], [4.7, { yaw: -35, pitch: 8, half: 1.27, x: 0.07, y: -0.65, z: 0.64, fov: 22 }], [6.8, { yaw: -36, pitch: 8, half: 1.35, x: 0.09, y: -0.715, z: 0.66, fov: 22 }], [12.5, { yaw: -32, pitch: 6.5, half: 1.34, x: 0.09, y: -0.715, z: 0.66, fov: 22 }], [18.5, { yaw: -37, pitch: 8, half: 1.35, x: 0.09, y: -0.715, z: 0.66, fov: 22 }]] };

// Live, while the view stands open: the surface, then what his face does on it, then his gaze, and back. u: seconds since the row stood
export function turn(u) { u %= 26; return { face: Math.min(lin(u, 1.5, 2.3), 1 - lin(u, 24.6, 25.4)), eyes: Math.min(lin(u, 13, 14.5), 1 - lin(u, 20.8, 22.3)), gaze: Math.min(lin(u, 14.2, 14.7), 1 - lin(u, 20.3, 20.8)) }; }

export function state(t, look = "bench", cut = CUTS[look]) {
  const c = cut, [k0, k1] = c.close, back = snap(t, k0, k1), op = ramp(t, ...c.open), on = {}, openOf = {}, fade = {};
  on.out = lin(t, ...c.out); on.cut = 1; on.face = c.face ? lin(t, ...c.face) : 0;
  for (const k of ["p68", "mesh", "head", "eyes", "gaze", "num"]) on[k] = lin(t, ...c[k]);
  // closing: the farthest layer leaves first; all arrive together, rest on the face for a blink, and are gone
  const lay = ["num", "gaze", "eyes", "head", "mesh", "p68", "out", "cut", "pic"]; const L = k1 - k0;
  lay.forEach((k, i) => { const a = k0 + i * 0.035 * L; openOf[k] = t < k0 ? op : 1 - snap(t, a, a + L * 0.72); });
  if (t >= k0) { const v = 1 - ramp(t, k1 - 0.05, k1 + 0.28); for (const k of lay) fade[k] = v; on.gaze *= 1 - ramp(t, k0, k0 + L * 0.35); on.head *= 1 - ramp(t, k0 + L * 0.1, k0 + L * 0.62); on.num *= 1; }
  const view = path(c.keys, Math.min(t, k0)); const camBack = t < k0 ? 0 : ramp(t, k0 - 0.05, k0 + L * 0.8);
  if (camBack > 0) { const a = c.keys[0][1]; for (const k of Object.keys(view)) view[k] = k === "half" ? Math.exp(mix(Math.log(view[k]), Math.log(a[k]), camBack)) : mix(view[k], a[k], camBack); }
  if (t > k1 + 0.3) for (const k of lay) on[k] = 0;
  const D = c.depth; const depth = D ? ramp(t, D[0], D[1]) * (1 - ramp(t, D[2], D[3])) : 0;
  return { depth, open: t < k0 ? op : openOf.mesh, openOf, on, fade, view, cam: 1, arc: 0.07, words: t < k0 ? 1 : 0 };
}
