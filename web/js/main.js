import { Clip } from "./records.js";
import { Scene } from "./scene.js";
import { LOOKS } from "./looks.js";
import { state, turn, CUTS } from "./timeline.js";
import { Sure, overClip } from "./sure.js";
import { Does, doesOverClip } from "./does.js";
const q = new URLSearchParams(location.search);
const canvas = document.getElementById("c");
await Promise.all([document.fonts.load("600 96px Montserrat"), document.fonts.load("700 96px Montserrat")]);
const assign = await (await fetch("assign.json")).json();
// MediaPipe's standard face: the color patches of the expression layer are measured on it, so they are the same in every run
assign.canon = (await (await fetch("mesh_topology.obj")).text()).split("\n").filter((l) => l.startsWith("v ")).flatMap((l) => l.split(/\s+/).slice(1, 4).map(Number));
const ALL = { cut: 1, out: 1, p68: 1, mesh: 1, head: 1, eyes: 1, gaze: 1, num: 1, skin: 0, relief: 0, pose: 0 };
let clip, scene;
// what the models are sure of on frame i, and the scale that gives a small or a large face the same size in the drawings
const hang = (v, { w, h }) => ({ sure: v.value, chin: v.jaw, lids: v.lids, grow: Math.min(2.2, Math.max(0.7, 0.57 * h / (v.size || 0.57 * h))), mid: v.size ? [(v.x - w / 2) / h, (h / 2 - v.y) / h] : [0, 0] });
const trust = (i) => ({ ...hang((clip.trust ||= overClip(clip.recs, clip.layout.fps))[i], clip.layout), does: (clip.does ||= doesOverClip(clip.recs, clip.layout.fps))[i] });
// used by tools/shot.mjs: a still of any look, frame and state
window.still = async (o) => {
  clip ||= await Clip.open(o.clip || "/data/sample-gaze"); const look = { ...LOOKS[o.look], ...(o.over || {}) };
  if (!scene) scene = new Scene(canvas, clip.layout, assign, look); else scene.setLook(look);
  scene.size(o.w || 1920, o.h || 1080); const s = { open: 1, ...(o.trust ? trust(o.f) : {}), ...(o.s || {}), on: { ...ALL, ...(look.on || {}), ...(o.on || {}) } };
  scene.update(clip.recs[o.f], await clip.image(o.f), s); scene.render(s, o.samples || 1); return true;
};
// used by tools/render.mjs: a frame of the sequence with motion blur, depth of field and clean edges
window.at = async (o) => {
  clip ||= await Clip.open(o.clip || "/data/sample-gaze"); const look = { ...LOOKS[o.look], ...(o.over || {}) }; if (!scene) scene = new Scene(canvas, clip.layout, assign, look); if (scene.name !== o.look) { scene.setLook(look); scene.name = o.look; }
  const w = o.w || 1920, h = o.h || 1080; if (scene.vw !== w || scene.vh !== h) scene.size(w, h);
  const fps = clip.layout.fps, i = Math.min(clip.n - 1, Math.max(0, Math.round((o.t + (o.t0 || 0)) * fps))), img = await clip.image(i), n = o.samples || 1, sub = Math.min(n, o.sub || 6); if (n === 1) { const s = { ...state(o.t, o.look), ...trust(i) }; scene.update(clip.recs[i], img, s); scene.render(s, 1); return i; }
  scene.begin(); let k = 0; for (let j = 0; j < sub; j++) { const s = { ...state(o.t + (j / sub - 0.5) * 0.5 / fps, o.look), ...trust(i) }; scene.update(clip.recs[i], img, s); const m = Math.floor((j + 1) * n / sub) - Math.floor(j * n / sub); for (let q = 0; q < m; q++) scene.addSample(s, k++, n); } scene.resolve(); return i;
};
window.info = async (dir) => { clip ||= await Clip.open(dir || "/data/sample-gaze"); return { n: clip.n, fps: clip.layout.fps }; };
window.trusted = async (dir) => { await info(dir); return Array.from({ length: clip.n }, (_, i) => trust(i)); };
window.record = (i) => clip.recs[i];
window.ready = true;

// ---- for people: ?live shows the camera, otherwise the clip with a scrubber
if (q.has("live") || q.has("play")) {
  const live = q.has("live"), name = q.get("look") || "wide", look = LOOKS[name], cut = CUTS[name], turns = look.six ? () => ({ face: 1, eyes: 1, gaze: 1 }) : turn /* six in a row: nothing swaps places */, HOLD = cut.full, C0 = cut.close[0], C1 = cut.close[1] + 0.4;
  let rec = null, img = null, layout = null, fresh = false, frames = 0, msgs = 0, t = 0, dir = 0, last = performance.now(); let epoch = 0, was = -1; const age = window.age = [], work = window.work = []; let sure = new Sure(), does = new Does(), seen = 0, last_ = null, off = null, held = 0, eye = turns(0); const tag = document.createElement("div"); tag.id = "tag"; document.body.append(tag);
  const fit = () => { if (!scene) return; const r = Math.min(devicePixelRatio, 2), W = Math.min(innerWidth, innerHeight * 16 / 9), H = W * 9 / 16; scene.size(Math.round(W * r), Math.round(H * r)); }; addEventListener("resize", fit);
  const start = (l) => { layout = l; scene = new Scene(canvas, l, assign, look, live); fit(); };
  if (live) { const { Layout } = await import("./records.js"), feed = new Worker(new URL("./feed.js", import.meta.url), { type: "module" });
    feed.onmessage = ({ data: m }) => { if (m.closed) { sure = new Sure(); seen = 0; return; } if (m.layout) { const l = JSON.parse(m.layout); epoch = l.epoch || 0; if (!scene) start(new Layout(l)); return; } if (!layout) { m.bitmap.close(); return; }
      const old = img; rec = layout.view(m.data); rec.person = m.who; img = m.bitmap; old?.close(); if (rec.t[0] < seen) { sure = new Sure(); seen = 0; } { const dt = Math.min(0.2, seen ? rec.t[0] - seen : 0); sure.next(rec, dt); does.next(rec, dt); } seen = rec.t[0]; fresh = true; msgs++;
      if (window.measure) { const t0 = (epoch + rec.t[0]) * 1000; (work["age at arrival"] ||= []).push(m.came - t0); (work["age decoded"] ||= []).push(m.done - t0); (work["age on the page"] ||= []).push(Date.now() - t0); } };
    feed.postMessage(`http://${location.hostname}:${q.get("feed") || location.port}`); }
  else { clip = await Clip.open(q.get("clip") || "/data/sample-gaze"); start(clip.layout); }
  const bar = document.createElement("input"); bar.type = "range"; bar.min = 0; bar.max = cut.end; bar.step = 0.01; bar.value = 0; let play = true; if (!live) { document.body.append(bar); bar.oninput = () => { play = false; t = +bar.value; }; }
  // fully open: the closing of the film, from wherever the camera swings. Still opening: the same way back.
  const shut = () => { if (t >= C0) return; if (t < HOLD) { dir = -1; return; } const v = state(C0, name).view; off = last_ && Object.fromEntries(Object.keys(v).map((k) => [k, last_[k] - v[k]])); t = C0; };
  // Space: open, or close when open. In the clip view: play and pause.
  addEventListener("keydown", (e) => { if (e.code === "Space") { e.preventDefault(); if (!live) play = !play; else if (!dir) { if (sure.lost < 0.3) { t = cut.out[0]; dir = 1; } } else if (dir < 0) dir = 1; else shut(); } if (e.key === "f") document.documentElement.requestFullscreen(); if (e.key === "i") tag.hidden = !tag.hidden; }); tag.hidden = true;
  const speed = +(q.get("speed") || 1.35); if (q.has("open")) { t = HOLD; dir = 1; held = +(q.get("open") || 0); }   // ?live&open=6: open at once, 6 s into the hold
  const tick = async (now) => { const dt = Math.min(0.1, (now - last) / 1000); last = now; 
    if (live) { if (dir < 0) { t -= dt * 4; if (t <= cut.out[0]) { t = 0; dir = 0; } } else if (dir) { if (t < HOLD) t = Math.min(HOLD, t + dt * speed); else if (t >= C0) { t += dt; if (t > C1) { t = 0; dir = 0; } } } if (sure.lost > 1.2 && dir > 0) shut(); }   // nobody there: the view closes by itself
    else { if (play) t = (t + dt) % cut.end; bar.value = t; const i = Math.min(clip.n - 1, Math.round(t * layout.fps)); if (clip.cur !== i) { clip.cur = i; rec = clip.recs[i]; const b = await clip.image(i); if (b) { img = b; fresh = true; } } }
    if (rec && scene) { const s = { ...state(t, name), ...(live ? { ...hang(sure, layout), does: rec.face ? does.now : null } : trust(clip.cur)) }; if (live) { if (t === HOLD) eye = turns(held += dt); else if (t < HOLD) { held = 0; eye = turns(0); } if (!look.six) { s.on.face = eye.face; s.on.eyes = eye.eyes; s.on.gaze = eye.gaze * (t < C0 ? 1 : s.on.gaze); } } if (live && t === HOLD) { s.view.yaw += (1 - Math.cos(held * 0.35)) * 3.5; s.view.pitch += Math.sin(held * 0.23) * 2; /* from the film's last view and only towards him: every label stays in the picture */ } if (live && off && t >= C0) { const w = 1 - Math.min(1, (t - C0) / (0.8 * (cut.close[1] - C0))); for (const k in off) s.view[k] += off[k] * w * w * (3 - 2 * w); } last_ = s.view; window.now = { t, dir, eyes: s.on.eyes, open: s.open, yaw: s.view.yaw * Math.min(1, s.cam ?? 1), sure: sure.value, size: sure.size }; const c0 = performance.now(), gl = scene.gl.getContext(), P = window.measure ? (n) => { const a = performance.now(); gl.finish(); const b = performance.now(); (work[n + " js"] ||= []).push(a - P.t); (work[n + " gpu"] ||= []).push(b - a); P.t = b; } : null; if (P) P.t = c0;
      const still = live && t === HOLD && eye.eyes % 1 === 0 && eye.face % 1 === 0 && eye.gaze % 1 === 0 && !fresh && was === t; /* fully open and nothing new from the models: only the camera sways */ was = t; if (!still) scene.update(rec, img, s); P?.(still ? "same" : fresh ? "new" : "moving"); scene.render(s, 1); if (P) { P("draw"); const c1 = performance.now(); work.push(c1 - c0); if (fresh && epoch) age.push(Date.now() - (epoch + rec.t[0]) * 1000); } /* camera frame there -> its drawing finished on the GPU */ fresh = false; frames++; }
    requestAnimationFrame(tick); };
  requestAnimationFrame(tick); let f0 = 0, m0 = 0; setInterval(() => { window.rate = { draw: (frames - f0) / 2, messages: (msgs - m0) / 2 }; tag.textContent = `${rate.draw.toFixed(0)} pictures/s, ${rate.messages.toFixed(0)} results/s`; f0 = frames; m0 = msgs; }, 2000);
}

// ---- checks used by tests/picture.test.mjs
window.check = {
  // Closed up, seen from the camera: how far is every drawn point from the pixel its model gave? (largest distance in source pixels)
  async glue(f, look = "bench") {
    await still({ look, f, w: 1920, h: 1080, s: { open: 0 } }); const r = clip.recs[f], v = scene.cam.position.clone(), W = 1920, H = 1080, A = assign, px = (P, i) => { v.set(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]).project(scene.cam); return [(v.x * 0.5 + 0.5) * W, (0.5 - v.y * 0.5) * H]; }; const mix = (a, b, u) => a + (b - a) * u, out = {};
    const far = (k, want) => { let m = 0; for (let i = 0; i < 468; i++) { const [x, y] = px(scene.P[k], i), [a, b] = want(i); m = Math.max(m, Math.hypot(x - a, y - b)); } out[k] = m; };
    far("mesh", (i) => [r.mesh[i * 3], r.mesh[i * 3 + 1]]); far("head", (i) => [r.mesh[i * 3], r.mesh[i * 3 + 1]]); const seg = (T, S) => (i) => { const [a, b, u] = T[i]; return [mix(S[a * 2], S[b * 2], u), mix(S[a * 2 + 1], S[b * 2 + 1], u)]; }; far("p68", seg(A.p68, r.p68)); far("eyes", seg(A.eyes, r.eyes)); return out;
  },
  // The first and last pictures of the film are the camera's own: mean and largest difference to the frame, 0 to 255
  async plain(t) {
    const i = await at({ look: "bench", t, w: 1920, h: 1080 }); const img = await clip.image(i); const c = new OffscreenCanvas(1920, 1080), x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(canvas, 0, 0); const a = x.getImageData(0, 0, 1920, 1080).data; x.setTransform(1, 0, 0, -1, 0, 1080); x.drawImage(img, 0, 0); const b = x.getImageData(0, 0, 1920, 1080).data; let s = 0, m = 0; for (let k = 0; k < a.length; k++) { const d = Math.abs(a[k] - b[k]); s += d; if (d > m) m = d; } return { frame: i, mean: s / a.length, max: m };
  },
};
