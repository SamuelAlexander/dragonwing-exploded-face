// The scene: figures made of the same 468 travelling points, on layers that slide apart.
import * as THREE from "three";
import { Lines, Dots, Type, shared, hex } from "./draw.js";
import { Maps, sheetMaterial, FaceSolid, Relief } from "./surfaces.js";
import { person } from "./person.js";
import { MOVES } from "./does.js";

const N = 468;
const LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];   // the inner edge of the lips, round the opening
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const smooth = (x) => { x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10); };
export const mix = (a, b, t) => a + (b - a) * t;
export const FIGS = ["out", "p68", "mesh", "head", "eyes", "num"];   // the order the points travel in
const STAND = [0.03, -0.12];   // where the row of drawings stands in the picture; his slow drift does not move it, his quick moves do
const ON_FACE = new Set(["p68", "mesh", "head", "skin", "eyes", "gaze"]);   // drawings that go flat back onto him when the models are unsure

export class Scene {
  constructor(canvas, layout, assign, look, live = false) { // live: cheaper cleaning of the mask and 8-bit color, both for the sake of the rate
    this.L = layout; this.A = assign; this.look = look; this.W = layout.w; this.H = layout.h; this.asp = this.W / this.H;
    this.gl = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true, powerPreference: "high-performance" });
    this.gl.outputColorSpace = THREE.LinearSRGBColorSpace; this.gl.autoClear = false;
    this.maps = new Maps(this.gl, layout, live); this.live = live;
    this.scene = new THREE.Scene(); this.cam = new THREE.PerspectiveCamera(30, this.asp, 0.05, 60);
    this.img = new THREE.Texture(); this.img.minFilter = THREE.LinearMipmapLinearFilter; this.img.magFilter = THREE.LinearFilter; this.img.generateMipmaps = true; this.img.anisotropy = 16; this.img.flipY = false; this.img.colorSpace = THREE.NoColorSpace;
    const plane = new THREE.PlaneGeometry(1, 1);
    this.pic = new THREE.Mesh(plane, sheetMaterial()); this.cut = new THREE.Mesh(plane, sheetMaterial()); this.cut.material.uniforms.mode.value = 1;
    this.pic.renderOrder = 1; this.cut.renderOrder = 2;
    // the mesh closes the mouth with triangles between the lips: without them an open mouth is open, on the surface and in the wireframe
    const lip = new Map(LIPS.map((v, i) => [v, i])), across = (a, b) => lip.has(a) && lip.has(b) && ![1, LIPS.length - 1].includes(Math.abs(lip.get(a) - lip.get(b))), open = assign.tris.filter((t) => !t.every((v) => lip.has(v)));
    this.A = { ...assign, meshEdges: assign.meshEdges.filter(([a, b]) => !across(a, b)) };
    this.skin = new FaceSolid(open, 3); this.solid = new FaceSolid(open, 3); this.plate = new FaceSolid(assign.tris, 3); this.fill = new FaceSolid(open, 3); this.relief = new Relief(3);
    this.lines = new Lines(30000, 10); this.dots = new Dots(20000, 12); this.type = new Type(6000, 14);
    this.floorM = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, transparent: true, depthWrite: false, depthTest: false, side: THREE.DoubleSide, uniforms: { col: { value: new THREE.Vector3() } },
      vertexShader: `in vec3 im; in vec3 is; out vec2 t; out float a; void main(){ t=position.xy*2.; a=is.z; vec3 p=im+vec3(position.x*is.x,0.,-position.y*is.y); gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);} `,
      fragmentShader: `in vec2 t; in float a; out vec4 o; uniform vec3 col; void main(){ float d=dot(t,t); float k=exp(-d*3.2)-exp(-3.2); if(k<.002)discard; o=vec4(col,k*a);} ` });
    const fg = new THREE.InstancedBufferGeometry(); fg.setAttribute("position", plane.attributes.position); fg.setIndex(plane.index); this.fl = [new THREE.InstancedBufferAttribute(new Float32Array(36), 3), new THREE.InstancedBufferAttribute(new Float32Array(36), 3)]; fg.setAttribute("im", this.fl[0]); fg.setAttribute("is", this.fl[1]);
    this.floor = new THREE.Mesh(fg, this.floorM); this.floor.frustumCulled = false; this.floor.renderOrder = 0.5; this.scene.add(this.floor); this.balls = this.eyeballs();
    this.scene.add(this.pic, this.cut, this.skin.mesh, this.solid.mesh, this.plate.mesh, this.fill.mesh, this.relief.mesh, this.lines.mesh, this.dots.mesh, this.type.mesh);
    this.fig = Object.fromEntries(FIGS.map((k) => [k, new Float32Array(N * 3)]));
    this.rnd = Float32Array.from({ length: N }, (_, i) => { const s = Math.sin(i * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); });
    this.ground();
    this.accum();
    this.setLook(look);
  }

  ground() {
    this.bg = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false,
      uniforms: { a: { value: new THREE.Vector3() }, b: { value: new THREE.Vector3() }, c: { value: new THREE.Vector3() }, warm: { value: 0 }, asp: { value: this.asp } },
      vertexShader: `out vec2 t; void main(){t=position.xy*.5+.5; gl_Position=vec4(position.xy,1.,1.);} `,
      fragmentShader: `in vec2 t; out vec4 o; uniform vec3 a,b,c; uniform float warm,asp; float h(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
        void main(){ vec2 p=(t-vec2(.46,.58))*vec2(asp,1.); float r=length(p); vec3 k=mix(a,b,smoothstep(.0,1.25,r)); float e=smoothstep(1.05,.0,length((t-vec2(1.05,-.12))*vec2(asp*.62,1.))); k=mix(k,c,e*e*warm); o=vec4(k+(h(gl_FragCoord.xy)-.5)/200.,1.);} ` }));
    this.bg.frustumCulled = false; this.bg.renderOrder = 0; this.scene.add(this.bg);
  }

  accum() {
    const vs = `out vec2 t; void main(){t=position.xy*.5+.5; gl_Position=vec4(position.xy,0.,1.);} `;
    this.addM = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: vs, depthTest: false, depthWrite: false, transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendEquation: THREE.AddEquation,
      uniforms: { src: { value: null }, k: { value: 1 } }, fragmentShader: `in vec2 t; out vec4 o; uniform sampler2D src; uniform float k; void main(){o=vec4(texture(src,t).rgb*k,1.);} ` });
    this.outM = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: vs, depthTest: false, depthWrite: false, uniforms: { src: { value: null } },
      fragmentShader: `in vec2 t; out vec4 o; uniform sampler2D src; void main(){o=vec4(texture(src,t).rgb,1.);} ` });
    this.fsq = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.addM); this.fsS = new THREE.Scene(); this.fsS.add(this.fsq); this.fsC = new THREE.Camera();
  }

  size(w, h) {
    this.gl.setPixelRatio(1); this.gl.setSize(w, h, false); shared.res.value.set(w, h); shared.unit.value = h / 1080; this.vw = w; this.vh = h;
    this.cam.aspect = w / h; this.bg.material.uniforms.asp.value = w / h;
    for (const k of ["rtS", "rtA"]) this[k]?.dispose();
    this.rtS = new THREE.WebGLRenderTarget(w, h, { samples: 4, type: this.live ? THREE.UnsignedByteType : THREE.HalfFloatType }); this.rtA = new THREE.WebGLRenderTarget(w, h, { type: THREE.FloatType, depthBuffer: false });
  }

  setLook(k) {
    this.look = k; const c = Object.fromEntries(Object.entries(k.color).map(([n, v]) => [n, hex(v)])); this.c = c;
    const u = this.bg.material.uniforms; u.a.value.set(...c.groundA); u.b.value.set(...c.groundB); u.c.value.set(...(c.warm || c.groundB)); u.warm.value = c.warm ? 1 : 0;
    for (const s of [this.pic, this.cut]) { s.material.uniforms.holeCol.value.set(...c.hole); s.material.uniforms.fadeCol.value.set(...c.groundA); }
    for (const s of [this.solid, this.skin, this.relief]) { const m = s.m.uniforms; m.paper.value.set(...c.paper); m.ink.value.set(...c.contour); m.shade.value.set(...c.shade); }
    for (const [b, col, sh] of [[this.plate, c.plate || c.paper, c.plateShade || c.shade], [this.fill, c.plate || c.paper, c.plateShade || c.shade]]) { const m = b.m.uniforms; m.lines.value = 0; m.paper.value.set(...col); m.shade.value.set(...sh); }
    this.plate.m.uniforms.sheet.value = 1; this.skin.m.uniforms.skin.value = 1; this.skin.m.uniforms.lines.value = 0;
  }

  X(px) { return (px - this.W / 2) / this.H; }
  Y(py) { return -(py - this.H / 2) / this.H; }

  // ---- positions of the 468 points in each figure, flat on the picture (z = relief towards the viewer)
  figures(r) {
    const { A } = this, X = (v) => this.X(v), Y = (v) => this.Y(v), H = this.H;
    let zm = 0, cx = 0, cy = 0; for (let i = 0; i < N; i++) { cx += r.mesh[i * 3]; cy += r.mesh[i * 3 + 1]; zm += r.mesh[i * 3 + 2]; } cx /= N; cy /= N; zm /= N;
    this.center = [X(cx), Y(cy)]; this.zm = zm;
    const f = this.fig;
    for (let i = 0; i < N; i++) { f.mesh[i * 3] = X(r.mesh[i * 3]); f.mesh[i * 3 + 1] = Y(r.mesh[i * 3 + 1]); f.mesh[i * 3 + 2] = -(r.mesh[i * 3 + 2] - zm) / H; }
    f.head.set(f.mesh); this.faceUnit = Math.max(0.2, Math.hypot(f.mesh[30] - f.mesh[456], f.mesh[31] - f.mesh[457]) / 0.575);
    let oval = 0; for (let i = 0; i < N; i++) oval = Math.max(oval, f.mesh[i * 3 + 1]); this.top = oval;
    for (let i = 0; i < N; i++) { const [a, b, u] = A.p68[i]; for (let k = 0; k < 2; k++) { const v = mix(r.p68[a * 2 + k], r.p68[b * 2 + k], u); f.p68[i * 3 + k] = k ? Y(v) : X(v); } f.p68[i * 3 + 2] = -mix(r.v68[a * 3 + 2], r.v68[b * 3 + 2], u) / H; }
    for (let i = 0; i < N; i++) { const [a, b, u] = A.eyes[i]; const e = a >= 34 ? 1 : 0; f.eyes[i * 3] = X(mix(r.eyes[a * 2], r.eyes[b * 2], u)); f.eyes[i * 3 + 1] = Y(mix(r.eyes[a * 2 + 1], r.eyes[b * 2 + 1], u)); f.eyes[i * 3 + 2] = 0; }
    const sil = this.silhouette(this.pmask);
    for (let i = 0; i < N; i++) { const p = sil(A.arc[i]); f.out[i * 3] = p[0]; f.out[i * 3 + 1] = p[1]; f.out[i * 3 + 2] = 0; }
    const g = this.look.num || {}; const w = g.w || 0.66, h = g.h || 0.92; this.numW = w; this.numH = h;
    for (let i = 0; i < N; i++) { const c = A.num[i], col = c % 8, row = Math.floor(c / 8); const j = this.rnd[i] - 0.5; f.num[i * 3] = this.center[0] + (col - 3.5) / 8 * w + j * w / 13; f.num[i * 3 + 1] = this.center[1] - (row - 7.5) / 16 * h + (g.dy || 0); f.num[i * 3 + 2] = 0; }
  }

  // the person mask's edge as a curve: arc 0 at the bottom left of the picture, over the head, 1 at the bottom right
  silhouette(m) {
    const S = 256, T = 128, at = (x, y) => m[clamp(y, 0, S - 1) * S + clamp(x, 0, S - 1)];
    // follow, per row from the top, the outermost crossing on each side of the face: smooth, no holes, never jumps to the desk
    const c0 = clamp(Math.round((this.center[0] / this.asp + 0.5) * S), 2, S - 3); const cyRow = clamp(Math.round((0.5 - this.center[1]) * S), 2, S - 2);
    let top = cyRow; while (top > 0 && at(c0, top) > T) top--;
    // walk the contour with marching squares, starting at the bottom left crossing
    const inside = (x, y) => x >= 0 && x < S && y < S && y >= 0 && m[y * S + x] > T;
    let sx = c0, sy = S - 1; while (sx > 0 && inside(sx - 1, sy)) sx--;
    const pts = []; let x = sx, y = sy, dir = 0; // Moore boundary following, inside pixels, clockwise from the bottom left
    const D = [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]]; dir = 0;
    for (let k = 0; k < 3000; k++) {
      pts.push([x, y]); let ok = false;
      for (let j = 0; j < 8; j++) { const d = (dir + 6 + j) % 8, nx = x + D[d][0], ny = y + D[d][1]; if (inside(nx, ny)) { x = nx; y = ny; dir = d; ok = true; break; } }
      if (!ok || (y === S - 1 && k > 60 && x > c0)) break;
    }
    // sub-pixel: push each point to the T level along the mask's slope, then smooth and resample by length
    const P = pts.map(([px, py]) => { const gx = at(px + 1, py) - at(px - 1, py), gy = at(px, py + 1) - at(px, py - 1), g2 = gx * gx + gy * gy; const t = g2 > 40 ? clamp((T - at(px, py)) * 2 / g2, -0.03, 0.03) : 0; return [px + gx * t, py + gy * t]; });
    const Q = P.map((_, i) => { let a = 0, b = 0, w = 0; for (let j = -5; j <= 5; j++) { const q = P[clamp(i + j, 0, P.length - 1)], k = Math.exp(-j * j / 9); a += q[0] * k; b += q[1] * k; w += k; } return [(a / w + 0.5) / S * this.asp - this.asp / 2, 0.5 - (b / w + 0.5) / S]; });
    const cum = [0]; for (let i = 1; i < Q.length; i++) cum.push(cum[i - 1] + Math.hypot(Q[i][0] - Q[i - 1][0], Q[i][1] - Q[i - 1][1]));
    const tot = cum[cum.length - 1] || 1; this.silQ = Q;
    return (u) => { const s = u * tot; let lo = 0, hi = cum.length - 1; while (hi - lo > 1) { const md = (lo + hi) >> 1; if (cum[md] <= s) lo = md; else hi = md; } const k = cum[hi] > cum[lo] ? (s - cum[lo]) / (cum[hi] - cum[lo]) : 0; return [mix(Q[lo][0], Q[hi][0], k), mix(Q[lo][1], Q[hi][1], k)]; };
  }

  // ---- a layer's place in space
  place(name, s) {
    const l = { x: 0, y: 0, z: 0, s: 1, relief: 1, ...(this.look.layers[name] || {}) }; if (!this.look.six && (name === "head" || name === "eyes")) l.x = mix(this.look.layers.head.x || 0, this.look.layers.eyes.x || 0, smooth(((s.on?.eyes ?? 0) - 0.4) / 0.6)); /* the surface makes room for the rays as it turns into his eyes */ const e = s.openOf?.[name] ?? s.open; const [cx, cy] = this.center; const v = ON_FACE.has(name) ? s.sure ?? 1 : 1; const c = l.center ? [this.look.anchor[0], this.look.anchor[1]] : [cx, cy];
    const sit = v < 1 ? this.look.layers.cut : l, sc = mix(1, l.s * (ON_FACE.has(name) ? s.grow ?? 1 : 1), e * v), still = ON_FACE.has(name) && s.mid ? s.mid : STAND, ox = mix(sit.x || 0, l.x + STAND[0] - still[0], v) * e, oy = mix(sit.y || 0, l.y + STAND[1] - still[1], v) * e, oz = mix((sit.z || 0) + 0.002, l.z, v) * e + (s.lift?.[name] || 0), rz = l.relief * e * v;
    return (p, i, o) => { o[0] = c[0] + (p[i] - c[0]) * sc + ox; o[1] = c[1] + (p[i + 1] - c[1]) * sc + oy; o[2] = p[i + 2] * rz * sc + oz; return o; };
  }

  update(r, bitmap, s) {
    const { look, c, lines, dots, type, A } = this;
    if (bitmap && this.lastImg !== bitmap) { if (this.img.image && (this.img.image.width !== bitmap.width)) this.img.dispose(); this.img.image = bitmap; this.img.needsUpdate = true; this.lastImg = bitmap; { const p = r.person || person(r, this.L, this.look.depthCut); this.pmask = p.mask; this.near = p.near; } this.maps.update({ mask: this.pmask, depth: r.depth }, this.img, s.grow); }
    this.figures(r); lines.begin(); dots.begin(); type.begin();
    const sure = s.sure ?? 1; if (sure < 1) { const v = smooth(sure / 0.3); s = { ...s, on: { ...s.on, head: (s.on.head ?? 0) * smooth((sure - 0.25) / 0.6) }, fade: { ...s.fade } }; for (const k of ON_FACE) s.fade[k] = (s.fade[k] ?? 1) * v; s.plain = smooth((sure - 0.15) / 0.55); }
    s = { ...s, plain: (s.plain ?? 1) * smooth(((s.openOf?.p68 ?? s.open) - 0.25) / 0.5) }; // on the way back the paper goes first: never a mask on his face
    shared.flat_.value = Math.max(0.3, 1 - Math.min(s.openOf?.mesh ?? s.open, sure)); // never quite 0: the skin would hide the rim of the wireframe
    const e = s.open, on = s.on, P = {}, T = [0, 0, 0], U = [0, 0, 0];
    const place = Object.fromEntries(["pic", "cut", ...FIGS, "gaze", "relief", "skin"].map((k) => [k, this.place(k, s)]));
    for (const k of FIGS) { const q = (P[k] = P[k] || new Float32Array(N * 3)), pl = place[k], f = this.fig[k]; for (let i = 0; i < N * 3; i += 3) { pl(f, i, T); q[i] = T[0]; q[i + 1] = T[1]; q[i + 2] = T[2]; } }
    this.P = P;

    // sheets
    const pz = place.pic([0, 0, 0], 0, T)[2]; this.pic.position.set(0, 0, pz); this.pic.scale.set(this.asp, 1, 1);
    const pu = this.pic.material.uniforms, cu = this.cut.material.uniforms; for (const u of [pu, cu]) { u.img.value = this.img; u.mask.value = this.maps.mask.texture; u.soft.value = this.maps.soft.texture; u.wide.value = this.maps.wide.texture; u.aspect.value = this.asp; }
    const cz = place.cut([this.center[0], this.center[1], 0], 0, U), gap = Math.max(0, cz[2] - pz);
    const lifted = smooth(gap / 0.06) * (on.cut ?? 1);
    pu.hole.value = lifted * (look.hole ?? 1); pu.shA.value = lifted * (look.shadow ?? 0.3); pu.shWide.value = clamp(gap / 0.5); pu.shOff.value.set(look.light[0] * gap * 0.35 / this.asp, look.light[1] * gap * 0.35); pu.shScale.value = 1 + gap * 0.03;
    pu.alpha.value = s.pic ?? 1; pu.fade.value = (look.picFade || 0) * e; pu.round.value = 0; this.pic.visible = pu.alpha.value > 0.01;
    const ce = s.openOf?.cut ?? e; this.cut.scale.set(this.asp, 1, 1);
    this.cut.position.set((look.layers.cut?.x || 0) * ce, (look.layers.cut?.y || 0) * ce, cz[2]); this.cut.visible = lifted > 0.001; cu.alpha.value = 1; cu.dmap.value = this.maps.depth.texture; cu.wipe.value = s.depth || 0; cu.gain.value = 44 * clamp(s.grow ?? 1, 1, 2.2); if (this.near) { cu.dHi.value = this.near / 255 * 1.16; cu.dLo.value = this.near / 255 * 0.66; }
    this.pic.material.depthWrite = this.cut.material.depthWrite = true;

    // his face as a sheet of its own
    this.surface(this.skin, "skin", place.skin, on.skin ?? 0, r); this.surface(this.solid, "head", this.ride(place.mesh, place.head, on.head ?? 0), look.solid ? on.head ?? 0 : 0, r, 0, s.plain, look.six ? 0 : on.eyes ?? 0, 1, s);
    this.reliefUp(place, on.relief ?? 0, e, s);
    // a flat face shape under the 68 points, and a plain skin under the wireframe: both read as a face from the side, and nothing shows through
    this.surface(this.plate, "plate", place.p68, look.plate ? this.after(on.p68, 0.45) * (s.fade?.p68 ?? 1) * s.plain : 0, r, -0.004, 1, 0, s.chin ?? 1); this.surface(this.fill, "fill", place.mesh, look.plate ? this.behind("mesh", on.mesh ?? 0) : 0, r, -0.016, (s.fade?.mesh ?? 1) * s.plain);

    // the travelling points: each figure is born out of the one before it
    let prev = "out"; for (const k of FIGS) { const p = on[k] ?? 0; if (k === "out") this.trace(P.out, p, s); else if (p > 0 && k !== "eyes" && !(k === "head" && on.eyes > 0 && !look.six)) this.figure(k, P[prev], P[k], p, 0, s, r); if (!(look.skip || []).includes(k)) prev = k; }
    for (const b of this.balls) b.visible = false; this.floorUp(s, place); this.looking(r, s, place); this.numbers(r, s, P); this.head6d(r, s, place); this.leaders(r, s, place, P); this.frames(s, place); this.labels(s, place);
    for (const b of [lines, dots, type]) b.end();
  }

  floorUp(s, place) { // soft contact shadows on an unseen floor
    const f = this.look.floor; this.floor.visible = !!f && s.open > 0.02; if (!this.floor.visible) return; const T = [0, 0, 0]; let n = 0;
    for (const [k, w, d, a, off] of f.items) { const v = k === "pic" ? 1 : (k === "head" && !this.look.six ? 1 - smooth(s.on.eyes ?? 0) : 1) * smooth(((s.on[k] ?? 0) - 0.45) / 0.55) * (ON_FACE.has(k) ? smooth(((s.sure ?? 1) - 0.15) / 0.55) : 1); this.place(k, s)([k === "pic" ? 0 : this.center[0], 0, 0], 0, T); this.fl[0].array.set([T[0], f.y + (this.look.layers[k]?.y || 0) * (s.openOf?.[k] ?? s.open), T[2] + (off || 0)], n * 3); this.fl[1].array.set([w, d, a * v * smooth((s.open - 0.3) / 0.7)], n * 3); n++; }
    this.floor.geometry.instanceCount = n; for (const b of this.fl) b.needsUpdate = true; this.floorM.uniforms.col.value.set(...(this.c.floor || this.c.ink));
  }
  // An eyeball as the wireframe draws the face: hairlines and small dots on a plain skin that hides the far side. Rings round the
  // direction he looks in, the first of them the iris; points as [angle from that direction, angle round it].
  eyeballs() {
    const K = 16, R = [0.50, 0.80, 1.14, 1.52, 1.92, 2.34, 2.76], pts = [], net = []; R.forEach((a, j) => { for (let i = 0; i < K; i++) pts.push([a, (i + (j % 2) / 2) / K * 2 * Math.PI]); });
    for (let j = 0; j < R.length; j++) for (let i = 0; i < K; i++) { const at = (q, k) => q * K + (k + K) % K; if (j) net.push([at(j, i), at(j, i + 1)]); if (j + 1 < R.length) { const o = j % 2; net.push([at(j, i), at(j + 1, i + o)], [at(j, i), at(j + 1, i + o - 1)]); } }
    this.eyeNet = { pts, net, K };
    const g = new THREE.SphereGeometry(1, 48, 32), v3 = () => ({ value: new THREE.Vector3() }); return [0, 1].map(() => { const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { paper: v3(), shade: v3(), light: { value: new THREE.Vector3(-0.45, 0.55, 0.7).normalize() } },
      vertexShader: `out vec3 n; void main(){ n=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);} `,
      fragmentShader: `in vec3 n; out vec4 o; uniform vec3 paper,shade,light; void main(){ o=vec4(mix(shade,paper,smoothstep(.25,.95,dot(normalize(n),light)*.5+.5)),1.);} ` })); m.frustumCulled = false; m.renderOrder = 4; this.scene.add(m); return m; });
  }

  // the surface forms on the moving wireframe, so the face keeps its shape all the way
  ride(A, B, p) { const st = this.look.style.head?.stag ?? 0.55, w = this.order("head"), a = [0, 0, 0]; if (p >= 1) return B; return (f, i, o) => { const t = smooth(clamp(p * (1 + st) - st * w[i / 3])); A(f, i, a); B(f, i, o); for (let k = 0; k < 3; k++) o[k] = mix(a[k], o[k], t); return o; }; }
  // the skin under the wireframe follows the points down the face: never ahead of their lines
  behind(k, p) { const g = this.look.style[k]?.stag ?? 0.55; return clamp((p * (1 + g) - 0.93) / g); }
  after(p, a) { return smooth(((p ?? 0) - a) / (1 - a)); }
  surface(S, name, pl, a, r, dz = 0, r_ = 1, back = 0, s_ = 1, s = null) { // a: how far it has formed, r_: how solid it is, back: how far it has drawn back into his eyes
    if (back > 0.75) a = 0; if (name === "head" && this.gap) this.gap.visible = false;
    S.mesh.visible = a > 0.002 && r_ > 0.002; if (!S.mesh.visible) return; const src = name === "plate" ? this.jawed(r, s_) : this.fig.mesh, ord = name === "fill" ? this.order("mesh") : null, p = new Float32Array(N * 3), uv = new Float32Array(N * 2), h = new Float32Array(N), rev = new Float32Array(N), T = [0, 0, 0];
    for (let i = 0; i < N; i++) { pl(src, i * 3, T); T[2] += dz; p.set(T, i * 3); uv[i * 2] = r.mesh[i * 3] / this.W; uv[i * 2 + 1] = 1 - r.mesh[i * 3 + 1] / this.H; h[i] = src[i * 3 + 2] / this.faceUnit; /* as many height lines on a small face */ rev[i] = ord ? ord[i] : Math.hypot(src[i * 3] - src[3], src[i * 3 + 1] - src[4]) * 2.1 / this.faceUnit; }
   
    if (back > 0) { const E = this.eyeSpots(src); let m = 0; for (let i = 0; i < N; i++) m = Math.max(m, (rev[i] = Math.min(...E.map((q) => Math.hypot(src[i * 3] - q[0], src[i * 3 + 1] - q[1]))))); for (let i = 0; i < N; i++) rev[i] /= m; }
    S.set(p, uv, h, rev, name === "head" && s?.does ? this.acting(s.does.v) : null); const u = S.m.uniforms; if (name === "head") { const w = s?.does ? smooth(s.on.face ?? 0) : 0; u.warm.value = w; u.lines.value = 1 - w; u.heat.value.set(...this.c.gaze); } u.top.value = Math.max(...h); u.img.value = this.img; u.alpha.value = clamp(name === "plate" ? a : r_); u.reveal.value = name === "plate" ? 9 : (name === "head" ? clamp((a - 0.3) / 0.6) * (1 - smooth(back / 0.75)) : a) * 1.05; S.m.depthWrite = u.alpha.value > 0.6; if (name === "head") this.mouth(p, u.alpha.value, u.reveal.value, S.mesh.renderOrder);
  }

  // a plain dark tone in the open mouth of the surface: through the gap the eye would see the inside of the mask and the page behind it
  mouth(p, a, u, order) {
    if (!this.gap) { const g = new THREE.BufferGeometry(), n = LIPS.length; g.setAttribute("position", new THREE.BufferAttribute(new Float32Array((n + 1) * 3), 3).setUsage(THREE.DynamicDrawUsage)); g.setIndex(LIPS.flatMap((_, i) => [i, (i + 1) % n, n]));
      this.gap = new THREE.Mesh(g, new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, transparent: true, depthWrite: false, side: THREE.DoubleSide, uniforms: { col: { value: new THREE.Vector3() }, alpha: { value: 0 } }, vertexShader: `void main(){ gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`, fragmentShader: `out vec4 o; uniform vec3 col; uniform float alpha; void main(){ o=vec4(col,alpha);}` })); this.gap.frustumCulled = false; this.scene.add(this.gap); }
    const M = this.gap, k = a * smooth((u - 0.75) / 0.25); M.visible = k > 0.01; if (!M.visible) return; M.renderOrder = order + 0.1; const P = M.geometry.attributes.position, n = LIPS.length, c = [0, 1, 2].map((j) => LIPS.reduce((q, i) => q + p[i * 3 + j], 0) / n);
    LIPS.forEach((i, m) => { for (let j = 0; j < 3; j++) P.array[m * 3 + j] = c[j] + (p[i * 3 + j] - c[j]) * 1.06; P.array[m * 3 + 2] -= 0.006; }); for (let j = 0; j < 3; j++) P.array[n * 3 + j] = c[j]; P.array[n * 3 + 2] -= 0.02; P.needsUpdate = true;
    M.material.uniforms.col.value.set(...[0, 1, 2].map((j) => mix(this.c.shade[j], this.c.ink[j], 0.6))); M.material.uniforms.alpha.value = k;
  }

  // how much each mesh point belongs to a movement: soft patches round the points named in does.js, measured once on the standard face
  acting(v) {
    const m = this.A.canon, unit = Math.hypot(m[30] - m[456], m[31] - m[457]) / 0.575, N3 = (this.patches ||= MOVES.map(({ on }) => Float32Array.from({ length: N }, (_, i) => { let k = 0; for (const [p, r] of on) k = Math.max(k, Math.exp(-(((m[i * 3] - m[p * 3]) ** 2 + (m[i * 3 + 1] - m[p * 3 + 1]) ** 2) / (r * unit) ** 2))); return k; }))), o = new Float32Array(N);
    for (let j = 0; j < v.length; j++) if (v[j] > 0.02) for (let i = 0; i < N; i++) o[i] = Math.max(o[i], v[j] * N3[j][i]); return o;
  }

  // The plain face shape under the 68 points ends at their own jaw line: two models never agree to the pixel on a turned head.
  jawed(r, chin = 1) { // chin: 1 the landmarks' jaw line, 0 the mesh's own oval (their jaw is folded and not drawn)
    const m = this.fig.mesh, o = (this.jw ||= new Float32Array(N * 3)), [cx, cy] = this.center, B = 72, T = 2 * Math.PI, at = (x, y) => ((Math.atan2(x - cx, cy - y) + T) % T) / T * B; // angle 0 is straight down
    const span = (list) => { const a = new Float32Array(B).fill(-1); for (let i = 0; i + 1 < list.length; i++) { const [p, q] = [list[i], list[i + 1]]; for (let k = 0; k <= 24; k++) { const x = mix(p[0], q[0], k / 24), y = mix(p[1], q[1], k / 24), b = Math.floor(at(x, y)) % B; a[b] = Math.max(a[b], Math.hypot(x - cx, y - cy)); } } return a; };
    const OV = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10];
    const oval = span(OV.map((i) => [m[i * 3], m[i * 3 + 1]])), jaw = span(Array.from({ length: 17 }, (_, i) => [this.X(r.p68[i * 2]), this.Y(r.p68[i * 2 + 1])])); let f = Float32Array.from({ length: B }, (_, b) => (jaw[b] > 0 && oval[b] > 0 ? jaw[b] * 1.028 / oval[b] : 1));
    for (let n = 0; n < 2; n++) f = f.map((_, b) => { let s = 0, w = 0; for (let j = -3; j <= 3; j++) { const k = 4 - Math.abs(j); s += f[(b + j + B) % B] * k; w += k; } return jaw[b] > 0 ? f[b] : s / w; }); f = f.map((v) => mix(1, v, chin));
    for (let i = 0; i < N; i++) { const x = m[i * 3] - cx, y = m[i * 3 + 1] - cy, a = at(m[i * 3], m[i * 3 + 1]), b = Math.floor(a), u = a - b, R = mix(oval[b % B], oval[(b + 1) % B], u), k = mix(f[b % B], f[(b + 1) % B], u), g = mix(1, k, R > 0 ? clamp(Math.hypot(x, y) / R) ** 2 : 0); o[i * 3] = cx + x * g; o[i * 3 + 1] = cy + y * g; o[i * 3 + 2] = m[i * 3 + 2]; }
    return o;
  }

  reliefUp(place, a, e, s) {
    const R = this.relief, u = R.m.uniforms; R.mesh.visible = a > 0.002; if (!R.mesh.visible) return; const l = { z: 0, x: 0, y: 0, s: 1, amp: 0.5, ...(this.look.layers.relief || {}) };
    u.img.value = this.img; u.mask.value = this.maps.mask.texture; u.depth.value = this.maps.depth.texture; u.wh.value.set(this.asp, 1); u.amp.value = l.amp * e; u.d0.value = l.d0 ?? 0.7; u.sc.value = mix(1, l.s, e); u.piv.value.set(...this.center);
    u.off.value.set(l.x * e, l.y * e, l.z * e); u.alpha.value = clamp(a * 1.5); u.nl.value = l.nl || 56; u.skin.value = l.skin || 0; R.m.depthWrite = true; if (l.crop) u.crop.value.set(...l.crop);
  }

  // A figure on its way from the points A to the points B. p: 0 not started, 1 there.
  figure(k, A0, B0, p, still, s, r) {
    const { lines, dots, c, rnd, look } = this, st = look.style[k] || {}, stag = st.stag ?? 0.55, q = this.qs || (this.qs = new Float32Array(N)), V = this.vs || (this.vs = new Float32Array(N * 3));
    const wave = this.order(k); const inFlight = st.flight; const fly = p > 0 && p < 1 && !still;
    for (let i = 0; i < N; i++) { const t = still ? 1 : smooth(clamp(p * (1 + stag) - stag * wave[i])); q[i] = t; const b = Math.sin(Math.PI * t) * (s.arc ?? 0.05) * (st.arc ?? 1), j = i * 3, sw = 0.7 + 0.3 * Math.sin(this.A.arc[i] * 9 + this.fig.mesh[j] * 7); V[j] = mix(A0[j], B0[j], t); V[j + 1] = mix(A0[j + 1], B0[j + 1], t) + b * sw; V[j + 2] = mix(A0[j + 2], B0[j + 2], t); }
    const col = c[st.color || "ink"], E = this.A[{ out: "outEdges", p68: "p68Edges", mesh: "meshEdges", head: "meshEdges", eyes: "eyesEdges" }[k]] || [], a = (st.alpha ?? 1) * (still ? p : 1), w = st.w || 1.5, vis_ = s.fade?.[k] ?? 1;
    if (st.w !== 0) for (const [m, n] of E) { const g = still ? 1 : Math.min(q[m], q[n]), vis = vis_ * (k === "p68" && (this.chin68 ||= this.A.p68.map(([a]) => a < 17))[m] ? s.chin ?? 1 : 1); let al = a * smooth(st.string ? g / 0.04 : (g - (st.late || 0.25)) / (0.98 - (st.late || 0.25))) * vis; if (inFlight) al = a * Math.sin(Math.PI * clamp(g)) * vis; if (fly && st.string) al *= smooth((g - 0.84) / 0.14); /* on the way only the points: no mouth hangs in the air */ if (al > 0.004) lines.add(V[m * 3], V[m * 3 + 1], V[m * 3 + 2], V[n * 3], V[n * 3 + 1], V[n * 3 + 2], fly && st.string ? tint(c.move, col, smooth((g - 0.6) / 0.4)) : col, al, w); }
    // the figure they leave: its strokes stay tied to the points and let go one by one
    if (fly) { const F = this.A[{ mesh: "p68Edges", eyes: "meshEdges", num: "eyesEdges" }[k]]; if (F && look.strings !== 0) for (const [m, n] of F) { const g = Math.max(q[m], q[n]); if (g < 0.01) continue; const al = smooth(g / 0.08) * (1 - smooth((g - 0.12) / 0.5)) * 0.7 * vis_ * (k === "eyes" ? 0.4 : 1); if (al > 0.01) lines.add(V[m * 3], V[m * 3 + 1], V[m * 3 + 2], V[n * 3], V[n * 3 + 1], V[n * 3 + 2], c.move, al, k === "eyes" ? 1 : 1.8); } }
    const ds = st.dot || 0, trav = (look.traveller || 5.6) * (st.string ? 0.6 : 1);
    for (let i = 0; i < N; i++) { const t = q[i]; if (t <= 0.0005) continue; const go = still ? 0 : 1 - smooth((t - 0.86) / 0.14); const size = mix(ds, trav, go * (fly ? 1 : 0)), al = (ds > 0 ? 1 : go) * vis_ * (still ? p : clamp(t * 12)); if (size > 0.2) dots.add(V[i * 3], V[i * 3 + 1], V[i * 3 + 2], fly && go > 0.02 ? c.move || col : col, al * (st.dotAlpha ?? 1) * (st.string && t < 1 ? 0.4 : 1), size); }
    if (k === "p68" && p > 0.6) { const pa = smooth((p - 0.6) / 0.4) * vis_, pl = this.place("p68", s), f = [0, 0, 0], T = [0, 0, 0]; for (let i = 0; i < 68; i++) { f[0] = this.X(r.p68[i * 2]); f[1] = this.Y(r.p68[i * 2 + 1]); f[2] = -r.v68[i * 3 + 2] / this.H; pl(f, 0, T); const h = i < 17 ? s.chin ?? 1 : 1; if (h > 0.01) dots.add(T[0], T[1], T[2], col, pa * h, (st.mark || 6) * pa); } }
  }
  trace(P, p, s) { // the outline draws itself round him, starting at both shoulders
    if (p <= 0) return; const st = this.look.style.out || {}, c = this.c[st.color || "ink"], v = s.fade?.out ?? 1; if (!st.w) return; for (const [a, b] of this.A.outEdges) { const u = this.A.arc[a], h = Math.min(u, 1 - u) * 2, al = smooth((p * 1.15 - h) / 0.12) * v; if (al > 0) this.lines.add(P[a * 3], P[a * 3 + 1], P[a * 3 + 2], P[b * 3], P[b * 3 + 1], P[b * 3 + 2], c, al, st.w); if (p < 1 && al > 0.02 && al < 0.98) this.dots.add(P[a * 3], P[a * 3 + 1], P[a * 3 + 2], this.c.move, 1, 6); }
  }
  order(k) { // when each point leaves: a soft front that runs down the face
    const c = (this.ord ||= {}); if (c[k]) return c[k]; if (this.fig.mesh[30] === this.fig.mesh[456] && this.fig.mesh[31] === this.fig.mesh[457]) return new Float32Array(N); /* no face yet: keep nothing */ if (k === "head") return (c[k] = Float32Array.from({ length: N }, (_, i) => clamp(Math.hypot(this.fig.mesh[i * 3] - this.fig.mesh[3], this.fig.mesh[i * 3 + 1] - this.fig.mesh[4]) * 2.1 / this.faceUnit))); if (k === "p68") return (c[k] = Float32Array.from({ length: N }, (_, i) => clamp([0.1, 0.0, 0.16, 0.42, 0.5, 0.62, 0.66, 0.22, 0.06, 0.16][this.A.piece[i]] * 1.2 + 0.12 * Math.abs(this.A.arc[i] - 0.5)))); const jit = k === "num" ? 0.2 : 0.03; const y = Float32Array.from({ length: N }, (_, i) => -this.fig.mesh[i * 3 + 1]); let a = Infinity, b = -Infinity; y.forEach((v) => { a = Math.min(a, v); b = Math.max(b, v); });
    return (c[k] = y.map((v, i) => clamp(((v - a) / (b - a)) * (1 - jit) + this.rnd[i] * jit)));
  }

  // The gaze turn: the surface draws back into his two eyes, which become plain balls; each sends out a ray where he looks.
  // Where: the eye corners of the face mesh. Direction: the gaze model's two answers, averaged, so the rays run side by side.
  eyeSpots(m) { return [[33, 133], [362, 263]].map(([a, b]) => [0, 1, 2].map((k) => (m[a * 3 + k] + m[b * 3 + k]) / 2)); }
  looking(r, s, place) {
    const p = s.on.eyes ?? 0, fade = s.fade?.eyes ?? 1, out = smooth(((s.openOf?.eyes ?? s.open) - 0.62) / 0.36) /* on the way back they are gone where the wireframe's eyes are */, k = smooth((p - 0.15) / 0.65) * out * fade; if (k <= 0.01) return;
    const { c, look } = this, T = [0, 0, 0], go = look.six ? smooth(p) : 1 /* they leave the surface's own eyes */, C = this.eyeSpots(this.fig.mesh).map((q) => { const b = place.eyes(q, 0, T).slice(); if (go >= 1) return b; const a = place.head(q, 0, T); return b.map((v, i) => mix(a[i], v, go)); }), B = (look.ball || 0.4) * Math.hypot(...[0, 1, 2].map((i) => C[0][i] - C[1][i])) * k, g = norm([0, 1, 2].map((i) => r.gaze[i] + r.gaze[3 + i])), d = [g[0], -g[1], -g[2]];
    const L = (look.ray || 0.5) * smooth(s.on.gaze ?? 0) * k * (s.sure ?? 1) * (s.lids ?? 1);
    const st = look.style.mesh, { pts, net, K } = this.eyeNet, X = norm(cross([0, 1, 0], d)), Y = cross(d, X), V = pts.map(([a, t]) => { const q = Math.sin(a), m = Math.cos(a); return [0, 1, 2].map((i) => d[i] * m + (X[i] * Math.cos(t) + Y[i] * Math.sin(t)) * q); }), lit = smooth((s.on.gaze ?? 0) / 0.4);
    C.forEach((o, e) => { const b = this.balls[e], u = b.material.uniforms, at = (v, r = 1) => [0, 1, 2].map((i) => o[i] + v[i] * B * r), ring = (a, col, al, w) => { const q = Math.sin(a), m = Math.cos(a), f = (t) => at([0, 1, 2].map((i) => d[i] * m + (X[i] * Math.cos(t) + Y[i] * Math.sin(t)) * q), 1.004); for (let i = 0; i < 40; i++) this.lines.add(...f(i / 40 * 2 * Math.PI), ...f((i + 1) / 40 * 2 * Math.PI), col, al, w); };
      b.visible = true; b.scale.setScalar(B * 0.985); b.position.set(...o); u.paper.value.set(...(c.plate || c.paper)); u.shade.value.set(...(c.plateShade || c.shade));
      for (const [m, n] of net) this.lines.add(...at(V[m]), ...at(V[n]), c.ink, st.alpha * k, st.w); for (const v of V) this.dots.add(...at(v), c.ink, k, st.dot);
      ring(0.50, c.ink, k, 3.2); ring(0.20, c.gaze, k * lit, 3.2);
      if (L > 0.004) { const a = at(d), z = a.map((v, i) => v + d[i] * L); this.lines.add(...a, ...z, c.gaze, 1, look.rayW || 6); this.dots.add(...z, c.gaze, 1, (look.rayW || 6) * 2.4 * Math.min(1, L * 12)); } });
  }

  numbers(r, s, P) {
    const p = s.on.num ?? 0; if (p <= 0.25) return; const { type, c } = this, pl = this.place("num", s), T = [0, 0, 0], sc = mix(1, this.look.layers.num?.s ?? 1, s.open), w = this.numW, h = this.numH, dy = this.look.num?.dy || 0;
    for (let i = 0; i < 128; i++) { const col = i % 8, row = Math.floor(i / 8), v = r.emb[i], a = smooth((p * 1.5 - 0.5 - row / 16 * 0.45) / 0.35) * (s.fade?.num ?? 1); if (a <= 0) continue; pl([this.center[0] + (col - 3.5) / 8 * w, this.center[1] - (row - 7.5) / 16 * h + dy, 0], 0, T); const k = clamp(Math.abs(v) * 5.5); const t = (v < 0 ? "-" : "") + "." + String(Math.min(99, Math.round(Math.abs(v) * 100))).padStart(2, "0"); type.text(t, [T[0], T[1] - 0.0105 * sc, T[2]], [1, 0, 0], [0, 1, 0], this.look.num?.em || 0.042 * sc, v > 0.13 ? c.gaze : c.ink, a * mix(0.45, 1, k), 0.5, 0.62); }
  }

  head6d(r, s, place) { // head direction from the pose model: a ring around the head and its axis
    const a = s.on.pose ?? 0; if (a <= 0) return; const R = r.rot, ax = (k) => [R[k], -R[3 + k], -R[6 + k]], X = ax(0), Y = ax(1), Z = ax(2), { lines, c } = this, T = [0, 0, 0]; const h = this.look.poseOn || "head"; place[h]([this.center[0], this.center[1], 0], 0, T); const rad = 0.36 * mix(1, this.look.layers[h]?.s ?? 1, s.open), K = 72;
    for (let j = 0; j < K * smooth(a); j++) { const f = (t) => [0, 1, 2].map((k) => T[k] + (X[k] * Math.cos(t) + Z[k] * Math.sin(t)) * rad); lines.add(...f(j / K * 6.2832), ...f((j + 1) / K * 6.2832), c.ink, 0.8 * s.open, 1.4); }
  }

  leaders(r, s, place, P) { // the construction lines of an exploded drawing: the same five points through every layer
    const a = (this.look.leader ?? 0.5) * s.open; if (a <= 0.01) return; const { lines, c, look } = this, five = [0, 1, 2, 3, 4].map((i) => [this.X(r.five[i * 2]), this.Y(r.five[i * 2 + 1]), 0]); const seq = look.leaderSeq || ["pic", "cut", "p68", "mesh", "head", "eyes", "num"]; const T = [0, 0, 0], U = [0, 0, 0];
    for (let i = 0; i < 5; i++) for (let j = 0; j + 1 < seq.length; j++) { const n = seq[j + 1], v = n === "cut" ? smooth((s.on.cut ?? 1)) : smooth(s.on[n] ?? 0); if (v <= 0) continue; place[seq[j]](five[i], 0, T); place[n](five[i], 0, U); for (const q of [T, U]) q[2] = q[2]; const col = i < 2 ? c.gaze : c.leader || c.ink; lines.add(...T, mix(T[0], U[0], v), mix(T[1], U[1], v), mix(T[2], U[2], v), col, a * (i < 2 ? 1 : 0.8), look.leaderW || 1.1); }
  }

  frames(s, place) { // a hairline round each drawing's sheet
    const f = this.look.sheet; if (!f) return; const { lines, c } = this, T = [0, 0, 0]; const [cx, cy] = this.look.anchor;
    for (const k of f.on) { const v = smooth(s.on[k] ?? 0) * s.open; if (v <= 0.01) continue; const q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => { this.place(k, s)([cx + a * f.w / 2, cy + b * f.h / 2, 0], 0, T); return T.slice(); }); for (let i = 0; i < 4; i++) lines.add(...q[i], ...q[(i + 1) % 4], c.ink, f.alpha * v, f.lw || 1.1); }
  }

  labels(s, place) {
    const L = this.look.labels; if (!L) return; const T = [0, 0, 0];
    for (const l of L) { const v = smooth(((l.of === "pic" ? 1 : s.on[l.of] ?? 0) - 0.6) / 0.4) * smooth((s.open - 0.86) / 0.14) * (s.words ?? 1) * (l.of === "head" && !this.look.six ? 1 - smooth((s.on.eyes ?? 0) / 0.4) : 1) * (ON_FACE.has(l.of) ? smooth(((s.sure ?? 1) - 0.5) / 0.5) : 1); if (v <= 0.01) continue; const an = this.look.anchor; this.place(l.of, s)([an[0], an[1], 0], 0, T);
      if (ON_FACE.has(l.of) && s.mid) { const p = this.look.layers[l.of], e = s.openOf?.[l.of] ?? s.open; T[0] = STAND[0] + (p.x || 0) * e; T[1] = (p.y || 0) * e; }
      const u = this.look.labelU || [1, 0, 0], vv = [0, 1, 0]; const d = l.of === "cut" ? s.depth || 0 : 0, f = l.of === "head" && s.does ? smooth(s.on.face ?? 0) : 0, word = d > 0.5 ? "Depth" : f > 0.5 ? s.does.word || "Expression" : l.text; const seen = f > 0.5 ? s.does.show ?? 1 : 1; this.type.text(word, [T[0] + l.dx, T[1] + l.dy, T[2] + (l.dz || 0)], u, vv, this.look.labelEm || 0.05, this.c.ink, v * seen * smooth(Math.abs(d - 0.5) / 0.3) * (f > 0 && f < 1 ? smooth(Math.abs(f - 0.5) / 0.3) : 1), l.align ?? 0.5);
      if (f > 0.5) { const z = T[2] + (l.dz || 0), x0 = T[0] + l.dx - 0.16, k = v * seen * smooth((f - 0.5) / 0.5), k2 = v * smooth((f - 0.5) / 0.5), bar = (y, q, a) => { this.lines.add(x0, y, z, x0 + 0.32, y, z, this.c.leader, a * 0.45, 5); if (q > 0.02) this.lines.add(x0, y, z + 0.002, x0 + 0.32 * clamp(q), y, z + 0.002, this.c.gaze, a, 8); };
        bar(T[1] + l.dy - 0.045, s.does.strength, k); if (s.does.also) { const a = k2 * smooth((s.does.more - 0.25) / 0.3); this.type.text(s.does.also, [T[0] + l.dx, T[1] + l.dy - (this.look.second || 0.125), z], u, vv, this.look.labelEm || 0.05, this.c.ink, a, 0.5); bar(T[1] + l.dy - (this.look.second || 0.125) - 0.045, s.does.more, a); } } } // how strongly
  }

  // ---- camera: starts as the webcam's own view, then leaves it
  camera(s, jx = 0, jy = 0, ax = 0, ay = 0) {
    const C = this.look.cam, k = s.cam ?? s.open, fov0 = 28, d0 = 0.5 / Math.tan(fov0 / 2 * Math.PI / 180); const fit = Math.max(1, this.asp / this.cam.aspect);
    const v = { ...C, ...(s.view || {}) }; const yaw = mix(0, v.yaw, k) * Math.PI / 180, pitch = mix(0, v.pitch, k) * Math.PI / 180, fov = mix(fov0, v.fov, k); const half = Math.exp(mix(Math.log(0.5), Math.log(v.half), k)); const dist = half / Math.tan(fov / 2 * Math.PI / 180);
    const t = [mix(0, v.x, k), mix(0, v.y, k), mix(0, v.z, k)]; const dir = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)]; const cam = this.cam; cam.fov = fov; cam.near = Math.max(0.03, dist * 0.02); cam.far = dist + 30;
    const right = [Math.cos(yaw), 0, -Math.sin(yaw)], up = [-Math.sin(yaw) * Math.sin(pitch), Math.cos(pitch), -Math.cos(yaw) * Math.sin(pitch)]; const lens = (v.lens || 0) * k;
    cam.position.set(...[0, 1, 2].map((i) => t[i] + dir[i] * dist + right[i] * ax * lens + up[i] * ay * lens)); cam.up.set(0, 1, 0); cam.lookAt(...[0, 1, 2].map((i) => t[i] + right[i] * ax * lens + up[i] * ay * lens));
    cam.updateProjectionMatrix(); const fd = dist - (v.focus || 0); // shear so that the focus plane stays still under the moving lens
    cam.projectionMatrix.elements[8] += -ax * lens / fd / (Math.tan(fov / 2 * Math.PI / 180) * cam.aspect) * 1 + jx * 2 / this.vw; cam.projectionMatrix.elements[9] += -ay * lens / fd / Math.tan(fov / 2 * Math.PI / 180) + jy * 2 / this.vh;
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert(); shared.focus.value = dist; void fit;
  }

  render(s, samples = 1) {
    const gl = this.gl; if (samples <= 1) { this.camera(s); gl.setRenderTarget(this.rtS); gl.clear(); gl.render(this.scene, this.cam); this.fsq.material = this.outM; this.outM.uniforms.src.value = this.rtS.texture; gl.setRenderTarget(null); gl.render(this.fsS, this.fsC); return; }
    gl.setRenderTarget(this.rtA); gl.setClearColor(0, 0); gl.clear();
    for (let i = 0; i < samples; i++) this.addSample(s, i, samples);
    this.resolve();
  }
  begin() { this.gl.setRenderTarget(this.rtA); this.gl.setClearColor(0, 0); this.gl.clear(); }
  addSample(s, i, n) {
    const gl = this.gl, h = (b, k) => { let f = 1, r = 0; while (k > 0) { f /= b; r += f * (k % b); k = Math.floor(k / b); } return r; }; const jx = h(2, i + 1) - 0.5, jy = h(3, i + 1) - 0.5, th = i * 2.399963, rr = Math.sqrt((i + 0.5) / n);
    this.camera(s, jx, jy, Math.cos(th) * rr, Math.sin(th) * rr); gl.setRenderTarget(this.rtS); gl.clear(); gl.render(this.scene, this.cam); this.fsq.material = this.addM; this.addM.uniforms.src.value = this.rtS.texture; this.addM.uniforms.k.value = 1 / n; gl.setRenderTarget(this.rtA); gl.render(this.fsS, this.fsC);
  }
  resolve() { this.fsq.material = this.outM; this.outM.uniforms.src.value = this.rtA.texture; this.gl.setRenderTarget(null); this.gl.render(this.fsS, this.fsC); }
}
const tint = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
