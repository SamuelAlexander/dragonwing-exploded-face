// Drawing primitives: hairlines, dots, sheets, relief and digits. Every color is plain sRGB and is
// written as is, so the camera picture on screen is the camera picture.
import * as THREE from "three";
THREE.ColorManagement.enabled = false;

export const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);

const quad = () => {
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0]), 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  return g;
};

class Batch {
  constructor(max, attrs, material, order) {
    this.max = max; this.n = 0;
    this.g = quad(); this.a = {};
    for (const [k, s] of Object.entries(attrs)) {
      const b = new THREE.InstancedBufferAttribute(new Float32Array(max * s), s);
      b.setUsage(THREE.DynamicDrawUsage); this.g.setAttribute(k, b); this.a[k] = b;
    }
    this.mesh = new THREE.Mesh(this.g, material);
    this.mesh.frustumCulled = false; this.mesh.renderOrder = order;
  }
  begin() { this.n = 0; }
  end() {
    this.g.instanceCount = this.n; this.mesh.visible = this.n > 0;
    for (const b of Object.values(this.a)) { b.clearUpdateRanges(); b.addUpdateRange(0, this.n * b.itemSize); b.needsUpdate = true; }
  }
}

export const shared = { res: { value: new THREE.Vector2(1920, 1080) }, unit: { value: 1 }, focus: { value: 2 }, flat_: { value: 0 } };
// flat_: 1 when the layers lie on the picture: strokes then sit a hair in front of it. unit: pixels per 1080 px of height. focus: distance at which a stroke has its nominal width.

const LINE_VS = `
in vec3 a; in vec3 b; in vec4 ca; in vec4 cb; in float w; uniform vec2 res; uniform float unit, focus, atten, flat_; out vec4 vC; out float vS; out float vW;
void main(){
  vec4 A=projectionMatrix*modelViewMatrix*vec4(a,1.), B=projectionMatrix*modelViewMatrix*vec4(b,1.);
  float nz=.02; if(A.w<nz&&B.w<nz){gl_Position=vec4(2.,2.,2.,1.);return;}
  if(A.w<nz){A=mix(A,B,(nz-A.w)/(B.w-A.w));} if(B.w<nz){B=mix(B,A,(nz-B.w)/(A.w-B.w));}
  vec2 sa=A.xy/A.w*res*.5, sb=B.xy/B.w*res*.5; vec2 d=sb-sa; float L=length(d); d=L>1e-4?d/L:vec2(1.,0.);
  vec4 P=position.x<.5?A:B; float at=mix(1.,clamp(focus/P.w,.35,4.),atten);
  float ww=w*unit*at; float px=max(ww,1.); vW=px; float half_=px*.5+1.;
  vec2 off=vec2(-d.y,d.x)*position.y*half_+d*(position.x<.5?-1.:1.)*px*.35;
  P.xy+=off/(res*.5)*P.w; P.z-=.0006*flat_*P.w; gl_Position=P; vS=position.y*half_;
  vC=position.x<.5?ca:cb; vC.a*=min(1.,ww/1.);
}`;
const LINE_FS = `in vec4 vC; in float vS; in float vW; out vec4 o; void main(){ float a=clamp(vW*.5+.5-abs(vS),0.,1.); if(vC.a*a<.003)discard; o=vec4(vC.rgb,vC.a*a);} `;

const base = (o) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, transparent: true, depthWrite: false, ...o });

export class Lines extends Batch {
  constructor(max = 20000, order = 10, atten = 0.6) {
    super(max, { a: 3, b: 3, ca: 4, cb: 4, w: 1 }, base({ vertexShader: LINE_VS, fragmentShader: LINE_FS,
      uniforms: { ...shared, atten: { value: atten } }, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }), order);
  }
  add(ax, ay, az, bx, by, bz, c, alphaA, w, alphaB = alphaA, c2 = c) {
    if (this.n >= this.max || (alphaA <= 0.003 && alphaB <= 0.003)) return;
    const i = this.n++, A = this.a.a.array, B = this.a.b.array, C = this.a.ca.array, D = this.a.cb.array;
    A[i * 3] = ax; A[i * 3 + 1] = ay; A[i * 3 + 2] = az; B[i * 3] = bx; B[i * 3 + 1] = by; B[i * 3 + 2] = bz;
    C[i * 4] = c[0]; C[i * 4 + 1] = c[1]; C[i * 4 + 2] = c[2]; C[i * 4 + 3] = alphaA;
    D[i * 4] = c2[0]; D[i * 4 + 1] = c2[1]; D[i * 4 + 2] = c2[2]; D[i * 4 + 3] = alphaB;
    this.a.w.array[i] = w;
  }
}

const DOT_VS = `in vec3 c; in vec4 col; in float s; in float ring; uniform vec2 res; uniform float unit, focus, atten; out vec2 q; out vec4 vC; out float R; out float G;
void main(){ vec4 P=projectionMatrix*modelViewMatrix*vec4(c,1.); if(P.w<.02){gl_Position=vec4(2.,2.,2.,1.);return;}
  float at=mix(1.,clamp(focus/P.w,.35,4.),atten); R=max(s*unit*at*.5,.6); G=ring*unit*at; vec2 k=vec2(position.x*2.-1.,position.y); q=k*(R+1.);
  P.xy+=q/(res*.5)*P.w; P.z-=.0006*P.w; gl_Position=P; vC=col; }`;
const DOT_FS = `in vec2 q; in vec4 vC; in float R; in float G; out vec4 o; void main(){ float d=length(q); float a=clamp(R+.5-d,0.,1.); if(G>0.) a*=clamp(d-(R-G)+.5,0.,1.); if(a*vC.a<.003)discard; o=vec4(vC.rgb,vC.a*a);} `;
export class Dots extends Batch {
  constructor(max = 20000, order = 12, atten = 0.6) {
    super(max, { c: 3, col: 4, s: 1, ring: 1 }, base({ vertexShader: DOT_VS, fragmentShader: DOT_FS, uniforms: { ...shared, atten: { value: atten } } }), order);
  }
  add(x, y, z, c, alpha, size, ring = 0) {
    if (this.n >= this.max || alpha <= 0.003) return;
    const i = this.n++; this.a.c.array.set([x, y, z], i * 3); this.a.col.array.set([c[0], c[1], c[2], alpha], i * 4);
    this.a.s.array[i] = size; this.a.ring.array[i] = ring;
  }
}

// ---- type: an atlas of glyphs, instanced as quads that lie in a layer or face the camera
export class Type extends Batch {
  constructor(max = 4000, order = 14, weight = 600) {
    const chars = "0123456789.-+ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz,°%'()/ ";
    const S = 128, N = 10, cv = document.createElement("canvas"); cv.width = cv.height = S * N;
    const x = cv.getContext("2d"); x.font = `${weight} 96px Montserrat`; x.fillStyle = "#fff"; x.textBaseline = "alphabetic";
    const map = {};
    [...chars].forEach((ch, i) => { const cx = i % N, cy = Math.floor(i / N); x.fillText(ch, cx * S + 14, cy * S + 98); map[ch] = [cx, cy, x.measureText(ch).width / 96]; });
    const t = new THREE.CanvasTexture(cv); t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.anisotropy = 16; t.colorSpace = THREE.NoColorSpace;
    super(max, { o: 3, u: 3, v: 3, uvc: 2, col: 4 }, base({
      side: THREE.DoubleSide, uniforms: { tex: { value: t } },
      vertexShader: `in vec3 o; in vec3 u; in vec3 v; in vec2 uvc; in vec4 col; out vec2 t; out vec4 c; void main(){ float X=position.x, Y=position.y*.5+.5;
        vec3 p=o+u*(X*1.3333-.1458)+v*(Y*1.3333-.3125); t=vec2((uvc.x+X)/10.,1.-(uvc.y+1.-Y)/10.); c=col; gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.); }`,
      fragmentShader: `uniform sampler2D tex; in vec2 t; in vec4 c; out vec4 o; void main(){ float a=texture(tex,t).a; if(a*c.a<.004)discard; o=vec4(c.rgb,c.a*a); }` }), order);
    this.map = map; this.tex = t;
  }
  width(s, tab = 0) { let w = 0; for (const ch of s) w += tab && ch >= "0" && ch <= "9" ? tab : this.map[ch][2]; return w; }
  // p: left end of the baseline; u, v: unit vectors; h: em size in world units
  text(s, p, u, v, h, c, alpha, align = 0, tab = 0) {
    if (alpha <= 0.003) return;
    let pen = -this.width(s, tab) * align;
    for (const ch of s) {
      const m = this.map[ch]; const adv = tab && ch >= "0" && ch <= "9" ? tab : m[2];
      const at = pen + (adv - m[2]) / 2; pen += adv;
      if (ch === " " || this.n >= this.max) continue;
      const i = this.n++;
      this.a.o.array.set([p[0] + u[0] * at * h, p[1] + u[1] * at * h, p[2] + u[2] * at * h], i * 3);
      this.a.u.array.set([u[0] * h, u[1] * h, u[2] * h], i * 3); this.a.v.array.set([v[0] * h, v[1] * h, v[2] * h], i * 3);
      this.a.uvc.array.set([m[0], m[1]], i * 2); this.a.col.array.set([c[0], c[1], c[2], alpha], i * 4);
    }
  }
}
