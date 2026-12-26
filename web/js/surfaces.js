// Surfaces: the picture, the person cut out of it, the relief of the depth model and the face as a solid.
import * as THREE from "three";
import { shared } from "./draw.js";
const G3 = THREE.GLSL3;
const tex8 = (w, h) => { const t = new THREE.DataTexture(new Uint8Array(w * h), w, h, THREE.RedFormat, THREE.UnsignedByteType);
  t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1; t.needsUpdate = true; return t; };

const tex16 = (w, h) => { const t = new THREE.DataTexture(new Uint16Array(w * h), w, h, THREE.RedFormat, THREE.HalfFloatType);
  t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1; t.needsUpdate = true; return t; };

// Mask and depth, cleaned on the GPU: the mask's edge follows the picture's edges (joint bilateral), depth is smoothed.
export class Maps {
  constructor(gl, layout, light = false) {
    this.gl = gl;
    const [mh, mw] = layout.byName.mask.shape, [dh, dw] = layout.byName.depth.shape;
    this.maskRaw = tex8(mw, mh); this.depthRaw = tex16(dw, dh);
    const rt = (w, h) => new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
    const [w_, h_] = light ? [640, 360] : [960, 540]; this.mask = rt(w_, h_); this.maskT = rt(w_, h_); this.soft = rt(240, 135); this.softT = rt(240, 135); this.wide = rt(240, 135); this.depth = rt(512, 288); this.depthT = rt(512, 288);
    this.cam = new THREE.Camera(); this.q = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)); this.sc = new THREE.Scene(); this.sc.add(this.q);
    const vs = `out vec2 uv_; void main(){uv_=position.xy*.5+.5; gl_Position=vec4(position.xy,0.,1.);}`;
    const m = (fs, u) => new THREE.ShaderMaterial({ glslVersion: G3, vertexShader: vs, fragmentShader: fs, uniforms: u, depthTest: false, depthWrite: false });
    this.jb = m(`in vec2 uv_; out vec4 o; uniform sampler2D src, img; uniform vec2 px; uniform float flip, sig;
      void main(){ vec3 c0=texture(img,uv_).rgb; float s=0.,w=0.; for(int y=-5;y<=5;y++)for(int x=-5;x<=5;x++){ ${light ? "if(((x+y)&1)!=0) continue; " : ""}vec2 d=vec2(x,y); vec2 u=uv_+d*px; vec3 c=texture(img,u).rgb-c0;
        float k=exp(-dot(d,d)/18.)*exp(-dot(c,c)/sig); s+=k*texture(src,flip>.5?vec2(u.x,1.-u.y):u).r; w+=k; } o=vec4(s/w,0.,0.,1.); }`,
      { src: { value: null }, img: { value: null }, px: { value: new THREE.Vector2(3 / 960, 3 / 540) }, flip: { value: 1 }, sig: { value: 0.012 } });
    this.bl = m(`in vec2 uv_; out vec4 o; uniform sampler2D src; uniform vec2 dir; uniform float flip;
      void main(){ float s=0.,w=0.; for(int i=-8;i<=8;i++){ float k=exp(-float(i*i)/24.); vec2 u=uv_+dir*float(i); s+=k*texture(src,flip>.5?vec2(u.x,1.-u.y):u).r; w+=k;} o=vec4(s/w,0.,0.,1.); }`,
      { src: { value: null }, dir: { value: new THREE.Vector2() }, flip: { value: 0 } });
  }
  pass(mat, target, set) {
    for (const [k, v] of Object.entries(set)) { const u = mat.uniforms[k]; if (v && v.length === 2) u.value.set(v[0], v[1]); else u.value = v; }
    this.q.material = mat; this.gl.setRenderTarget(target); this.gl.render(this.sc, this.cam); this.gl.setRenderTarget(null);
  }
  update(rec, img, grow = 1) { // grow: how much a small face is enlarged elsewhere; its depth is smoothed over a smaller patch
    this.maskRaw.image.data.set(rec.mask); this.maskRaw.needsUpdate = true; this.depthRaw.image.data.set(rec.depth); this.depthRaw.needsUpdate = true;
    this.pass(this.jb, this.maskT, { src: this.maskRaw, img, flip: 1 }); this.pass(this.jb, this.mask, { src: this.maskT.texture, img, flip: 0 });
    this.pass(this.bl, this.softT, { src: this.mask.texture, dir: [1 / 240, 0], flip: 0 }); this.pass(this.bl, this.soft, { src: this.softT.texture, dir: [0, 1 / 135], flip: 0 });
    this.pass(this.bl, this.softT, { src: this.soft.texture, dir: [2.2 / 240, 0], flip: 0 }); this.pass(this.bl, this.wide, { src: this.softT.texture, dir: [0, 2.2 / 135], flip: 0 });
    this.pass(this.bl, this.depthT, { src: this.depthRaw, dir: [1.05 / 512 / grow, 0], flip: 1 }); this.pass(this.bl, this.depth, { src: this.depthT.texture, dir: [0, 1.05 / 288 / grow], flip: 0 });
  }
}

// A flat sheet that carries the picture (whole, or only the person), with a soft shadow of the layer above it.
export function sheetMaterial() {
  return new THREE.ShaderMaterial({ glslVersion: G3, transparent: true, side: THREE.DoubleSide,
    uniforms: { img: { value: null }, mask: { value: null }, soft: { value: null }, wide: { value: null }, mode: { value: 0 }, alpha: { value: 1 }, hole: { value: 0 }, holeCol: { value: new THREE.Vector3() }, holeSh: { value: 0.42 }, dmap: { value: null }, wipe: { value: 0 }, gain: { value: 44 }, dLo: { value: 0.4 }, dHi: { value: 1 }, dA: { value: new THREE.Vector3(0.13, 0.29, 0.27) }, dB: { value: new THREE.Vector3(0.95, 0.96, 0.93) }, unit: shared.unit,
      shA: { value: 0 }, shOff: { value: new THREE.Vector2() }, shWide: { value: 0 }, shScale: { value: 1 }, sat: { value: 1 }, fade: { value: 0 }, fadeCol: { value: new THREE.Vector3() }, round: { value: 0 }, aspect: { value: 16 / 9 }, back: { value: 0 } },
    vertexShader: `out vec2 t; uniform float aspect; void main(){ t=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);} `,
    fragmentShader: `in vec2 t; out vec4 o; uniform sampler2D img,mask,soft,wide; uniform float mode,alpha,hole,shA,shWide,sat,fade,round,aspect,shScale,back; uniform vec3 holeCol,fadeCol; uniform float holeSh,wipe,dLo,dHi,unit,gain; uniform sampler2D dmap; uniform vec3 dA,dB; uniform vec2 shOff;
      void main(){ vec3 c=texture(img,t).rgb; float m=smoothstep(.35,.65,texture(mask,t).r); float a=alpha;
        if(mode<.5){ vec2 q=(t-.5-shOff)/shScale+.5; float s=mix(texture(soft,q).r,texture(wide,q).r,shWide); 
          c=mix(c,mix(vec3(dot(c,vec3(.3,.59,.11))),c,sat),1.); c=mix(c,fadeCol,fade);
          float rim=0.; for(int i=0;i<24;i++){ float a_=float(i)*2.39996, r_=sqrt((float(i)+.5)/24.)*.016; rim+=1.-smoothstep(.35,.65,texture(mask,t+vec2(-.007/aspect,.012)+vec2(cos(a_)/aspect,sin(a_))*r_).r); } rim/=24.; vec3 h=holeCol*(1.-holeSh*rim);
          c*=1.-shA*s; h*=1.-shA*.35*s; float mh=max(m,smoothstep(.07,.26,texture(soft,t).r)); c=mix(c,h,mh*hole); /* a little larger than he is: no hair or ear left on the hole's edge */ }
        else { a*=m; if(wipe>0.){ float d=texture(dmap,t).r, v=clamp((d-dLo)/(dHi-dLo),0.,1.); vec3 k=mix(dA,dB,v); { vec2 h=vec2(.0065/aspect,.0065)*44./gain; float gx=texture(dmap,t+vec2(h.x,0.)).r-texture(dmap,t-vec2(h.x,0.)).r, gy=texture(dmap,t+vec2(0.,h.y)).r-texture(dmap,t-vec2(0.,h.y)).r; vec3 n=normalize(vec3(-gx*gain*gain/44.,-gy*gain*gain/44.,1.)); float l=dot(n,normalize(vec3(-.5,.6,.62))); k*=clamp(.42+.92*l,.35,1.25); } // light from the top left,, no height lines: on a face from the front they turn into a grimace
            float e=wipe*1.12-.06; c=mix(c,k,1.-smoothstep(e-.03,e+.03,1.-t.y)); } if(back>.5&&!gl_FrontFacing) c=mix(c,holeCol,.85); }
        if(round>0.){ vec2 p=(t-.5)*vec2(aspect,1.); vec2 b=vec2(aspect,1.)*.5-round; float d=length(max(abs(p)-b,0.))-round; float w=fwidth(d); a*=1.-smoothstep(-w,w,d);} 
        if(a<.004)discard; o=vec4(c,a);} ` });
}

// The face as a solid made of the landmark model's 468 points: his own picture on it, or plain paper with height lines.
const subdivide = (tris, n) => { // Loop subdivision as a table of weights, applied to fresh points on every frame
  const E = new Map(), key = (a, b) => (a < b ? a * 1e5 + b : b * 1e5 + a), nb = Array.from({ length: n }, () => new Set()), rim = Array.from({ length: n }, () => []);
  for (const t of tris) for (let i = 0; i < 3; i++) { const a = t[i], b = t[(i + 1) % 3], c = t[(i + 2) % 3]; nb[a].add(b); nb[b].add(a); const k = key(a, b); if (!E.has(k)) E.set(k, { a, b, o: [], id: n + E.size }); E.get(k).o.push(c); }
  for (const e of E.values()) if (e.o.length === 1) { rim[e.a].push(e.b); rim[e.b].push(e.a); }
  const W = []; for (let v = 0; v < n; v++) { if (rim[v].length) W.push([[v, 0.75], ...rim[v].slice(0, 2).map((j) => [j, 0.125])]); else { const k = nb[v].size, b = k === 3 ? 3 / 16 : 3 / (8 * k); W.push([[v, 1 - k * b], ...[...nb[v]].map((j) => [j, b])]); } }
  for (const e of E.values()) W.push(e.o.length === 1 ? [[e.a, 0.5], [e.b, 0.5]] : [[e.a, 0.375], [e.b, 0.375], [e.o[0], 0.125], [e.o[1], 0.125]]);
  const T = []; for (const [a, b, c] of tris) { const x = E.get(key(a, b)).id, y = E.get(key(b, c)).id, z = E.get(key(c, a)).id; T.push([a, x, z], [x, b, y], [z, y, c], [x, y, z]); }
  const at = new Uint32Array(W.length + 1), from = [], by = []; W.forEach((l, i) => { for (const [j, w] of l) { from.push(j); by.push(w); } at[i + 1] = from.length; }); return { at, from: Uint32Array.from(from), by: Float64Array.from(by), T, n: W.length };
};
export class FaceSolid {
  constructor(tris, order) {
    this.sub = []; let cnt = 468; for (let i = 0; i < 2; i++) { const s = subdivide(tris, cnt); this.sub.push(s); tris = s.T; cnt = s.n; }
    this.tris = Uint32Array.from(tris.flat()); this.g = new THREE.BufferGeometry();
    for (const [k, n] of [["position", 3], ["normal", 3], ["uv", 2], ["hgt", 1], ["rev", 1], ["act", 1]]) this.g.setAttribute(k, new THREE.BufferAttribute(new Float32Array(cnt * n), n).setUsage(THREE.DynamicDrawUsage));
    this.g.setIndex(tris.flat());
    this.m = new THREE.ShaderMaterial({ glslVersion: G3, transparent: true, side: THREE.DoubleSide,
      uniforms: { ...shared, img: { value: null }, paper: { value: new THREE.Vector3(1, 1, 1) }, ink: { value: new THREE.Vector3() }, shade: { value: new THREE.Vector3() }, skin: { value: 0 }, alpha: { value: 1 }, lines: { value: 1 }, hs: { value: 0.018 }, top: { value: 1 }, light: { value: new THREE.Vector3(-0.45, 0.55, 0.7).normalize() }, reveal: { value: 1 }, lw: { value: 1.2 }, sheet: { value: 0 }, heat: { value: new THREE.Vector3() }, warm: { value: 0 } },   // act, heat: where his face moves, and the color it takes there
        // sheet: a flat face shape, the same paper on both sides
      vertexShader: `in float hgt; in float rev; in float act; out vec3 N; out vec2 t; out float H; out float V; out float A; void main(){ N=normal; t=uv; H=hgt; V=rev; A=act; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);} `,
      fragmentShader: `in vec3 N; in vec2 t; in float H; in float V; in float A; out vec4 o; uniform sampler2D img; uniform vec3 paper,ink,shade,light,heat; uniform float warm,skin,alpha,lines,hs,top,reveal,unit,lw,sheet;
        void main(){ if(V>reveal)discard; vec3 n=sheet>.5?vec3(0.,0.,1.):normalize(N); float l=clamp(dot(n,light)*.5+.5,0.,1.); vec3 c=mix(shade,paper,smoothstep(.25,.95,l)); if(skin>0.) c=mix(c,texture(img,t).rgb,skin); { float q=clamp(A,0.,1.)*warm; c=mix(c,c*mix(vec3(1.),heat,.55)+heat*.18,smoothstep(.04,.75,q)); }
          float f=H/hs, w=fwidth(f); float d=abs(fract(f-.5)-.5)/w; float k=1.-smoothstep(lw*unit*.5-.5,lw*unit*.5+.5,d); k*=1.-smoothstep(.5,1.2,w); k*=1.-smoothstep(top-hs*2.2,top-hs*1.6,H); c=mix(c,ink,k*lines);
          if(!gl_FrontFacing&&sheet<.5) c=mix(shade,paper,.35); o=vec4(c,alpha);} ` });
    this.mesh = new THREE.Mesh(this.g, this.m); this.mesh.frustumCulled = false; this.mesh.renderOrder = order;
  }
  fine(v, n) { // flat tables: the nested ones took most of a frame on the board
    this.sub.forEach(({ at, from, by, n: N }, l) => { const o = ((this.buf ||= {})[`${l}/${n}`] ||= new Float32Array(N * n)); for (let i = 0; i < N; i++) { const e = at[i + 1]; for (let k = 0; k < n; k++) { let s = 0; for (let q = at[i]; q < e; q++) s += v[from[q] * n + k] * by[q]; o[i * n + k] = s; } } v = o; }); return v; }
  set(pos, uv, hgt, rev, act) {
    const A = this.g.attributes, P = A.position.array, N = A.normal.array, F = this.tris; P.set(this.fine(pos, 3)); A.uv.array.set(this.fine(uv, 2)); A.hgt.array.set(this.fine(hgt, 1)); if (rev) A.rev.array.set(this.fine(rev, 1)); if (act) A.act.array.set(this.fine(act, 1)); N.fill(0);
    for (let t = 0; t < F.length; t += 3) {
      const a = F[t], b = F[t + 1], c = F[t + 2], ax = P[a * 3], ay = P[a * 3 + 1], az = P[a * 3 + 2], ux = P[b * 3] - ax, uy = P[b * 3 + 1] - ay, uz = P[b * 3 + 2] - az, vx = P[c * 3] - ax, vy = P[c * 3 + 1] - ay, vz = P[c * 3 + 2] - az;
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      N[a * 3] += nx; N[a * 3 + 1] += ny; N[a * 3 + 2] += nz; N[b * 3] += nx; N[b * 3 + 1] += ny; N[b * 3 + 2] += nz; N[c * 3] += nx; N[c * 3 + 1] += ny; N[c * 3 + 2] += nz;
    }
    for (const a of Object.values(A)) a.needsUpdate = true;
  }
}

// The whole head and shoulders as a relief, from the depth model, cut by the person mask.
export class Relief {
  constructor(order, nx = 400, ny = 225) {
    const g = new THREE.PlaneGeometry(1, 1, nx, ny);
    this.m = new THREE.ShaderMaterial({ glslVersion: G3, transparent: true, side: THREE.DoubleSide,
      uniforms: { ...shared, img: { value: null }, mask: { value: null }, depth: { value: null }, wh: { value: new THREE.Vector2(16 / 9, 1) }, amp: { value: 0.6 }, d0: { value: 0.6 }, off: { value: new THREE.Vector3() }, piv: { value: new THREE.Vector2() }, sc: { value: 1 },
        paper: { value: new THREE.Vector3(1, 1, 1) }, ink: { value: new THREE.Vector3() }, shade: { value: new THREE.Vector3() }, skin: { value: 0 }, lines: { value: 1 }, nl: { value: 60 }, lw: { value: 1.2 }, alpha: { value: 1 }, reveal: { value: 1 }, light: { value: new THREE.Vector3(-0.45, 0.55, 0.7).normalize() }, crop: { value: new THREE.Vector4(0, 0, 1, 1) } },
      vertexShader: `uniform sampler2D depth; uniform vec2 wh,piv; uniform vec3 off; uniform float amp,d0,sc; out vec2 t; out float D; out vec3 P;
        void main(){ t=uv; D=texture(depth,uv).r; vec2 p=(uv-.5)*wh; p=piv+(p-piv)*sc; P=vec3(p,(D-d0)*amp*sc); gl_Position=projectionMatrix*modelViewMatrix*vec4(P+off,1.);} `,
      fragmentShader: `in vec2 t; in float D; in vec3 P; out vec4 o; uniform sampler2D img,mask,depth; uniform vec2 wh; uniform vec4 crop; uniform vec3 paper,ink,shade,light; uniform float amp,d0,skin,lines,nl,lw,alpha,reveal,unit;
        void main(){ float m=texture(mask,t).r; if(t.x<crop.x||t.y<crop.y||t.x>crop.z||t.y>crop.w)discard; float a=smoothstep(.45,.6,m)*alpha; if(a<.01)discard; float h=.004; float gx=(texture(depth,t+vec2(h/wh.x,0.)).r-texture(depth,t-vec2(h/wh.x,0.)).r)*amp/(2.*h), gy=(texture(depth,t+vec2(0.,h)).r-texture(depth,t-vec2(0.,h)).r)*amp/(2.*h);
          vec3 n=normalize(vec3(-gx,-gy,1.)); if(n.z<.10)discard; float l=clamp(dot(n,light)*.5+.5,0.,1.); vec3 c=mix(shade,paper,smoothstep(.35,.95,l)); c=mix(c,texture(img,t).rgb,skin);
          float d_=texture(depth,t).r; float f=d_*nl, w=fwidth(f); float d=abs(fract(f-.5)-.5)/w; float k=1.-smoothstep(lw*unit*.5-.5,lw*unit*.5+.5,d); k*=1.-smoothstep(.45,1.,w); c=mix(c,ink,k*lines); o=vec4(c,a);} ` });
    this.mesh = new THREE.Mesh(g, this.m); this.mesh.frustumCulled = false; this.mesh.renderOrder = order;
  }
}
