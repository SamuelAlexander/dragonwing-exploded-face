// Reads the tracker's records (docs/MESSAGE.md). A clip is a file of records; live is a record per message.
// half floats arrive as their bits, ready for the GPU; half() reads a single value
const HALF = Float32Array.from({ length: 65536 }, (_, b) => { const e = (b >> 10) & 31, m = b & 1023; return (b & 32768 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : m * 2 ** -24); });   // a table: asked for 65,000 times per frame
export const half = (b) => HALF[b];

export class Layout {
  constructor(l) {
    Object.assign(this, l);
    this.byName = Object.fromEntries(l.fields.map((f) => [f.name, f]));
  }
  view(buffer, base = 0) {
    const rec = {};
    for (const f of this.fields) {
      const n = f.shape.reduce((a, b) => a * b, 1);
      rec[f.name] = f.dtype === "f32" ? new Float32Array(buffer, base + f.offset, n)
        : f.dtype === "f16" ? new Uint16Array(buffer, base + f.offset, n)
        : new Uint8Array(buffer, base + f.offset, n);
    }
    return rec;
  }
}

export class Clip {
  static async open(dir) {
    const c = new Clip();
    c.dir = dir;
    c.layout = new Layout(await (await fetch(`${dir}/layout.json`)).json());
    c.buf = await (await fetch(`${dir}/records.bin`)).arrayBuffer();
    c.n = Math.floor(c.buf.byteLength / c.layout.stride);
    c.recs = Array.from({ length: c.n }, (_, i) => c.layout.view(c.buf, i * c.layout.stride));
    c.images = new Map();
    return c;
  }
  async image(i) {
    if (!this.images.has(i)) {
      const p = fetch(`${this.dir}/frames/${String(i).padStart(5, "0")}.jpg`).then((r) => r.blob())
        .then((b) => createImageBitmap(b, { imageOrientation: "flipY", colorSpaceConversion: "none" }));
      this.images.set(i, p);
      if (this.images.size > 700) { const k = this.images.keys().next().value; (await this.images.get(k)).close(); this.images.delete(k); }
    }
    return this.images.get(i);
  }
}
