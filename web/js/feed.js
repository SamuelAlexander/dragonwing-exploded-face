// A worker that fetches the live results and decodes their pictures, so neither waits for the drawing (a WebSocket and
// createImageBitmap both go through the page's own thread in Firefox, worker or not).
// To the page: { layout } as text, then { data, bitmap, who, came, done } per result (came, done: clock in ms), or { closed: true }.
import { Layout } from "./records.js";
import { person } from "./person.js";
const JPEG = "image/jpeg", wait = (ms) => new Promise((r) => setTimeout(r, ms));
const picture = async (bytes) => { // it comes upside down, as the GPU wants it
  if (typeof ImageDecoder === "undefined") return createImageBitmap(new Blob([bytes], { type: JPEG }), { colorSpaceConversion: "none" });
  const d = new ImageDecoder({ data: bytes, type: JPEG, colorSpaceConversion: "none" }), { image } = await d.decode(), b = await createImageBitmap(image, { colorSpaceConversion: "none" }); image.close(); d.close(); return b;
};
onmessage = async ({ data: from }) => {
  for (;;) try {
    const text = await (await fetch(`${from}/layout`)).text(), layout = new Layout(JSON.parse(text)); postMessage({ layout: text });
    let n = 0, get = (k) => fetch(`${from}/next?after=${k}`).then(async (r) => ({ n: +r.headers.get("X-N"), buf: await r.arrayBuffer(), came: Date.now() })), coming = get(0);
    for (;;) {
      const m = await coming; if (m.n < n) break; /* the tracker started again */ coming = get(m.n); coming.catch(() => {}); if (m.n === n || !m.buf.byteLength) continue; n = m.n;   // the next is on its way while this one is decoded
      const pic = picture(new Uint8Array(m.buf, layout.stride)), data = m.buf.slice(0, layout.stride), who = person(layout.view(data), layout), bitmap = await pic;
      postMessage({ data, bitmap, who, came: m.came, done: Date.now() }, [data, bitmap, who.mask.buffer]);
    }
  } catch (e) { postMessage({ closed: true, why: String(e) }); await wait(1000); }
};
