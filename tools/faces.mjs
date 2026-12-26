// node face.mjs OUT CLIP frame [frame...]: stills of the row with the expression layer
import { writeFileSync } from "node:fs";
const { open, grab } = await import(process.cwd() + "/tools/shot.mjs");
const [out, dir, ...fs] = process.argv.slice(2), { p, close } = await open(8790 + process.pid % 90);
await p.evaluate((c) => info("/data/" + c), dir);
const T = await p.evaluate((c) => trusted("/data/" + c), dir);
for (const f of fs) {
  await p.evaluate((o) => still(o), { clip: "/data/" + dir, look: "bench", f: +f, samples: 16, trust: true, on: { eyes: 0, gaze: 0, num: 0, face: 1 } });
  writeFileSync(`${out}/face-${dir}-${f}.jpg`, await grab(p, "image/jpeg", 0.92)); console.log(dir, f, T[f].does?.word, T[f].does?.strength.toFixed(2));
}
const words = {}; T.forEach((t, i) => { const w = t.does?.word || "-"; (words[w] ||= []).push(i); }); for (const w in words) console.log("  ", w, words[w].length, "frames, first", words[w].slice(0, 3).join(" "));
await close();
