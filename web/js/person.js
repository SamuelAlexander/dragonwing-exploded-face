// Which pixels are him, from the person model and the depth model together. Runs in the page for clips, in the worker for live.
import { half } from "./records.js";
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));

// The person model also keeps bits of the chair. The depth model knows they are behind him: keep what both agree on,
// and only the piece that holds his face.
export function person(r, L, depthCut = 0.68) { // -> { mask: 256 x 256, near: how near his face is, 0 to 255 }
  const S = 256, N = 468, [dh, dw] = L.byName.depth.shape, M = new Uint8Array(S * S), D = r.depth; const at = (x, y) => 255 * half(D[clamp(Math.round(y / S * dh), 0, dh - 1) * dw + clamp(Math.round(x / S * dw), 0, dw - 1)]);
  const v = []; for (let i = 0; i < N; i += 6) v.push(at(r.mesh[i * 3] / L.w * S, r.mesh[i * 3 + 1] / L.h * S)); v.sort((a, b) => a - b); const near = v[v.length >> 1], cut = near * depthCut; if (near < 20) { for (let i = 0; i < S * S; i++) M[i] = 255 * clamp((r.mask[i] - 130) / 110); return { mask: M, near }; }
  const fx0 = Math.min(r.mesh[234 * 3], r.mesh[454 * 3]) / L.w * S, fx1 = Math.max(r.mesh[234 * 3], r.mesh[454 * 3]) / L.w * S, chin = r.mesh[152 * 3 + 1] / L.h * S, fw = fx1 - fx0, lip = r.mesh[13 * 3 + 1] / L.h * S - fw * 0.1; // beside the head nothing belongs to him; from the mouth down his shoulders may begin
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const i = y * S + x; if (r.mask[i] <= 130) { M[i] = 0; continue; } let k = clamp((at(x, y) - cut + 6) / 12); if (y < chin) { const o = Math.max(fx0 - x, x - fx1) - fw * 0.16 - Math.max(0, y - lip) * 2.2; k *= clamp(1 - o / 3); } M[i] = 255 * clamp((r.mask[i] - 130) / 110) * k; }
  const seen = new Uint8Array(S * S), q = [clamp(Math.round((fx0 + fx1) / 2), 0, S - 1) + clamp(Math.round(chin - fw * 0.5), 0, S - 1) * S]; seen[q[0]] = 1; while (q.length) { const i = q.pop(), x = i % S; for (const j of [i - S, i + S, x ? i - 1 : -1, x < S - 1 ? i + 1 : -1]) if (j >= 0 && j < S * S && !seen[j] && M[j] > 90) { seen[j] = 1; q.push(j); } }
  for (let i = 0; i < S * S; i++) if (!seen[i] && !(seen[i - 1] || seen[i + 1] || seen[i - S] || seen[i + S])) M[i] = 0; return { mask: M, near };
}
