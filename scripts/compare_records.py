"""The same clip through the CPU and through the NPU: how far apart are the results the picture is drawn from?

    .venv/bin/python scripts/compare_records.py CPU_FOLDER NPU_FOLDER       # both hold raw.npz of scripts/run_clip.py

The landmark mesh may come from another model in older recordings (timing.json, "landmarks"); eyes, gaze and hr are cropped after it.
"""
import os
import sys

import numpy as np

a, b = (dict(np.load(os.path.join(p, "raw.npz"))) for p in sys.argv[1:3])
n = min(len(a["t"]), len(b["t"]))
size = np.ptp(b["mesh"][:n, :, 1], axis=1)
print(f"{os.path.basename(sys.argv[2].rstrip('/'))}: {n} frames, face {np.median(size):.0f} px high")
for k in ("box", "p68", "hr", "eyes", "mesh"):
    last = 3 if k == "mesh" else 2
    d = np.linalg.norm((a[k][:n] - b[k][:n]).reshape(n, -1, last)[..., :2], axis=-1).mean(1)
    print(f"  {k:5s} median {np.median(d):.2f} px, p95 {np.percentile(d, 95):.2f} px, {np.median(d / size) * 100:.2f} % of the face")
g = np.degrees(np.arccos(np.clip((a["gaze"][:n] * b["gaze"][:n]).sum(-1), -1, 1)))
r = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", a["rot"][:n], b["rot"][:n]) - 1) / 2, -1, 1)))
print(f"  gaze  median {np.median(g):.2f} deg, p95 {np.percentile(g, 95):.2f}; head median {np.median(r):.2f} deg, p95 {np.percentile(r, 95):.2f}")
d = np.abs(a["depth"][:n:10] - b["depth"][:n:10]).mean() / np.ptp(a["depth"][:n:10])
print(f"  person mask {np.abs(a['mask'][:n].astype(int) - b['mask'][:n]).mean():.2f} of 255, depth {d * 100:.2f} % of its range (mean)")
x, y = a["attr"][:n, 0], b["attr"][:n, 0]
print(f"  eyes closed: mean difference {np.abs(x - y).mean():.3f}; closed on {int((x > .5).sum())} frames (CPU), {int((y > .5).sum())} (NPU), different on {int(((x > .5) != (y > .5)).sum())}")
