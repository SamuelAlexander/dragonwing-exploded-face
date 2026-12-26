"""How much the drawn lines tremble while he sits still:  .venv/bin/python scripts/check_tremble.py NAME [NAME ...] [--out FILE]

A point's jitter is its distance to the mean of the frame before and after (a steady motion gives 0), in pixels of the 1080-line
film, with the enlargement that small faces get. Only calm frames count: the face moves less than 10 % of its height a second."""
import json, os, sys
import numpy as np
import message
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[1:]; out = args.pop(args.index("--out") + 1) if "--out" in args else None; names = [a for a in args if a != "--out"]
res = {}
for n in names:
    recs, lay = message.read(os.path.join(ROOT, "data", n)); m = np.asarray(recs["mesh"], np.float64)
    size = np.linalg.norm(m[:, 10] - m[:, 152], axis=1); grow = np.clip(0.57 * lay["h"] / np.median(size), 0.9, 2.2) * 1.06
    v = np.linalg.norm(np.gradient(m[:, :, :2].mean(1), axis=0), axis=1) * lay["fps"] / size * 100; calm = v[1:-1] < 10
    r = {"calm_frames": int(calm.sum()), "enlarged": round(float(grow), 2)}
    for k in ("mesh", "p68"):
        p = np.asarray(recs[k], np.float64)[:, :, :2]; j = np.linalg.norm(p[1:-1] - (p[:-2] + p[2:]) / 2, axis=2)[calm] * grow * 1080 / lay["h"]
        r[k] = {"median_px": round(float(np.median(j)), 2), "p95_px": round(float(np.percentile(j, 95)), 2)}
    res[n] = r
print(json.dumps(res, indent=1))
if out:
    json.dump({"what": __doc__.split("\n\n")[1].strip(), "clips": res}, open(out, "w"), indent=1)
