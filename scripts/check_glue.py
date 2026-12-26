"""Do the layers sit on the same face? Independent models are compared at the same anatomical points on the same frame.

    .venv/bin/python scripts/check_glue.py [NAME ...]     # reads data/NAME, writes results/glue.json and results/glue-overlay*.jpg

Distances are in percent of the distance between the eye centers on that frame.
"""
import json
import os
import sys

import cv2
import numpy as np

import chain as C
import decode as D
import message

# Points two models both know. COFW (HRNetFace) and iBUG-68 (FaceMap) numbers; his right first.
MESH = {"eye R outer": 33, "eye R inner": 133, "eye L inner": 362, "eye L outer": 263, "mouth R": 61, "mouth L": 291, "chin": 152}
HR = {"eye R outer": 8, "eye R inner": 10, "eye L inner": 11, "eye L outer": 9, "nose tip": 20, "mouth R": 22, "mouth L": 23,
      "chin": 28, "iris R": 16, "iris L": 17}
P68 = {"eye R outer": 36, "eye R inner": 39, "eye L inner": 42, "eye L outer": 45, "mouth R": 48, "mouth L": 54, "chin": 8}


def points(r):
    """{model: {point: xy}} for one record."""
    mesh, p68, hr, eyes, five = (np.asarray(r[k], np.float64) for k in ("mesh", "p68", "hr", "eyes", "five"))
    out = {"MediaPipe mesh": {k: mesh[i, :2] for k, i in MESH.items()}, "FaceMap 68": {k: p68[i] for k, i in P68.items()}}
    # Two different "nose tips": COFW and Face-Det-Lite mark the front of the ball (mesh 4), iBUG-68 a point lower (mesh 1)
    out["MediaPipe mesh"]["nose tip"] = mesh[4, :2]
    out["MediaPipe mesh"]["nose, iBUG 30"], out["FaceMap 68"]["nose, iBUG 30"] = mesh[1, :2], p68[30]
    for d in out.values():
        d["eye R"], d["eye L"] = (d["eye R outer"] + d["eye R inner"]) / 2, (d["eye L outer"] + d["eye L inner"]) / 2
    out["HRNetFace"] = {k: hr[i] for k, i in HR.items()}
    h = out["HRNetFace"]
    h["eye R"], h["eye L"] = (h["eye R outer"] + h["eye R inner"]) / 2, (h["eye L outer"] + h["eye L inner"]) / 2
    e = {}
    for s, lids in zip("RL", eyes[:, :16]):
        a, b = (lids[lids[:, 0].argmin()], lids[lids[:, 0].argmax()])
        e[f"eye {s} outer"], e[f"eye {s} inner"] = (a, b) if s == "R" else (b, a)
        e[f"eye {s}"] = (a + b) / 2
    e["iris R"], e["iris L"] = eyes[0, 32], eyes[1, 32]
    out["EyeGaze"] = e
    out["Face-Det-Lite"] = dict(zip(("eye R", "eye L", "nose tip", "mouth R", "mouth L"), five))
    return out


def eye_distance(r):
    five = D.five_from_mesh(np.asarray(r["mesh"], np.float64))
    return float(np.linalg.norm(five[0] - five[1]))


def compare(rows):
    """rows: records of the frames with a face -> {pair: {all, per point}} in percent of the eye distance."""
    d = {}
    for r in rows:
        p, e = points(r), eye_distance(r)
        names = list(p)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for k in p[a].keys() & p[b].keys():
                    if k in ("eye R", "eye L") and "Face-Det-Lite" not in (a, b):
                        continue  # the corners are already compared one by one
                    d.setdefault(f"{a} / {b}", {}).setdefault(k, []).append(100 * float(np.linalg.norm(p[a][k] - p[b][k])) / e)
    stat = lambda v: {"median": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)}
    return {pair: {**stat(np.concatenate(list(v.values()))), "points": {k: stat(x) for k, x in sorted(v.items())}} for pair, v in d.items()}


# ---------------------------------------------------------------- smoothing: what it takes away and what it costs
LAYERS = ("box", "five", "mesh", "p68", "hr", "eyes")


def as_points(a):
    a = np.asarray(a, np.float64)
    return a.reshape(len(a), -1, 2) if a.shape[-1] != 3 else a.reshape(len(a), -1, 3)[..., :2]


def lag_frames(raw, smooth, i0, i1, most=4.0):
    """Shift (in frames) that lays the raw track best over the smoothed one between frames i0 and i1."""
    n = np.arange(len(raw))
    raw, smooth = raw.reshape(len(raw), -1), smooth.reshape(len(raw), -1)
    best = (np.inf, 0.0)
    for s in np.arange(-1.0, most, 0.05):
        x = np.clip(n[i0:i1] - s, 0, len(raw) - 1)
        lo = np.floor(x).astype(int)
        hi, f = np.minimum(lo + 1, len(raw) - 1), (x - lo)[:, None]
        e = float(((raw[lo] * (1 - f) + raw[hi] * f - smooth[i0:i1]) ** 2).mean())
        best = min(best, (e, float(s)))
    return round(best[1], 2)


def jitter(track, i0, i1, scale):
    """Shake: rms second difference of the points on a still stretch, percent of the eye distance."""
    dd = np.diff(track[i0:i1], n=2, axis=0)
    return round(float(np.sqrt((dd ** 2).sum(-1).mean()) / np.sqrt(6) / scale * 100), 3)


def moments(raw, fps):
    """Frame windows: the fastest head move, the stillest second, the fastest blink; and single frames of interest."""
    head = as_points(raw["mesh"])[:, [33, 263, 1, 61, 291]].mean(1)
    n, half = len(head), max(4, int(round(0.25 * fps)))
    v = np.linalg.norm(np.gradient(head, axis=0), axis=1)
    fast = int(np.convolve(v, np.ones(5) / 5, "same")[half:n - half].argmax()) + half
    win = int(round(fps))
    run = np.convolve(v, np.ones(win) / win, "valid")
    still = int(run.argmin())
    lids = np.asarray(raw["mesh"], np.float64)
    e = np.linalg.norm(lids[:, 33, :2] - lids[:, 263, :2], axis=1)
    open_ = (np.linalg.norm(lids[:, 159, :2] - lids[:, 145, :2], axis=1) + np.linalg.norm(lids[:, 386, :2] - lids[:, 374, :2], axis=1)) / e
    g = np.abs(np.gradient(open_))
    blink = int(g[3:n - 3].argmax()) + 3
    yaw = np.degrees(np.arctan2(-raw["rot"][:, 0, 2], raw["rot"][:, 2, 2]))
    return {"fast": (max(0, fast - half), min(n, fast + half)), "still": (still, still + win), "blink": (max(0, blink - half), min(n, blink + half)),
            "fast_frame": fast, "blink_frame": blink, "turn_frame": int(np.abs(yaw).argmax()), "speed_px": round(float(v[fast]), 1),
            "yaw_deg": round(float(yaw[np.abs(yaw).argmax()]), 1), "openness": open_}


def smoothing(raw, recs, fps, m):
    scale = float(np.median([eye_distance({"mesh": x}) for x in raw["mesh"][::10]]))
    out = {}
    for k in LAYERS:
        a, b = as_points(raw[k]), as_points(recs[k])
        out[k] = {"jitter_raw": jitter(a, *m["still"], scale), "jitter_smooth": jitter(b, *m["still"], scale),
                  "lag_frames_fast_move": lag_frames(a, b, *m["fast"])}
    lids = [159, 145, 386, 374, 158, 144, 385, 380]
    c = lambda t: as_points(t)[:, lids] - as_points(t)[:, [33, 133, 362, 263]].mean(1, keepdims=True)
    out["mesh"]["lag_frames_blink_lids"] = lag_frames(c(raw["mesh"]), c(recs["mesh"]), *m["blink"])
    c = lambda t: as_points(np.asarray(t)[:, :, :16]).reshape(len(t), 2, 16, 2) - np.asarray(t, np.float64)[:, :, :16].mean(2, keepdims=True)
    out["eyes"]["lag_frames_blink_lids"] = lag_frames(c(raw["eyes"]), c(recs["eyes"]), *m["blink"])
    ang = lambda a, b: np.degrees(np.arccos(np.clip((np.asarray(a, np.float64) * b).sum(-1), -1, 1)))
    s0, s1 = m["still"]
    g, h = np.asarray(raw["gaze"], np.float64), np.asarray(recs["gaze"], np.float64)
    f, q = -np.asarray(raw["rot"], np.float64)[:, :, 2], -np.asarray(recs["rot"], np.float64)[:, :, 2]
    out["gaze"] = {"step_deg_raw": round(float(np.median(ang(g[s0 + 1:s1], g[s0:s1 - 1]))), 2), "step_deg_smooth": round(float(np.median(ang(h[s0 + 1:s1], h[s0:s1 - 1]))), 2),
                   "lag_frames_fast_move": lag_frames(g, h, *m["fast"])}
    out["rot"] = {"step_deg_raw": round(float(np.median(ang(f[s0 + 1:s1], f[s0:s1 - 1]))), 2), "step_deg_smooth": round(float(np.median(ang(q[s0 + 1:s1], q[s0:s1 - 1]))), 2),
                  "lag_frames_fast_move": lag_frames(f, q, *m["fast"])}
    return out


# ---------------------------------------------------------------- overlay
COLORS = {"MediaPipe mesh": (235, 235, 235), "FaceMap 68": (0, 220, 255), "HRNetFace": (255, 60, 255), "EyeGaze": (90, 255, 90),
          "Face-Det-Lite": (60, 60, 255)}


def draw(img, r, label, size=640):
    """Crop to the face, every 2D layer in its own color."""
    c = np.asarray(r["mesh"], np.float64)[:, :2]
    lo, hi = c.min(0), c.max(0)
    side = 1.25 * (hi - lo).max()
    a = D.crop_affine((lo + hi) / 2, side, size)
    im = cv2.warpAffine(img, a, (size, size), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    to = lambda p: ((np.asarray(p, np.float64) - a[:, 2]) / a[0, 0] * 16).astype(int)
    dot = lambda ps, col, rad: [cv2.circle(im, (int(x), int(y)), int(rad * 16), col, -1, cv2.LINE_AA, 4) for x, y in to(ps)]
    dot(c, COLORS["MediaPipe mesh"], 1.0)
    q = to(np.asarray(r["p68"]))
    for i0, i1, closed in ((0, 17, 0), (17, 22, 0), (22, 27, 0), (27, 31, 0), (31, 36, 0), (36, 42, 1), (42, 48, 1), (48, 60, 1), (60, 68, 1)):
        cv2.polylines(im, [q[i0:i1].astype(np.int32)], bool(closed), COLORS["FaceMap 68"], 1, cv2.LINE_AA, 4)
    dot(r["hr"], COLORS["HRNetFace"], 3)
    for e in r["eyes"]:
        cv2.polylines(im, [to(e[:16]).astype(np.int32), to(e[16:32]).astype(np.int32)], True, COLORS["EyeGaze"], 1, cv2.LINE_AA, 4)
    for x, y in to(r["five"]):
        cv2.circle(im, (int(x), int(y)), 7 * 16, COLORS["Face-Det-Lite"], 1, cv2.LINE_AA, 4)
    b = to(np.asarray(r["box"]).reshape(2, 2))
    cv2.rectangle(im, tuple(int(v) for v in b[0]), tuple(int(v) for v in b[1]), COLORS["Face-Det-Lite"], 1, cv2.LINE_AA, 4)
    cv2.putText(im, label, (10, size - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, label, (10, size - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def sheet(folder, recs, m, path):
    n = len(recs)
    special = {m["fast_frame"]: "fastest move", m["turn_frame"]: "largest turn", m["blink_frame"]: "blink"}
    even = [int(i) for i in np.linspace(5, n - 6, 12)]
    for s in special:  # each special frame takes the place of its nearest evenly spaced one
        even.remove(min((e for e in even if e not in special), key=lambda e: abs(e - s)))
        even.append(s)
    tiles = [draw(cv2.imread(os.path.join(folder, "frames", f"{i:05d}.jpg")), recs[i], f"frame {i}  {special.get(i, '')}") for i in sorted(even)]
    im = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
    bar = np.zeros((44, im.shape[1], 3), np.uint8)
    x = 14
    for k, col in COLORS.items():
        cv2.putText(bar, k, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
        x += cv2.getTextSize(k, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0] + 50
    cv2.imwrite(path, np.vstack([bar, im]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return sorted(even)


def identity(emb):
    c = emb @ emb.T
    u = c[np.triu_indices(len(c), 1)]
    mean = emb.mean(0) / np.linalg.norm(emb.mean(0))
    return {"pairs_median": round(float(np.median(u)), 3), "pairs_p5": round(float(np.percentile(u, 5)), 3), "pairs_min": round(float(u.min()), 3),
            "to_mean_min": round(float((emb @ mean).min()), 3)}


def measure(name):
    folder = os.path.join(C.ROOT, "data", name)
    recs, lay = message.read(folder)
    raw = {k: v for k, v in np.load(os.path.join(folder, "raw.npz")).items() if k not in ("depth", "mask")}
    good = np.flatnonzero(recs["ok"][:, 0] > 0)
    m = moments(raw, lay["fps"])
    res = {"frames": int(lay["n"]), "frames_with_a_face": len(good), "eye_distance_px": round(float(np.median([eye_distance(recs[i]) for i in good])), 1),
           "raw": compare([{k: raw[k][i] for k in raw} for i in good]), "smoothed": compare(recs[good]),
           "smoothing": smoothing(raw, recs, lay["fps"], m), "identity_cosine": identity(recs["emb"][good].astype(np.float64)),
           "windows": {k: v for k, v in m.items() if k != "openness"}}
    return res, recs, m, folder


def verdict(res):
    """-> [(check, measured, limit, ok)]"""
    out = []
    for pair, lim in LIMITS.items():
        for k in ("median", "p95"):
            v = res["smoothed"][pair][k]
            out.append((f"{pair} {k} %", v, lim[k], v <= lim[k]))
    s = res["smoothing"]
    for k in LAYERS:
        out.append((f"lag {k} frames", s[k]["lag_frames_fast_move"], MAX_LAG, s[k]["lag_frames_fast_move"] <= MAX_LAG))
    for k in ("mesh", "eyes"):
        v = s[k]["lag_frames_blink_lids"]
        out.append((f"lag {k} blink frames", v, MAX_LAG, v <= MAX_LAG))
    return out


# Set on 25 Dec 2026 after looking at the first overlay of sample-gaze, before sample02 was run.
# Landmark models: on that sheet (eye distance 240 px) lines and points read as one face with 95 % of the points within 9 % of
# the eye distance. An open eye is about 15 % high, so 12 % keeps a point from landing on the wrong side of a lid or lip.
# Face-Det-Lite is a detector: its mouth corners sit above the lips on every frame (up to 21 %), the picture must draw them as rough
# marks. Its limit only catches a detector that has left the feature.
FINE, COARSE = {"median": 6.0, "p95": 12.0}, {"median": 10.0, "p95": 25.0}
_FINE = ["MediaPipe mesh", "FaceMap 68", "HRNetFace", "EyeGaze"]
LIMITS = {f"{a} / {b}": FINE for i, a in enumerate(_FINE) for b in _FINE[i + 1:]} | {f"{a} / Face-Det-Lite": COARSE for a in _FINE}
MAX_LAG = 1.0  # frames: a layer a whole frame late on the fastest move would show as a double edge


def main():
    names = sys.argv[1:] or ["sample-gaze", "sample02"]
    out, bad = {"unit": "percent of the distance between the eye centers", "limits": LIMITS, "max_lag_frames": MAX_LAG, "clips": {}}, 0
    os.makedirs(os.path.join(C.ROOT, "results"), exist_ok=True)
    for i, name in enumerate(names):
        res, recs, m, folder = measure(name)
        path = os.path.join(C.ROOT, "results", "glue-overlay.jpg" if name == "sample-gaze" else f"glue-overlay-{name}.jpg")
        res["overlay_frames"] = sheet(folder, recs, m, path)
        checks = verdict(res)
        res["checks"] = [{"check": a, "measured": b, "limit": c, "ok": bool(d)} for a, b, c, d in checks]
        out["clips"][name] = res
        print(f"== {name}: {res['frames_with_a_face']}/{res['frames']} frames, eye distance {res['eye_distance_px']} px, {res['windows']}")
        for pair, v in res["smoothed"].items():
            r = res["raw"][pair]
            print(f"  {pair:32s} median {v['median']:5.2f}  p95 {v['p95']:5.2f}   (raw {r['median']:5.2f} {r['p95']:5.2f})   worst point "
                  + max(v["points"], key=lambda k: v["points"][k]["p95"]))
        for k, v in res["smoothing"].items():
            print(f"  smoothing {k:6s}", v)
        print("  identity", res["identity_cosine"])
        for a, b, c, d in checks:
            if not d:
                print("  FAIL", a, b, "limit", c)
                bad += 1
        print(f"  {len(checks) - sum(not c[3] for c in checks)}/{len(checks)} checks pass")
    json.dump(out, open(os.path.join(C.ROOT, "results", "glue.json"), "w"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
