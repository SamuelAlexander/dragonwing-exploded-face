"""Run the chain over a clip: data/<name>/ gets frames/, raw.npz, records.bin, layout.json and timing.json.

    .venv/bin/python scripts/run_clip.py CLIP [--name NAME] [--start S] [--seconds S] [--threads 4] [--skip MODEL ...] [--all] [--landmarks google]
    .venv/bin/python scripts/run_clip.py --smooth-only NAME      # smooth raw.npz again, no models

Two models that no layer draws are left out: HRNetFace, and MobileFaceNet, whose identity vector is biometric data. --all runs them too;
do that only on yourself, or with the person's consent.
"""
import argparse
import json
import os
import platform

import cv2
import numpy as np

import chain as C
import message
import video

DATA = os.path.join(C.ROOT, "data")


def finish(folder, raw, w, h, fps, smooth=True):
    """raw arrays -> records.bin and layout.json. Depth gets one range for the whole clip."""
    n = len(raw["t"])
    lay = message.layout(w, h, fps, n)
    recs = np.zeros(n, message.dtype_of(lay))
    good = raw["ok"].ravel() > 0
    d = raw["depth"][good][::5, ::4, ::4].astype(np.float32)
    rng = (float(np.percentile(d, 0.2)), float(np.percentile(d, 99.98)))
    sm, last = C.Smoother() if smooth else None, None
    for i in range(n):
        r = {k: raw[k][i] for k in recs.dtype.names}
        if good[i]:
            last = sm(r, float(r["t"].ravel()[0])) if sm else r
        out = dict(last if last is not None else r, t=r["t"], ok=r["ok"])
        if not good[i]:  # the person and the depth belong to this picture, face or no face
            out["mask"], out["depth"] = r["mask"], r["depth"]
        for k in recs.dtype.names:
            v = np.asarray(out[k])
            if k == "depth":
                v = C.to_unit(v, rng)
            elif k == "mask":
                v = np.clip(np.rint(v), 0, 255)
            recs[k][i] = v.reshape(recs.dtype[k].shape)
    message.write(folder, recs, lay)
    return recs, lay, rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", nargs="?")
    ap.add_argument("--name")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip", nargs="*", default=[], help="models to leave out; their fields stay 0")
    ap.add_argument("--all", action="store_true", help="also the two models no layer draws, the identity vector among them")
    ap.add_argument("--landmarks", default="google", choices=list(C.LANDMARKS))
    ap.add_argument("--npu", action="store_true", help="on the board: all models on the NPU, depth on its second core")
    ap.add_argument("--no-frames", action="store_true", help="don't write the pictures (they are there already)")
    ap.add_argument("--smooth-only", metavar="NAME")
    args = ap.parse_args()

    if args.smooth_only:
        folder = os.path.join(DATA, args.smooth_only)
        raw = dict(np.load(os.path.join(folder, "raw.npz")))
        lay = json.load(open(os.path.join(folder, "layout.json")))
        finish(folder, raw, lay["w"], lay["h"], lay["fps"])
        print("smoothed", len(raw["t"]), "records again")
        return

    w, h, fps, info = video.probe(args.clip)
    folder = os.path.join(DATA, args.name or os.path.splitext(os.path.basename(args.clip))[0])
    os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
    skip = [*args.skip, *(() if args.all else C.UNSEEN)]
    chain = C.Chain(w, h, threads=args.threads, skip=skip, smooth=False, landmarks=args.landmarks, **({"backend": "htp0", "depth_backend": "htp1"} if args.npu else {}))
    rows = {}
    for i, bgr in enumerate(video.frames(args.clip, args.start, args.seconds)):
        if not args.no_frames:
            cv2.imwrite(os.path.join(folder, "frames", f"{i:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rec = chain(bgr, i / fps)
        for k in chain.dtype.names:
            v = rec[k] if k in ("t", "ok") else chain.raw.get(k, rec[k])
            kind = {"depth": np.float16, "mask": np.uint8}.get(k, np.float32)
            rows.setdefault(k, []).append(np.asarray(v, kind).reshape(chain.dtype[k].shape))
        if i % 50 == 0:
            print(f"frame {i}: ok {rec['ok']:.0f}, {np.median(chain.ms.get('whole frame', [0])):.0f} ms a frame", flush=True)
    raw = {k: np.stack(v) for k, v in rows.items()}
    np.savez(os.path.join(folder, "raw.npz"), **raw)
    _, _, rng = finish(folder, raw, w, h, fps)
    timing = {
        "what": "median ms per call, " + ("IQ-9075 NPU, htp_performance_mode 1, one model after the other" if args.npu else "Mac CPU (LiteRT with XNNPACK), other jobs were running; not NPU times"),
        "machine": platform.platform(), "threads": args.threads, "frames": len(raw["t"]),
        "clip": os.path.basename(args.clip), "start_s": args.start, "landmarks": args.landmarks,
        "median_ms": {k: round(float(np.median(v)), 2) for k, v in chain.ms.items()},
        "frames_without_a_face": int((raw["ok"] == 0).sum()), "landmark_tracker_restarts": chain.resets, "depth_range": rng}
    json.dump(timing, open(os.path.join(folder, "timing.json"), "w"), indent=1)
    print(json.dumps(timing, indent=1))
    chain.close()


if __name__ == "__main__":
    main()
