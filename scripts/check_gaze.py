"""Where does the gaze model say he looks at each cue of a guided take, with the eyes cropped at either landmark model's corners?

    .venv/bin/python scripts/check_gaze.py TAKE.mp4 ALIGNED.json FROM_S TO_S [--every 2] [--save FILE.npz]

Angles in degrees after averaging the two eyes, as the picture draws them: side + is the picture's right (his left), up + is up. "turn" is
the change from the lens cue (or from the start when there is none), "apart" the angle between the two eyes' answers, "shake" the median
change from frame to frame. "iris" is Google's iris point in the eye opening, in % of the eye's width: a second witness, not a model of gaze.
"""
import argparse
import json

import cv2
import numpy as np

import chain as C
import decode as D
import video

EYES = ((33, 133, False), (362, 263, True))


def corners(net, rgb, roi, face):
    n = int(net.inp[0]["shape"][1])
    for _ in range(1 if roi is not None else 3):
        roi = D.mesh_roi_from_face(face) if roi is None else roi
        a = D.crop_affine(roi[0], roi[1], n, roi[2])
        lm, _ = D.mesh_decode(net(D.to_input(D.crop(rgb, a, n))), a)
        roi = D.mesh_roi(lm[:468])
    return lm, roi


def angles(g):
    return np.degrees([np.arctan2(g[..., 0], -g[..., 2]), np.arcsin(np.clip(-g[..., 1], -1, 1))]).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take"), ap.add_argument("cues"), ap.add_argument("start", type=float), ap.add_argument("end", type=float)
    ap.add_argument("--every", type=int, default=1), ap.add_argument("--save")
    o = ap.parse_args()
    fps = video.probe(o.take)[2]
    det, eye = C.Model("face_det_lite"), C.Model("eyegaze")
    nets, roi = {k: C.Model(v) for k, v in C.LANDMARKS.items()}, dict.fromkeys(C.LANDMARKS)
    T, G, I, face = [], {k: [] for k in nets}, [], None
    for i, bgr in enumerate(video.frames(o.take, o.start, o.end - o.start)):
        if i % o.every:
            continue
        rgb, gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if face is None:
            x, tf = D.face_input(bgr)
            face = D.detect_faces(det(x), tf, bgr.shape[1], bgr.shape[0])[0]
        T.append(o.start + i / fps)
        for k, net in nets.items():
            lm, roi[k] = corners(net, rgb, roi[k], face)
            g = []
            for a, b, flip in EYES:
                x, m = D.eye_patch(gray, lm[a, :2], lm[b, :2], flip)
                g.append(D.eye_decode(eye(x), m, flip)[1])
            G[k].append(g)
            if len(lm) == 478:
                w = []
                for (a, b, _), c, top, low in zip(EYES, (468, 473), (159, 386), (145, 374)):
                    u = lm[b, :2] - lm[a, :2]
                    n = np.linalg.norm(u)
                    p, v = lm[c, :2] - (lm[a, :2] + lm[b, :2]) / 2, np.array([u[1], -u[0]]) / n
                    w.append([p @ u / n / n * 100, p @ v / n * 100, abs((lm[top, :2] - lm[low, :2]) @ v) / n * 100])
                I.append(np.mean(w, 0))
    T, I, G = np.array(T), np.array(I), {k: np.array(v) for k, v in G.items()}
    if o.save:
        np.savez(o.save, t=T, iris=I, **G)
    cues = [c for c in json.load(open(o.cues))["cues"] if o.start <= c["do_s"] < o.end - 0.8]
    print(f"{'cue':24s} {'corners':8s} {'side':>6s} {'up':>6s}   {'turn side':>9s} {'up':>6s}   {'apart':>5s} {'shake':>5s}   iris side, up, lid opening %")
    span = lambda c: (T >= c["do_s"] + 0.5) & (T <= c["do_s"] + (1.0 if c["back_s"] is None else c["back_s"] - c["do_s"]))
    lens = next((span(c) for c in cues if c["say"] == "Lens"), T < o.start + 0.5)
    for say, s in [("(at rest or lens)", lens)] + [(c["say"], span(c)) for c in cues if c["say"] != "Lens"]:
        for k, g in G.items():
            mean = g.mean(1) / np.linalg.norm(g.mean(1), axis=-1, keepdims=True)
            a, zero = np.median(angles(mean[s]), 0), np.median(angles(mean[lens]), 0)
            apart = np.degrees(np.arccos(np.clip((g[s][:, 0] * g[s][:, 1]).sum(-1), -1, 1)))
            shake = np.degrees(np.arccos(np.clip((mean[s][1:] * mean[s][:-1]).sum(-1), -1, 1)))
            ir = " ".join(f"{v:5.1f}" for v in np.median(I[s], 0)) if k == "google" else ""
            print(f"{say[:24]:24s} {k:8s} {a[0]:6.1f} {a[1]:6.1f}   {a[0] - zero[0]:9.1f} {a[1] - zero[1]:6.1f}   {np.median(apart):5.1f} {np.median(shake):5.2f}   {ir}")


if __name__ == "__main__":
    main()
