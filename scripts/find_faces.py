"""Which moments of a long clip show the face doing something? Runs only the detector, the landmarks and the expression model.

    .venv/bin/python scripts/find_faces.py CLIP out.npz [--npu]      # every frame: t, 52 scores, box; prints the best moments
"""
import sys

import cv2
import numpy as np

import chain as C
import decode as D


def main():
    npu = "--npu" in sys.argv
    b = "htp0" if npu else None
    det, lms, act = C.Model("face_det_lite", 4, b), C.Model("google_face_landmarks", 4, b), C.Model("face_blendshapes", 4, b)
    cap = cv2.VideoCapture(sys.argv[1])
    fps, roi, rows = cap.get(cv2.CAP_PROP_FPS), None, []
    for i in range(10 ** 9):
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] > 1920:
            f = cv2.resize(f, (1920, f.shape[0] * 1920 // f.shape[1]), interpolation=cv2.INTER_AREA)
        h, w = f.shape[:2]
        if roi is None:
            x, tf = D.face_input(f)
            faces = D.detect_faces(det(x), tf, w, h)
            if not faces:
                continue
            roi = D.mesh_roi_from_face(faces[0])
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        a = D.crop_affine(roi[0], roi[1], 256, roi[2])
        lm, s = D.mesh_decode(lms(D.to_input(D.crop(rgb, a, 256))), a)
        if s < 0.5:
            roi = None
            continue
        roi = D.mesh_roi(lm[:468])
        rows.append(np.r_[i / fps, next(iter(act(D.face_input_points(lm)).values())).ravel(), lm[:468, 0].min(), lm[:468, 1].min(), lm[:468, 0].max(), lm[:468, 1].max()])
    r = np.array(rows, np.float32)
    np.savez(sys.argv[2], t=r[:, 0], face=r[:, 1:53], box=r[:, 53:])
    v = r[:, 1:53]
    rest = np.percentile(v, 30, axis=0)
    print(f"{sys.argv[1]}: {len(r)} frames with a face, {r[-1, 0]:.1f} s")
    for n in ("mouthSmileLeft", "mouthSmileRight", "browInnerUp", "browOuterUpLeft", "browDownLeft", "jawOpen", "mouthPucker", "mouthFunnel", "eyeBlinkLeft", "eyeWideLeft", "eyeSquintLeft", "mouthLeft", "mouthRight"):
        k = D.FACE_NAMES.index(n)
        top = []
        for j in np.argsort(-v[:, k]):
            if all(abs(r[j, 0] - r[q, 0]) > 1.5 for q in top):
                top.append(j)
            if len(top) == 4:
                break
        print(f"  {n:16s} rest {rest[k]:.2f}  " + "  ".join(f"{v[j, k]:.2f} at {r[j, 0]:.1f} s" for j in top))
    for m in (det, lms, act):
        m.net = None


if __name__ == "__main__":
    main()
