"""Input and output of each model: what goes in, what the numbers that come out mean. numpy and OpenCV only.

The Face-Det-Lite, FaceMap 3DMM and EyeGaze parts are copied from the author's own dragonwing-gaze-attention
(scripts/gaze_common.py, Apache-2.0), which checked them against the AI Hub reference outputs. The rest follows the app code of
qai-hub-models 0.70.0 (BSD-3-Clause, Qualcomm) and the upstream projects named at each function.

Camera space everywhere: x right, y down, z into the scene. A face looking at the lens looks along (0, 0, -1).
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# ---------------------------------------------------------------- Face-Det-Lite: box, score, five points
# skimage's rgb2gray weights, as in the zoo's app (OpenCV's differ)
_GRAY = np.array([0.2125, 0.7154, 0.0721], np.float32)
FACE_W, FACE_H = 640, 480


def face_input(bgr):
    """Frame -> letterboxed gray input, and (scale, pad_x, pad_y) to undo it. Squashing 16:9 into 4:3 wrecks the boxes."""
    h, w = bgr.shape[:2]
    s = min(FACE_W / w, FACE_H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    canvas = np.zeros((FACE_H, FACE_W, 3), bgr.dtype)
    px, py = (FACE_W - nw) // 2, (FACE_H - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    gray = cv2.transform(canvas.astype(np.float32), _GRAY[None, ::-1] / 255)
    return gray[None, :, :, None], (s, px, py)


def detect_faces(out, tf, w, h, threshold=0.55, stride=8):
    """-> [{box, score, five}], best first, in frame pixels."""
    hm = 1.0 / (1.0 + np.exp(-out["heatmap"][0, :, :, 0]))
    peaks = (hm >= cv2.dilate(hm, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT, borderValue=0)) & (hm >= threshold)
    ys, xs = np.nonzero(peaks)
    s, px, py = tf
    faces = []
    for i in np.argsort(hm[ys, xs])[::-1]:
        cy, cx = int(ys[i]), int(xs[i])
        x, y, r, b = out["bbox"][0, cy, cx]
        box = (np.array([cx - x, cy - y, cx + r, cy + b]) * stride - [px, py, px, py]) / s
        off = out["landmark"][0, cy, cx]
        five = (np.stack([off[:5] + cx, off[5:] + cy], 1) * stride - [px, py]) / s
        faces.append({"box": np.clip(box, 0, [w - 1, h - 1, w - 1, h - 1]), "score": float(hm[cy, cx]), "five": five})
    return faces


# ---------------------------------------------------------------- FaceMap 3DMM: 68 points in 2D and 3D
class FaceMap:
    def __init__(self, basis_dir):
        load = lambda n, *s: np.load(os.path.join(basis_dir, n)).reshape(*s)
        self.mean, self.bid, self.bexp = load("meanFace.npy", 204, 1), load("shapeBasis.npy", 204, 219), load("blendShape.npy", 204, 39)

    @staticmethod
    def input(bgr, box, size=128):
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
        crop = cv2.resize(bgr[y0:y1 + 1, x0:x1 + 1], (size, size), interpolation=cv2.INTER_LINEAR)
        return crop[None, :, :, ::-1].astype(np.float32) / 255.0, (x0, y0, x1, y1)

    def decode(self, params, box, size=128):
        """-> p68 (68, 2) frame pixels; v68 (68, 3): p68 plus z in pixels around the mean, smaller is nearer."""
        p = np.asarray(params, np.float32).reshape(-1)
        pitch, yaw, roll = p[258:261] * np.pi / 2
        f, tz = p[263] * 150.0 + 450.0, 500.0
        r = head_rotation(pitch, yaw, roll)
        shape = (self.mean + self.bid @ (p[:219, None] * 3.0) + self.bexp @ (p[219:258, None] * 0.5 + 0.5)).reshape(68, 3)
        v = shape @ r.T + [p[261] * 60.0, p[262] * 60.0, tz]
        x0, y0, x1, y1 = box
        sx, sy = (x1 - x0 + 1) / size, (y1 - y0 + 1) / size
        p68 = (v[:, :2] * f / tz + size / 2) * [sx, sy] + [x0, y0]
        z = (v[:, 2] - v[:, 2].mean()) * f / tz * (sx + sy) / 2
        return p68, np.c_[p68, z]


def head_rotation(pitch, yaw, roll):
    """FaceMap's model space (y up, face toward +z) -> camera space, as it places its own 68 points."""
    c, s = np.cos(-roll), np.sin(-roll)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    c, s = np.cos(-yaw), np.sin(-yaw)
    ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c, s = np.cos(-pitch), np.sin(-pitch)
    rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return ry @ rx @ np.diag([1.0, -1.0, -1.0]) @ rz


# ---------------------------------------------------------------- square crops
def crop_affine(center, size, res, angle=0.0):
    """2 x 3 matrix: pixel of a res x res crop -> frame pixel, for a square of `size` px turned by `angle`."""
    s, c, n = size / res, np.cos(angle), np.sin(angle)
    a = np.array([[c * s, -n * s, 0], [n * s, c * s, 0]])
    a[:, 2] = np.asarray(center, float) - a[:, :2] @ [res / 2, res / 2]
    return a


def crop(rgb, a, res):
    """Sample a crop; shrinks the source first when the crop is much smaller, so nothing aliases."""
    s = np.hypot(a[0, 0], a[1, 0])
    k = int(np.floor(s))
    if k >= 2:
        corners = np.array([[0, 0], [res, 0], [0, res], [res, res]]) @ a[:, :2].T + a[:, 2]
        h, w = rgb.shape[:2]
        x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int) - k, 0)
        x1, y1 = np.minimum(np.ceil(corners.max(0)).astype(int) + k, [w, h])
        nw, nh = (x1 - x0) // k, (y1 - y0) // k
        if nw > 0 and nh > 0:
            rgb = cv2.resize(rgb[y0:y0 + nh * k, x0:x0 + nw * k], (nw, nh), interpolation=cv2.INTER_AREA)
            a = a.copy()
            a[:, 2] = (a[:, 2] - [x0, y0] - (k - 1) / 2) / k
            a[:, :2] /= k
    return cv2.warpAffine(rgb, a, (res, res), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def to_input(rgb):
    return rgb[None].astype(np.float32) / 255.0


# ---------------------------------------------------------------- MediaPipe face landmarks: 468 points
# The region follows the last frame's points as in mediapipe/modules/face_landmark/face_landmark_landmarks_to_roi.pbtxt:
# box of all points, turned to the line between the outer eye corners (33, 263), 1.5 x the longer side, square.
def mesh_roi(lm):
    lo, hi = lm[:, :2].min(0), lm[:, :2].max(0)
    d = lm[263, :2] - lm[33, :2]
    return (lo + hi) / 2, 1.5 * float((hi - lo).max()), float(np.arctan2(d[1], d[0]))


def mesh_roi_from_face(face):
    x0, y0, x1, y1 = face["box"]
    d = face["five"][1] - face["five"][0]
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2]), 1.5 * max(x1 - x0, y1 - y0), float(np.arctan2(d[1], d[0]))


def mesh_decode(out, a):
    if "landmarks" in out:  # AI Hub's export: 468 points, 0 to 1 over its 192 px crop
        lm, score = out["landmarks"][0].astype(np.float64) * 192, out["scores"]
    else:  # Google's own newer file: 478 points in crop pixels, the last ten are the irises (only the expression model needs those)
        lm = next(v for v in out.values() if v.size == 478 * 3).reshape(478, 3).astype(np.float64)
        score = 1 / (1 + np.exp(-next(v for k, v in sorted(out.items()) if v.size == 1)))
    return np.c_[lm[:, :2] @ a[:, :2].T + a[:, 2], lm[:, 2] * np.hypot(a[0, 0], a[1, 0])], float(score.ravel()[0])


# ---------------------------------------------------------------- MediaPipe Blendshape V2: 52 things a face does, 0 to 1
# Points and names from mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc (Apache-2.0). It takes x, y in frame
# pixels of a picture that is not mirrored: left and right in the names are his own.
FACE_POINTS = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80, 81, 82,
    84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157,
    158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270,
    276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
    336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398,
    400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477]
FACE_NAMES = (
    "_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft "
    "cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight "
    "eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight "
    "jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight "
    "mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight "
    "mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft "
    "mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight ").split()


def face_input_points(lm478):
    return lm478[FACE_POINTS, :2][None].astype(np.float32)


# mesh points under the five a face detector gives (eyes as the middle of their corners). Point 4 for the nose lies closer to
# RetinaFace's, which MobileFaceNet was aligned with, than point 1 does (6 % of the eye distance against 9)
def five_from_mesh(lm):
    p = lm[:, :2]
    return np.array([p[[33, 133]].mean(0), p[[362, 263]].mean(0), p[4], p[61], p[291]])


# ---------------------------------------------------------------- HRNetFace: 29 COFW points
# COFW order: 0-7 brows, 8-17 eyes, 18-21 nose, 22-27 mouth, 28 chin (his right first in each pair). Trained on a square of
# 1.25 x the longer side of the box around those points (HRNet-Facial-Landmark-Detection, lib/datasets/cofw.py).
_HR_EXTENT = [70, 63, 105, 66, 107, 46, 336, 296, 334, 293, 300, 276, 33, 263, 1, 61, 291, 17, 152]


def hrnet_roi(lm):
    p = lm[_HR_EXTENT, :2]
    lo, hi = p.min(0), p.max(0)
    return (lo + hi) / 2, 1.25 * float((hi - lo).max())


def hrnet_decode(hm, a, res=256):
    """(29, 64, 64) heatmaps -> frame pixels. Peak plus a parabola through the log of its neighbours, where the zoo's app
    steps a fixed quarter cell toward the higher one: on a face 500 px tall a cell is about 10 px, and that step shows."""
    k, h, w = hm.shape
    top = hm.reshape(k, -1).argmax(1)
    out = np.zeros((k, 2))
    for i in range(k):
        y, x = divmod(int(top[i]), w)
        dx = dy = 0.0
        if 0 < x < w - 1 and 0 < y < h - 1:
            l = np.log(np.maximum(hm[i, y - 1:y + 2, x - 1:x + 2], 1e-6))
            cx, cy = l[1, 0] - 2 * l[1, 1] + l[1, 2], l[0, 1] - 2 * l[1, 1] + l[2, 1]
            dx = np.clip((l[1, 0] - l[1, 2]) / (2 * cx), -0.5, 0.5) if cx < 0 else 0.0
            dy = np.clip((l[0, 1] - l[2, 1]) / (2 * cy), -0.5, 0.5) if cy < 0 else 0.0
        out[i] = x + dx + 0.5, y + dy + 0.5
    return (out * res / w) @ a[:, :2].T + a[:, 2]


# ---------------------------------------------------------------- EyeGaze: 34 points and a direction per eye
EYE_W, EYE_H, HEAT_W, HEAT_H = 160, 96, 80, 48


def eye_patch(gray, c0, c1, flip):
    """The warp EyeNet was trained with: middle of the two corners at the patch center, 1.5 x their distance wide."""
    width = 1.5 * float(np.linalg.norm(c1 - c0))
    s = width / EYE_W
    a = np.array([[s, 0, 0], [0, s, 0]])
    a[:, 2] = (c0 + c1) / 2 - [s * EYE_W / 2, s * EYE_H / 2]
    p = cv2.equalizeHist(cv2.warpAffine(gray, a, (EYE_W, EYE_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
    if flip:
        p = p[:, ::-1]
    return p[None].astype(np.float32) / 255.0, a


def eye_decode(out, a, flip):
    lm = out["landmarks"].reshape(-1, 2).astype(np.float64) * [EYE_H / HEAT_H, EYE_W / HEAT_W]  # (y, x) in the patch
    x = EYE_W - lm[:, 1] if flip else lm[:, 1]
    pitch, yaw = out["gaze_pitchyaw"].reshape(-1)[:2].astype(np.float64)
    if flip:
        yaw = -yaw
    g = np.array([-np.cos(pitch) * np.sin(yaw), np.sin(pitch), -np.cos(pitch) * np.cos(yaw)])
    return np.c_[x, lm[:, 0]] @ a[:, :2].T + a[:, 2], g / np.linalg.norm(g)


# ---------------------------------------------------------------- 6DRepNet: head rotation
_FLIP = np.diag([1.0, -1.0, -1.0])


def pose_input(rgb, box):
    """The detector's box grown by 20 % a side, shorter side to 256, middle 224 (the zoo's app, IMAGENET_TRANSFORM)."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    bw, bh = x1 - x0, y1 - y0
    c = rgb[max(0, y0 - int(.2 * bh)):min(h, y1 + int(.2 * bh)), max(0, x0 - int(.2 * bw)):min(w, x1 + int(.2 * bw))]
    s = 256 / min(c.shape[:2])
    nw, nh = max(224, int(c.shape[1] * s)), max(224, int(c.shape[0] * s))
    c = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y, x = (nh - 224) // 2, (nw - 224) // 2
    return to_input(c[y:y + 224, x:x + 224])


def pose_decode(m):
    """The model's matrix is Rz(roll) Ry(yaw) Rx(pitch), the transpose of how 300W-LP turns its y-up face model. Transposed
    and flipped into camera space, it draws the same axes as the zoo's draw_pose_axes."""
    return _FLIP @ np.asarray(m, np.float64).reshape(3, 3).T @ _FLIP


# ---------------------------------------------------------------- Face Attributes
def attr_roi(box):
    """The crop is not documented; this one puts Face-Det-Lite's box where it falls in the zoo's sample image (128 px, box
    23, -6 to 107, 112): forehead at the top edge, some room under the chin."""
    side = 1.09 * max(box[2] - box[0], box[3] - box[1])
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2 + 0.085 * side]), side


def attr_decode(p):
    """[left open, right open, glasses, mask, sunglasses] -> eyes closed, glasses, sunglasses, mask."""
    left, right, glasses, mask, sun = np.asarray(p, np.float64).reshape(-1)
    return np.array([1 - (left + right) / 2, glasses, sun, mask])


# ---------------------------------------------------------------- MobileFaceNet: 128 numbers
# foamliu/MobileFaceNet align_faces.py, default_square at 112 x 112: ArcFace's five points
REF5 = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366], [33.5493, 92.3655], [62.7299, 92.2041]]) + [8, 0]


def similarity(src, dst):
    """Umeyama's least-squares similarity, what skimage's SimilarityTransform.estimate does in the reference."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    u, sv, vt = np.linalg.svd(d.T @ s / len(src))
    k = np.array([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    r = (u * k) @ vt
    scale = (sv * k).sum() / s.var(0).sum()
    return np.c_[scale * r, md - scale * r @ ms]


def face_chip(rgb, five):
    return cv2.warpAffine(rgb, similarity(np.asarray(five, float), REF5), (112, 112))


# ---------------------------------------------------------------- RetinaFace (MobileFaceNet's own detector)
_PRIORS = None


def retina_input(rgb, res=640):
    return to_input(cv2.resize(rgb, (res, res), interpolation=cv2.INTER_LINEAR))


def retina_decode(out, w, h, res=640):
    """Best face: box, five points, score (templates/retinaface/app.py)."""
    global _PRIORS
    if _PRIORS is None:
        p = []
        for step, sizes in ((8, (16, 32)), (16, (64, 128)), (32, (256, 512))):
            n = res // step
            for i in range(n):
                for j in range(n):
                    p += [[(j + .5) / n, (i + .5) / n, m / res] for m in sizes]
        _PRIORS = np.array(p)
    i = int(out["classifications"][0, :, 1].argmax())
    c, s = _PRIORS[i, :2], _PRIORS[i, 2]
    loc, lm = out["bbox_regressions"][0, i], out["landmark_regressions"][0, i].reshape(5, 2)
    ctr, size = c + loc[:2] * .1 * s, s * np.exp(loc[2:] * .2)
    k = np.array([w, h])
    return np.r_[(ctr - size / 2) * k, (ctr + size / 2) * k], (c + lm * .1 * s) * k, float(out["classifications"][0, i, 1])


# ---------------------------------------------------------------- Depth Anything V2 Small
def depth_input(rgb, res=518):
    """Letterbox like the zoo's app, but with the picture's edge rows repeated instead of black bars: black leaves false
    bright lines in the first rows of the depth. Returns the input and the part of the output that is picture."""
    h, w = rgb.shape[:2]
    s = min(res / w, res / h)
    nw, nh = int(w * s), int(h * s)
    x, y = (res - nw) // 2, (res - nh) // 2
    canvas = cv2.copyMakeBorder(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA), y, res - nh - y, x, res - nw - x,
                                cv2.BORDER_REPLICATE)
    return to_input(canvas), (slice(y, y + nh), slice(x, x + nw))
