"""Every model on one frame: chain(bgr_frame, t) -> record, as docs/MESSAGE.md says.

    chain = Chain(w, h)
    rec = chain(bgr, t)                      # dict, lightly smoothed; chain.raw has the values before smoothing
    data = message.pack(rec, chain.dtype)    # bytes

The .tflite files are the ones the NPU takes; backend="htp0" or "htp1" loads them on one of the board's two NPU cores.
"""
from __future__ import annotations

import gc
import os
import time

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

import decode as D
import message

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
LANDMARKS = {"aihub": "mediapipe_face_landmarks", "google": "google_face_landmarks"}
UNSEEN = ("hrnet_face", "mobile_facenet")  # no layer draws them
MIN_MESH_SCORE = 0.5  # MediaPipe's own limit for "still tracking"


class Model:
    """backend: None for the CPU, "htp0" or "htp1" for a core of the IQ-9075's NPU. The prepared graph is kept in models/cache, so
    only the first start is slow."""

    def __init__(self, name, threads=4, backend=None, mode="1"):
        path, kw = os.path.join(MODELS, name + ".tflite"), {"num_threads": threads}
        if backend:
            cache, st = os.path.join(MODELS, "cache"), os.stat(path)
            os.makedirs(cache, exist_ok=True)  # the delegate ignores a folder that is not there, without a word
            opts = {"backend_type": "htp", "htp_device_id": backend[-1], "cache_dir": cache, "model_token": f"{name}-{st.st_size}-{int(st.st_mtime)}"}
            if mode:
                opts["htp_performance_mode"] = mode  # "1": sustained high performance; without it the NPU stays near its idle clock
            kw["experimental_delegates"] = [load_delegate("/usr/lib/libQnnTFLiteDelegate.so", opts)]
        self.name, self.net = name, Interpreter(model_path=path, **kw)
        self.net.allocate_tensors()
        self.inp, self.out = self.net.get_input_details(), self.net.get_output_details()

    def __call__(self, x):
        for d in self.inp:  # MobileFaceNet takes a pair of faces: it gets the same one twice
            if d["dtype"] != np.float32:
                scale, zero = d["quantization"]
                x = np.clip(np.rint(x / scale + zero), 0, 255).astype(d["dtype"])
            self.net.set_tensor(d["index"], x)
        self.net.invoke()
        out = {d["name"].split("/")[-1]: self.net.get_tensor(d["index"]) for d in self.out}
        for d in self.out:
            if d["dtype"] != np.float32:
                k, (scale, zero) = d["name"].split("/")[-1], d["quantization"]
                out[k] = (out[k].astype(np.float32) - zero) * scale
        return out


class OneEuro:
    """One Euro filter (Casiez et al., CHI 2012) for a set of points or any array.

    speed is per point (the length of its motion vector, not per axis) and at least the speed of the set's middle, in units of
    `scale` per second, so a layer moves as a whole on a head turn and a blink still opens its own points' filter.
    """

    def __init__(self, fmin, beta, dcut=6.0, points=True):
        self.fmin, self.beta, self.dcut, self.points = fmin, beta, dcut, points
        self.x = None

    @staticmethod
    def alpha(fc, dt):
        r = 2 * np.pi * fc * dt
        return r / (r + 1)

    def __call__(self, x, dt, scale=1.0):
        x = np.asarray(x, np.float64 if self.points or np.size(x) < 1000 else np.float32)  # the two maps don't need doubles
        if self.x is None or dt <= 0:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return self.x
        self.dx = self.dx + self.alpha(self.dcut, dt) * ((x - self.x) / dt / scale - self.dx)
        if self.points:
            v = np.linalg.norm(self.dx, axis=-1, keepdims=True)
            v = np.maximum(v, np.linalg.norm(self.dx.reshape(-1, x.shape[-1]).mean(0)))
        else:
            v = np.abs(self.dx)
        self.x = self.x + self.alpha(self.fmin + self.beta * v, dt) * (x - self.x)
        return self.x


# fmin (Hz) steadies a still face, beta opens the filter with speed (in eye distances per second for points).
FILTERS = {
    "box": (1.5, 6.0), "five": (1.5, 6.0), "mesh": (2.0, 8.0), "p68": (1.5, 6.0), "v68": (1.5, 6.0), "hr": (1.5, 6.0),
    "eyes": (2.0, 8.0), "gaze": (1.5, 3.0), "rot": (1.5, 6.0), "mask": (3.0, 1.0), "depth": (3.0, 1.0),
}


class Smoother:
    """raw values of a frame -> the values of the record."""

    def __init__(self, params=None):
        self.f = {k: OneEuro(*p, points=k not in ("mask", "depth")) for k, p in {**FILTERS, **(params or {})}.items()}
        self.t = None

    def __call__(self, raw, t):
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        out = dict(raw)
        eye = float(np.linalg.norm(np.subtract(*D.five_from_mesh(np.asarray(raw["mesh"], np.float64))[:2]))) or 1.0
        for k, f in self.f.items():
            if k not in raw or raw[k] is None:
                continue
            x = np.asarray(raw[k])
            if k == "box":
                out[k] = f(x.reshape(2, 2), dt, eye).reshape(4)
            elif k in ("gaze", "rot"):
                y = f(x, dt)
                if k == "gaze":
                    out[k] = y / np.linalg.norm(y, axis=-1, keepdims=True)
                else:
                    u, _, vt = np.linalg.svd(y)
                    out[k] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
            elif k == "depth":
                out[k] = f(x, dt, max(float(np.ptp(x[::6, ::6])), 1e-6))
            elif k == "mask":
                out[k] = f(x, dt, 255.0)
            else:
                out[k] = f(x, dt, eye)
        return out


class Chain:
    """skip: names of models to leave out ("depth_anything_v2" is the slow one on a CPU); their fields stay empty. By default
    the two no layer draws are out; skip=() runs every model, the identity vector included.
    Face-Det-Lite, FaceMap and the MediaPipe landmarks always run.
    landmarks: "google" (the current model out of MediaPipe's face_landmarker.task; the expression model needs its iris points) or
    "aihub" (the file AI Hub prebuilds, an older one that hardly sees a blink; no expressions with it)."""

    def __init__(self, w, h, threads=4, backend=None, skip=UNSEEN, depth_range=None, smooth=True, landmarks="google", depth_backend=None, depth_side=message.DEPTH_W):
        self.w, self.h, self.threads = w, h, threads
        self.layout = message.layout(w, h, 0, 0, depth_side)
        self.dtype = message.dtype_of(self.layout)
        m = lambda n: None if n in skip else Model(n, threads, backend)
        self.det, self.fm, self.mesh, self.hr = m("face_det_lite"), m("facemap_3dmm"), m(LANDMARKS[landmarks]), m("hrnet_face")
        self.eye, self.pose = m("eyegaze"), m("sixd_repnet")
        self.attr = m("face_attrib_net_w8a8" if backend and "face_attrib_net" not in skip else "face_attrib_net")  # the float file answers nonsense on this NPU
        self.act = m("face_blendshapes") if landmarks == "google" else None
        self.idn, self.selfie, self.dep = m("mobile_facenet"), m("mediapipe_selfie"), None
        if "depth_anything_v2" not in skip:
            self.dep = Model("depth_anything_v2", threads, depth_backend or backend)
        self.basis = D.FaceMap(os.path.join(MODELS, "3dmm"))
        self.smoother = Smoother() if smooth else None
        self.roi, self.last, self.raw, self.depth_range = None, None, None, depth_range  # last: the record on screen
        self.ms, self.resets = {}, 0

    def close(self):
        """Let go of the NPU in order: a process that ends with graphs loaded leaves their memory mapped until the next boot."""
        for k, v in list(vars(self).items()):
            if isinstance(v, Model):
                v.net = None
                setattr(self, k, None)
        gc.collect()

    def _run(self, name, model, x):
        t = time.perf_counter()
        out = model(x)
        self.ms.setdefault(name, []).append((time.perf_counter() - t) * 1e3)
        return out

    def _mesh(self, rgb, roi):
        n = int(self.mesh.inp[0]["shape"][1])
        a = D.crop_affine(roi[0], roi[1], n, roi[2])
        return D.mesh_decode(self._run("face landmarks", self.mesh, D.to_input(D.crop(rgb, a, n))), a)

    def infer(self, bgr):
        """-> the detected face (None without one) and this frame's raw values."""
        w, h = self.w, self.h
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = {}
        x, tf = D.face_input(bgr)
        faces = D.detect_faces(self._run("face_det_lite", self.det, x), tf, w, h)
        if self.selfie:
            r["mask"] = self._run("mediapipe_selfie", self.selfie, D.to_input(
                cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)))["mask"][0, ..., 0].clip(0, 1) * 255
        if self.dep:
            x, part = D.depth_input(rgb)
            r["depth"] = self._run("depth_anything_v2", self.dep, x)["depth_estimates"][0, ..., 0][part].copy()
        if not faces:
            self.roi = None
            return None, r
        face = max(faces, key=lambda f: f["score"] * (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
        box = face["box"]
        r.update(box=box, score=face["score"], five=face["five"])

        # 468 points: follow the last frame's region; start over from the detector when lost
        lm = None
        if self.roi is not None:
            lm, s = self._mesh(rgb, self.roi)
            c = lm[:, :2].mean(0)
            if s < MIN_MESH_SCORE or not (box[0] < c[0] < box[2] and box[1] < c[1] < box[3]):
                lm, self.resets = None, self.resets + 1
        if lm is None:
            roi = D.mesh_roi_from_face(face)
            for _ in range(3):
                lm, s = self._mesh(rgb, roi)
                roi = D.mesh_roi(lm)
        if self.act:
            r["face"] = next(iter(self._run("face_blendshapes", self.act, D.face_input_points(lm)).values())).ravel()
        lm = lm[:468]
        self.roi = D.mesh_roi(lm)
        r["mesh"], r["mesh_score"] = lm, s

        x, used = D.FaceMap.input(bgr, box)
        r["p68"], r["v68"] = self.basis.decode(self._run("facemap_3dmm", self.fm, x)["parameters_3dmm"], used)

        if self.hr:
            a = D.crop_affine(*D.hrnet_roi(lm), 256)
            r["hr"] = D.hrnet_decode(self._run("hrnet_face", self.hr, D.to_input(D.crop(rgb, a, 256)))["heatmaps"][0], a)

        if self.eye:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            r["eyes"], r["gaze"] = np.zeros((2, 34, 2)), np.zeros((2, 3))
            for i, (c0, c1, flip) in enumerate(((33, 133, False), (362, 263, True))):
                x, a = D.eye_patch(gray, lm[c0, :2], lm[c1, :2], flip)
                r["eyes"][i], r["gaze"][i] = D.eye_decode(self._run("eyegaze (one eye)", self.eye, x), a, flip)

        if self.pose:
            r["rot"] = D.pose_decode(self._run("sixd_repnet", self.pose, D.pose_input(rgb, box))["rotation_matrix"])

        if self.attr:
            a = D.crop_affine(*D.attr_roi(box), 128)
            r["attr"] = D.attr_decode(self._run("face_attrib_net", self.attr, D.to_input(D.crop(rgb, a, 128)))["probability"])

        if self.idn:
            chip = D.to_input(D.face_chip(rgb, D.five_from_mesh(lm))).transpose(0, 3, 1, 2)
            e = self._run("mobile_facenet", self.idn, chip)["embeddings"][0]
            r["emb"] = e / np.linalg.norm(e)
        return face, r

    def __call__(self, bgr, t):
        tick = time.perf_counter()
        face, r = self.infer(bgr)
        ok = face is not None
        self.raw = {**(self.raw or self.blank()), **r}  # what this frame did not give keeps its last value
        if ok:
            rec = self.smoother(self.raw, t) if self.smoother else dict(self.raw)
            self.last = {k: rec[k] for k in self.dtype.names}
        rec = dict(self.last or {k: self.raw[k] for k in self.dtype.names}, t=t, ok=float(ok))
        if not ok:  # the person and the depth belong to this picture, face or no face
            rec["mask"], rec["depth"] = self.raw["mask"], self.raw["depth"]
        rec["mask"] = np.clip(np.rint(rec["mask"]), 0, 255).astype(np.uint8)
        rec["depth"] = self.depth_unit(rec["depth"])
        self.ms.setdefault("whole frame", []).append((time.perf_counter() - tick) * 1e3)
        return rec

    def blank(self):
        z = {k: np.zeros(self.dtype[k].shape) for k in self.dtype.names}
        return dict(z, rot=np.eye(3), gaze=np.array([[0.0, 0, -1]] * 2))

    def depth_unit(self, d):
        """One range for all frames: given (a clip's own), or taken from the first frame with some room (live)."""
        if self.depth_range is None:
            lo, hi = np.percentile(d, [0.5, 99.9])
            self.depth_range = (float(lo), float(hi + 0.15 * (hi - lo)))
        return to_unit(d, self.depth_range)


def to_unit(d, rng):
    """Depth as half floats from 0 to 1: 8 bits left rings on a smooth forehead."""
    return np.clip((np.asarray(d, np.float32) - rng[0]) / max(rng[1] - rng[0], 1e-6), 0, 1).astype(np.float16)
