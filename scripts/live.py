"""The live version: camera -> models -> a message per frame -> the page. On the Mac's CPU, or on the IQ-9075's NPU.

    .venv/bin/python scripts/live.py                       # webcam 0, opens http://localhost:8780/web/?live
    .venv/bin/python scripts/live.py --source CLIP.mov     # a clip as if it were the camera (looped, real time)
    .venv/bin/python scripts/live.py --source CLIP.mov --measure 30 --out results/live-mac.json
    .venv/bin/python scripts/live.py --npu ...              # on the board: depth on NPU core 1, all others on core 0, every model on every frame
                                                           # (the detector on every third, depth as fast as it comes); --all adds the models no layer draws

Nothing is written to disk except the timing file of --measure. The page only knows the message (docs/MESSAGE.md), so a
board sends the same. On a CPU not every model fits into every frame: the points, eyes and cut-out run on each frame,
the others less often (EVERY), and depth runs by itself in the background.
"""
import argparse, http.server, json, os, platform, re, signal, statistics, sys, threading, time, webbrowser
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import chain as C
import decode as D
import message

EVERY = {"face_det_lite": 6, "face_attrib_net": 3, "sixd_repnet": 8, "mobile_facenet": 6}
EVERY_NPU = {"face_det_lite": 3, "face_attrib_net": 1, "sixd_repnet": 1, "mobile_facenet": 1}
DEPTH_SIDE = 256  # live, depth travels at half its width: the page smooths it anyway, and a browser is slow to take in large messages
LOCAL = re.compile(r"http://(localhost|127\.0\.0\.1)(:\d+)?")
FLOW = (384, 216)  # the size optical flow looks at


class LiveChain(C.Chain):
    """The same models and decoding as Chain, spread over a few threads and frames. HRNetFace is left out: no layer draws it."""

    def __init__(self, w, h, npu=False, every_model=False):
        self.npu, self.every = npu, EVERY_NPU if npu else EVERY
        skip = () if every_model else C.UNSEEN
        super().__init__(w, h, threads=2, skip=skip, backend="htp0" if npu else None, depth_backend="htp1" if npu else None, depth_side=DEPTH_SIDE)
        self.eye2 = C.Model("eyegaze", 2, "htp0" if npu else None)
        self.pool, self.n, self.hold = ThreadPoolExecutor(8), 0, {}
        self.dep_job, self.dep_pool, self.dep_val, self.dep_n = None, ThreadPoolExecutor(1), np.zeros(message.depth_shape(w, h, DEPTH_SIDE), np.float32), 0
        self.late = {}
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def close(self):
        self.pool.shutdown(), self.dep_pool.shutdown()
        super().close()

    def _depth(self, rgb):
        x, part = D.depth_input(rgb)
        return cv2.resize(self._run("depth_anything_v2", self.dep, x)["depth_estimates"][0, ..., 0][part], self.dep_val.shape[::-1], interpolation=cv2.INTER_AREA)

    def follow(self, now):
        """Depth is an older picture's: carry it along with whatever moved since then, his shoulders and hands too (optical flow, about 3 ms)."""
        h, w = self.dep_val.shape
        f = cv2.resize(self.flow.calc(now, self.dep_pic, None), (w, h))
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        return cv2.remap(self.dep_val, x + f[..., 0] * w / FLOW[0], y + f[..., 1] * h / FLOW[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def due(self, name):
        return name not in self.hold or (self.n + list(self.every).index(name) * 2) % self.every[name] == 0

    def infer(self, bgr):
        w, h = self.w, self.h
        self.n += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        P, r = self.pool, {}
        mask = P.submit(lambda: self._run("mediapipe_selfie", self.selfie, D.to_input(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)))["mask"][0, ..., 0].clip(0, 1) * 255)
        now = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), FLOW, interpolation=cv2.INTER_AREA)
        if self.dep_job is None or self.dep_job.done():
            if self.dep_job is None:  # the very first frame waits for it, so there is never an empty relief
                self.dep_val, self.dep_pic = self._depth(rgb), now
            else:
                self.dep_val, self.dep_n, self.dep_pic = self.dep_job.result(), self.dep_n + 1, self.job_pic
            self.job_pic, self.dep_job = now, self.dep_pool.submit(self._depth, rgb)
        depth = P.submit(self.follow, now)

        def look():
            x, tf = D.face_input(bgr)
            faces = D.detect_faces(self._run("face_det_lite", self.det, x), tf, w, h)
            return max(faces, key=lambda f: f["score"] * (f["box"][2] - f["box"][0])) if faces else None

        def nobody():
            self.roi, r["mask"], r["depth"] = None, mask.result(), depth.result()
            return None, r

        # lost: the detector first. Following a face: the detector looks beside the others, and its box counts from the next frame on
        fresh, seen = self.roi is None, None
        if fresh:
            self.hold["face_det_lite"] = look()
            if self.hold["face_det_lite"] is None:
                return nobody()
        elif self.due("face_det_lite"):
            seen = P.submit(look)
        face = self.hold["face_det_lite"]
        if self.roi is not None:
            lm, s = self._mesh(rgb, self.roi)
        if self.roi is None or s < C.MIN_MESH_SCORE:
            roi = D.mesh_roi_from_face(face)
            for _ in range(2):
                lm, s = self._mesh(rgb, roi)
                roi = D.mesh_roi(lm)
        act = P.submit(lambda q: next(iter(self._run("face_blendshapes", self.act, D.face_input_points(q)).values())).ravel(), lm) if self.act else None
        lm = lm[:468]
        # between detector frames the box and its five points move with the mesh
        if fresh or not hasattr(self, "ref"):
            self.ref = lm[:, :2].copy()
        a, _ = cv2.estimateAffinePartial2D(self.ref.astype(np.float32), lm[:, :2].astype(np.float32), method=cv2.LMEDS)
        mv = lambda p: np.asarray(p, np.float64).reshape(-1, 2) @ a[:, :2].T + a[:, 2]
        k = np.hypot(a[0, 0], a[0, 1])
        b = np.asarray(face["box"], np.float64)
        c = mv([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])[0]
        half = np.array([b[2] - b[0], b[3] - b[1]]) / 2 * k
        box = np.r_[np.maximum(c - half, 0), np.minimum(c + half, [w - 1, h - 1])]
        r.update(box=box, score=face["score"], five=mv(face["five"]), mesh=lm, mesh_score=s)
        self.roi = D.mesh_roi(lm) if s >= C.MIN_MESH_SCORE else None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        def one_eye(i, net, c0, c1, flip):
            x, m = D.eye_patch(gray, lm[c0, :2], lm[c1, :2], flip)
            return D.eye_decode(self._run("eyegaze (one eye)", net, x), m, flip)

        def p68():
            x, used = D.FaceMap.input(bgr, box)
            return self.basis.decode(self._run("facemap_3dmm", self.fm, x)["parameters_3dmm"], used)

        def attr():
            m = D.crop_affine(*D.attr_roi(box), 128)
            return D.attr_decode(self._run("face_attrib_net", self.attr, D.to_input(D.crop(rgb, m, 128)))["probability"])

        def pose():
            return D.pose_decode(self._run("sixd_repnet", self.pose, D.pose_input(rgb, box))["rotation_matrix"])

        def emb():
            e = self._run("mobile_facenet", self.idn, D.to_input(D.face_chip(rgb, D.five_from_mesh(lm))).transpose(0, 3, 1, 2))["embeddings"][0]
            return e / np.linalg.norm(e)

        def hr():
            m = D.crop_affine(*D.hrnet_roi(lm), 256)
            return D.hrnet_decode(self._run("hrnet_face", self.hr, D.to_input(D.crop(rgb, m, 256)))["heatmaps"][0], m)

        hr = P.submit(hr) if self.hr else None
        e0, e1 = P.submit(one_eye, 0, self.eye, 33, 133, False), P.submit(one_eye, 1, self.eye2, 362, 263, True)
        jobs = {}
        for key, name, fn in (("attr", "face_attrib_net", attr), ("rot", "sixd_repnet", pose), ("emb", "mobile_facenet", emb)):
            if not {"attr": self.attr, "rot": self.pose, "emb": self.idn}[key]:
                continue
            if key not in self.late and (name not in self.hold or self.due(name)):
                self.late[key] = P.submit(fn)
                self.hold[name] = True
            jobs[key] = self.late.get(key)
        r["p68"], r["v68"] = p68()
        (E0, G0), (E1, G1) = e0.result(), e1.result()
        r["eyes"], r["gaze"] = np.stack([E0, E1]), np.stack([G0, G1])
        r["mask"], r["depth"] = mask.result(), depth.result()
        for key, j in jobs.items():  # the slower ones hand in when ready, a frame or two later
            if j is not None and (self.npu or j.done() or key not in self.hold):
                self.hold[key] = j.result()
                self.late.pop(key, None)
            r[key] = self.hold[key]
        r["hr"] = hr.result() if hr else np.zeros((29, 2))
        if act:
            r["face"] = act.result()
        if seen:
            face = seen.result()
            if face is None:
                return nobody()
            self.hold["face_det_lite"], self.ref = face, lm[:, :2].copy()
        return face, r


def fit(f, W, H):
    """The middle of a picture in the shape W x H: a square clip or a 4:3 camera is cut, never squashed."""
    h, w = f.shape[:2]
    if w * H > h * W:
        n = round(h * W / H); f = f[:, (w - n) // 2:(w - n) // 2 + n]
    elif w * H < h * W:
        n = round(w * H / W); f = f[(h - n) // 2:(h - n) // 2 + n]
    return f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)


class Source:
    """The newest camera frame, or a clip played at its own speed. Older frames are dropped, never queued. A clip is turned into JPEGs of
    the live size first and played as those, as a webcam sends them: `t` is when the JPEG is there, before it is decoded."""

    def __init__(self, src, w, h):
        self.file = not str(src).isdigit()
        self.cap = cv2.VideoCapture(src if self.file else int(src))
        if not self.file:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # raw video is near 10 pictures/s on most USB cameras
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, max(w, h * 16 // 9)), self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h), self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.jpgs = []
        while self.file and len(self.jpgs) < 900:
            ok, f = self.cap.read()
            if not ok:
                break
            self.jpgs.append(cv2.imencode(".jpg", fit(f, w, h), [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
        ok, f = (bool(self.jpgs), cv2.imdecode(self.jpgs[0], 1)) if self.file else self.cap.read()
        if not ok:
            raise SystemExit("No picture from the camera. macOS may need to allow it: System Settings, Privacy & Security, Camera, Terminal.")
        self.size, self.new, self.f, self.i, self.t = (w, h), threading.Condition(), f, 1, time.perf_counter()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.on, self.thread = True, threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def close(self):
        self.on = False
        self.thread.join()
        self.cap.release()

    def loop(self):
        t0, k = time.perf_counter(), 0
        while self.on:
            if self.file:
                k += 1
                time.sleep(max(0, t0 + k / self.fps - time.perf_counter()))
                t = time.perf_counter()
                f = cv2.imdecode(self.jpgs[k % len(self.jpgs)], 1)
            else:
                ok, f = self.cap.read()
                t = time.perf_counter()
                if not ok:
                    continue
            with self.new:
                self.f, self.i, self.t = f, self.i + 1, t
                self.new.notify_all()

    def get(self, last):
        with self.new:
            while self.i == last:
                self.new.wait()
            f, i, t = self.f, self.i, self.t
        return fit(f, *self.size), i, t


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--source", default="0"), a.add_argument("--port", type=int, default=8780), a.add_argument("--mirror", type=int, default=None)
    a.add_argument("--measure", type=float, default=0), a.add_argument("--out", default=""), a.add_argument("--size", default="720x720", help="the middle of the camera picture, in this size"), a.add_argument("--no-page", action="store_true")
    a.add_argument("--npu", action="store_true"), a.add_argument("--all", action="store_true")
    a = a.parse_args()
    sys.setswitchinterval(0.0005)  # many threads that need Python for a moment each: let them take turns quickly
    w, h = map(int, a.size.split("x"))
    chain, src = LiveChain(w, h, a.npu, a.all), Source(a.source, w, h)
    mirror = (not src.file) if a.mirror is None else bool(a.mirror)
    begin, stop, ready = time.perf_counter(), threading.Event(), threading.Condition()
    lay = json.dumps({**message.layout(w, h, 30, 0, DEPTH_SIDE), "epoch": time.time()})  # epoch: the clock at t = 0, so the page can tell how old a picture is
    latest, stamps, delay = {"n": 0, "msg": b""}, [], []

    def work():
        i, t0, bad = 0, begin, 0
        while not stop.is_set():
            f, i, t = src.get(i)
            if mirror:
                f = cv2.flip(f, 1)  # like a mirror: what you expect from your own camera
            jpg = chain.pool.submit(lambda f=f: cv2.imencode(".jpg", cv2.flip(f, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())  # upside down, as the GPU wants it: turning it round in the browser costs more
            try:
                rec = chain(f, t - t0)
            except Exception as e:  # a frame the models choke on must not end the show
                chain.roi, bad = None, bad + 1
                print(f"frame dropped ({bad} so far): {e!r}", flush=True)
                continue
            msg = message.pack(rec, chain.dtype) + jpg.result()
            with ready:
                latest["msg"], latest["n"] = msg, latest["n"] + 1
                ready.notify_all()
            now = time.perf_counter()
            stamps.append(now), delay.append((now - t) * 1e3)

    class Web(http.server.SimpleHTTPRequestHandler):
        """The page's files, /layout, and /next?after=N: the newest result once it is newer than N. The page asks again when it has it, so
        results never queue up and get old."""
        protocol_version = "HTTP/1.1"

        def __init__(self, *k): super().__init__(*k, directory=C.ROOT)
        def log_message(self, *_): pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            if LOCAL.fullmatch(self.headers.get("Origin", "")):  # pages of this machine only: this is his camera
                self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
                self.send_header("Access-Control-Expose-Headers", "X-N")
            super().end_headers()

        def do_GET(self):
            what, _, after = self.path.partition("?after=")
            if what not in ("/layout", "/next"):
                return super().do_GET()
            body, n = lay.encode(), 0
            if what == "/next":
                with ready:
                    ready.wait_for(lambda: latest["n"] != int(after or 0) and latest["n"] or stop.is_set(), 2)
                    body, n = latest["msg"], latest["n"]
            self.send_response(200), self.send_header("X-N", str(n)), self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):  # the page was closed
                self.close_connection = True

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads, allow_reuse_address = True, True

        def handle_error(self, *_): pass  # a page that goes away in the middle of a request

    Web.wbufsize, Web.disable_nagle_algorithm = 1 << 20, True
    httpd = Server(("127.0.0.1", a.port), Web)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    url = f"http://localhost:{a.port}/web/?live"
    print("Open", url, "  Space opens and closes the view.", flush=True)
    if not a.no_page:
        webbrowser.open(url)
    if a.measure:
        stop.wait(5)  # warm up
        n0, d0 = len(stamps), chain.dep_n
        stop.wait(a.measure)
        s, d = np.array(stamps[n0:]), delay[n0:]
        gaps = np.diff(s) * 1e3
        res = {"what": "live chain on " + ("the IQ-9075's NPU" if a.npu else "the Mac's CPU") + ": camera or clip frame in to message ready, the page not included", "machine": platform.platform(), "source": os.path.basename(a.source), "size": a.size, "seconds": a.measure,
               "messages_per_s": round(len(gaps) / (s[-1] - s[0]), 1), "gap_ms": {"median": round(float(np.median(gaps)), 1), "p95": round(float(np.percentile(gaps, 95)), 1)}, "delay_ms": {"median": round(statistics.median(d), 1), "p95": round(float(np.percentile(d, 95)), 1)},
               "depth_per_s": round((chain.dep_n - d0) / a.measure, 1), "median_ms": {k: round(statistics.median(v), 2) for k, v in chain.ms.items()}, "load_average": os.getloadavg()[0]}
        print(json.dumps(res, indent=1), flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        stop.set()
    while not stop.wait(1):  # short waits, so Ctrl+C is heard
        pass
    worker.join()
    httpd.shutdown()
    if delay:
        print("frame to message, ms, median of the last 300:", round(statistics.median(delay[-300:]), 1), flush=True)
    src.close(), chain.close()  # a thread that is still inside OpenCV when Python ends takes the process down


if __name__ == "__main__":
    main()
