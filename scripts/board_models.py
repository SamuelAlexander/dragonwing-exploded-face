"""Each model by itself on the board: does the NPU give the CPU's answer, and how long does it take?

    .venv/bin/python scripts/board_models.py prepare 0|1            # prepare half of the graphs on that NPU core (fills models/cache)
    .venv/bin/python scripts/board_models.py CLIP results/npu-models.json   # needs both halves; pin the governor first

--all adds the models no layer draws, the face recognition model among them.
The inputs are what the chain feeds each model on five frames across the clip, answered by the CPU. Times are invoke plus copying the
tensors in and out, 5 warm-up and 50 timed runs, one model at a time on an otherwise idle board.
"""
import json, os, sys, time

import cv2
import numpy as np

import chain as C

EVERY = "--all" in sys.argv and not sys.argv.remove("--all")  # also the models no layer draws; needs fetch_models.py --all
NAMES = ["depth_anything_v2", "sixd_repnet", "hrnet_face", "face_attrib_net", "facemap_3dmm", "eyegaze", "face_det_lite", "mobile_facenet",
         "google_face_landmarks", "mediapipe_face_landmarks", "face_blendshapes", "mediapipe_selfie"]
if not EVERY:
    NAMES = [n for n in NAMES if n not in (*C.UNSEEN, "mediapipe_face_landmarks")]


def main():
    if sys.argv[1] == "prepare":
        for n in NAMES[int(sys.argv[2])::2]:
            t = time.perf_counter()
            m = C.Model(n, backend="htp" + sys.argv[2])
            m(np.zeros(m.inp[0]["shape"], np.float32))
            print(f"PREPARED {n} {time.perf_counter() - t:.1f} s", flush=True)
            del m
        return
    cap = cv2.VideoCapture(sys.argv[1])
    n, w, h = int(cap.get(7)), int(cap.get(3)), int(cap.get(4))
    seen, call = {}, C.Model.__call__

    def spy(self, x):
        out = call(self, x)
        seen.setdefault(self.name, []).append((x.copy(), {k: v.copy() for k, v in out.items()}))
        return out

    C.Model.__call__ = spy
    pick = np.linspace(20, n - 20, 5).astype(int)
    for lms in ("google", "aihub") if EVERY else ("google",):
        ch = C.Chain(w, h, threads=8, landmarks=lms, skip=(() if EVERY else C.UNSEEN) if lms == "google" else ("depth_anything_v2", "sixd_repnet", "hrnet_face", "face_attrib_net", "eyegaze", "mobile_facenet", "mediapipe_selfie"))
        for i in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ch.roi = None
            ch(cap.read()[1], i / 30)
    C.Model.__call__ = call
    res = {}
    for name in NAMES:
        t = time.perf_counter()
        m = C.Model(name, backend="htp0")
        xs = seen[name]
        m(xs[0][0])
        load = time.perf_counter() - t
        worst = {}
        for x, want in xs:
            for k, v in m(x).items():
                r = want[k]
                d = np.abs(v.astype(np.float64) - r)
                e = worst.setdefault(k, {"max": 0.0, "mean": 0.0, "range": 0.0, "bad": 0})
                e["max"], e["mean"], e["range"] = max(e["max"], float(np.nanmax(d))), max(e["mean"], float(np.nanmean(d))), max(e["range"], float(np.ptp(r)))
                e["bad"] += int((~np.isfinite(v)).sum())
        ms = []
        for i in range(55):
            x = xs[i % len(xs)][0]
            t = time.perf_counter()
            m(x)
            ms.append((time.perf_counter() - t) * 1e3)
        ms = ms[5:]
        res[name] = {"mean_ms": round(float(np.mean(ms)), 3), "p50_ms": round(float(np.median(ms)), 3), "p90_ms": round(float(np.percentile(ms, 90)), 3), "first_s": round(load, 2),
                     "inputs": len(xs), "against_cpu": {k: {a: (round(b, 5) if isinstance(b, float) else b) for a, b in v.items()} for k, v in worst.items()}}
        print("RESULT", name, json.dumps(res[name]), flush=True)
        del m
    zone = max(int(open(f"/sys/class/thermal/{z}/temp").read()) for z in os.listdir("/sys/class/thermal") if z.startswith("thermal_zone")) / 1000
    gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    json.dump({"what": "each model alone on NPU core 0 of the IQ-9075: tensors in, invoke, tensors out; 50 runs after 5", "htp_performance_mode": "1", "governor": gov,
               "delegate": "QAIRT 2.46.0", "ai_edge_litert": "2.5.0", "hottest_zone_c_after": zone, "clip": os.path.basename(sys.argv[1]), "models": res}, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
