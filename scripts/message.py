"""The record between the models and the picture: fields, layout.json, packing. The contract is docs/MESSAGE.md."""
from __future__ import annotations

import json
import os

import numpy as np

DEPTH_W = 518  # Depth Anything V2 takes 518 x 518; a 16:9 frame letterboxed into it covers 518 x 291


def depth_shape(w, h, side=DEPTH_W):
    s = min(side / w, side / h)
    return int(h * s), int(w * s)


def fields(w, h, side=DEPTH_W):
    f = lambda *s: ("f32", list(s))
    u = lambda *s: ("u8", list(s))
    half = lambda *s: ("f16", list(s))
    return [("t", *f(1)), ("ok", *f(1)), ("box", *f(4)), ("score", *f(1)), ("five", *f(5, 2)), ("mesh", *f(468, 3)),
            ("p68", *f(68, 2)), ("v68", *f(68, 3)), ("hr", *f(29, 2)), ("eyes", *f(2, 34, 2)), ("gaze", *f(2, 3)),
            ("rot", *f(3, 3)), ("attr", *f(4)), ("emb", *f(128)), ("face", *f(52)), ("mask", *u(256, 256)),
            ("depth", *half(*depth_shape(w, h, side)))]


def layout(w, h, fps, n, side=DEPTH_W):
    off, out = 0, []
    for name, dtype, shape in fields(w, h, side):
        out.append({"name": name, "dtype": dtype, "shape": shape, "offset": off})
        size = int(np.prod(shape)) * {"f32": 4, "f16": 2, "u8": 1}[dtype]
        off += (size + 3) // 4 * 4
    return {"stride": off, "w": w, "h": h, "fps": fps, "n": n, "fields": out}


def dtype_of(lay):
    """numpy record dtype with the exact offsets of a layout."""
    kinds = {"f32": "<f4", "f16": "<f2", "u8": "u1"}
    return np.dtype({"names": [f["name"] for f in lay["fields"]],
                     "formats": [(kinds[f["dtype"]], tuple(f["shape"])) for f in lay["fields"]],
                     "offsets": [f["offset"] for f in lay["fields"]], "itemsize": lay["stride"]})


def pack(rec, dt):
    """dict (or numpy record) -> one record as bytes. Missing fields are an error."""
    a = np.zeros((), dt)
    for name in dt.names:
        a[name] = np.asarray(rec[name]).reshape(dt[name].shape)
    return a.tobytes()


def write(folder, recs, lay):
    """records.bin first, layout.json last and whole, so a watcher of layout.json never reads half a clip."""
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, "records.bin.tmp")
    recs.tofile(tmp)
    os.replace(tmp, os.path.join(folder, "records.bin"))
    tmp = os.path.join(folder, "layout.json.tmp")
    with open(tmp, "w") as f:
        json.dump(lay, f, indent=1)
    os.replace(tmp, os.path.join(folder, "layout.json"))


def read(folder):
    lay = json.load(open(os.path.join(folder, "layout.json")))
    return np.fromfile(os.path.join(folder, "records.bin"), dtype_of(lay)), lay
