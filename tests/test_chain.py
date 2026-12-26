"""Quick checks of the model chain. What needs the models (scripts/fetch_models.py --all) or the author's clips is skipped without them.

    .venv/bin/python -m pytest -q tests/test_chain.py
"""
import json
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import chain as C  # noqa: E402
import check_glue  # noqa: E402
import decode as D  # noqa: E402
import message  # noqa: E402

CLIP = os.path.join(ROOT, "data", "sample-gaze")
CLIPS = [c for c in ("sample-gaze", "sample02") if os.path.exists(os.path.join(ROOT, "data", c, "layout.json"))]
HAS = lambda *names: all(os.path.exists(os.path.join(ROOT, "models", n + ".tflite")) for n in names)
needs_models = pytest.mark.skipif(not HAS("face_det_lite", "depth_anything_v2", "mobile_facenet"), reason="run scripts/fetch_models.py --all first")
needs_clip = pytest.mark.skipif("sample-gaze" not in CLIPS, reason="needs the author's clip, which is not in the repo")


# ---------------------------------------------------------------- the message
def test_layout_matches_the_contract():
    lay = message.layout(1920, 1080, 30, 1)
    want = {"t": [1], "ok": [1], "box": [4], "score": [1], "five": [5, 2], "mesh": [468, 3], "p68": [68, 2], "v68": [68, 3], "hr": [29, 2],
            "eyes": [2, 34, 2], "gaze": [2, 3], "rot": [3, 3], "attr": [4], "emb": [128], "face": [52], "mask": [256, 256], "depth": [291, 518]}
    assert {f["name"]: f["shape"] for f in lay["fields"]} == want
    assert [f["name"] for f in lay["fields"]] == list(want)
    assert {f["name"] for f in lay["fields"] if f["dtype"] == "u8"} == {"mask"}
    assert {f["name"] for f in lay["fields"] if f["dtype"] == "f16"} == {"depth"}
    end = 0
    for f in lay["fields"]:
        assert f["offset"] % 4 == 0 and f["offset"] >= end
        end = f["offset"] + int(np.prod(f["shape"])) * {"f32": 4, "f16": 2, "u8": 1}[f["dtype"]]
    assert lay["stride"] % 4 == 0 and lay["stride"] >= end


def test_pack_round_trip():
    lay = json.loads(json.dumps(message.layout(1920, 1080, 30, 1)))  # as a reader of layout.json gets it
    dt, rng = message.dtype_of(lay), np.random.default_rng(1)
    rec = {k: (rng.integers(0, 256, dt[k].shape) if k in ("mask", "depth") else rng.normal(size=dt[k].shape)) for k in dt.names}
    data = message.pack(rec, dt)
    assert len(data) == lay["stride"]
    for f in lay["fields"]:  # read by hand, from the offsets alone
        n = int(np.prod(f["shape"]))
        a = np.frombuffer(data, {"f32": "<f4", "f16": "<f2", "u8": "u1"}[f["dtype"]], n, f["offset"]).reshape(f["shape"])
        np.testing.assert_allclose(a, rec[f["name"]], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", CLIPS)
def test_recorded_clip(name):
    recs, lay = message.read(os.path.join(ROOT, "data", name))
    assert len(recs) == lay["n"] and os.path.getsize(os.path.join(ROOT, "data", name, "records.bin")) == lay["n"] * lay["stride"]
    assert len(os.listdir(os.path.join(ROOT, "data", name, "frames"))) == lay["n"]
    for k in recs.dtype.names:
        assert np.isfinite(recs[k]).all(), k
    np.testing.assert_allclose(np.linalg.norm(recs["emb"], axis=1), 1, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(recs["gaze"], axis=2), 1, atol=1e-4)
    np.testing.assert_allclose(recs["rot"] @ recs["rot"].transpose(0, 2, 1), np.broadcast_to(np.eye(3), (len(recs), 3, 3)), atol=1e-4)
    np.testing.assert_allclose(np.linalg.det(recs["rot"]), 1, atol=1e-4)
    assert (recs["v68"][:, 30, 2] < recs["v68"][:, [0, 16], 2].min(1)).all()  # the nose is nearer than the jaw's ends
    assert (recs["mesh"][:, 1, 2] < recs["mesh"][:, [234, 454], 2].min(1)).all()


# ---------------------------------------------------------------- signs, seen by eye on these frames of sample-gaze.mov
SIGNS = {  # frame: what the picture shows; (field, axis, sign, at least)
    140: ("head to the lens, eyes up", [("gaze", 1, -1, 0.2)]),
    225: ("head and eyes to the left of the image", [("face", 0, -1, 0.25), ("gaze", 0, -1, 0.2)]),
    270: ("head and eyes to the right of the image", [("face", 0, 1, 0.25), ("gaze", 0, 1, 0.4)]),
    315: ("head and eyes down", [("face", 1, 1, 0.25), ("gaze", 1, 1, 0.2)]),
}


@pytest.fixture(scope="module")
def chain():
    if not HAS("mobile_facenet"):
        pytest.skip("run scripts/fetch_models.py --all first")
    return C.Chain(1920, 1080, threads=4, smooth=False, skip=("depth_anything_v2", "mediapipe_selfie", "hrnet_face", "face_attrib_net"))


@needs_clip
@pytest.mark.parametrize("frame", SIGNS)
def test_signs(chain, frame):
    chain.roi = None  # single frames, not a sequence
    rec = chain(cv2.imread(os.path.join(CLIP, "frames", f"{frame:05d}.jpg")), 0.0)
    assert rec["ok"] == 1
    v = {"face": -np.asarray(rec["rot"])[:, 2], "gaze": np.mean(rec["gaze"], 0)}  # where the face points; the mean of both eyes
    for field, axis, sign, least in SIGNS[frame][1]:
        assert sign * v[field][axis] > least, (SIGNS[frame][0], field, v[field])
    assert v["face"][2] < 0 and v["gaze"][2] < 0  # both toward the camera


@needs_clip
def test_rotation_agrees_with_the_3d_face(chain):
    """6DRepNet against FaceMap's own points: the face's right-to-left axis from the outer eye corners in 3D."""
    recs, _ = message.read(CLIP)
    a = recs["v68"][:, 45] - recs["v68"][:, 36]
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip((a * recs["rot"][:, :, 0]).sum(1), -1, 1)))
    print("median", np.median(angle).round(1), "p95", np.percentile(angle, 95).round(1), "degrees")
    assert np.median(angle) < 10


@needs_models
def test_no_face_keeps_the_last_record(chain):
    before = chain.last
    rec = chain(np.zeros((1080, 1920, 3), np.uint8), 1.0)
    assert rec["ok"] == 0
    if before is not None:
        np.testing.assert_array_equal(rec["mesh"], before["mesh"])
    assert len(message.pack(rec, chain.dtype)) == chain.layout["stride"]


# ---------------------------------------------------------------- the same person, the same place
SAME_PERSON = float(np.cos(np.radians(74.18)))  # the zoo's "same person" limit for this model (mobile_facenet/model.py)


@pytest.mark.parametrize("name", CLIPS)
def test_same_person_across_the_clip(name):
    recs, _ = message.read(os.path.join(ROOT, "data", name))
    r = check_glue.identity(recs["emb"][recs["ok"][:, 0] > 0].astype(np.float64))
    print(name, r)
    assert r["pairs_median"] > 0.8 and r["pairs_min"] > SAME_PERSON


# sample02 misses 6 of the 28 limits (results/glue.json): he sits farther away and tilts his head down, and the 68-point jaw then lies
# about 12 px under his chin. The limits stay.
KNOWN = {"sample02": pytest.mark.xfail(reason="68-point jaw lies low on a head tilted down", strict=True)}


@pytest.mark.parametrize("name", [pytest.param(c, marks=KNOWN.get(c, ())) for c in CLIPS])
def test_glue(name):
    res = check_glue.measure(name)[0]
    failed = [(a, b, c) for a, b, c, ok in check_glue.verdict(res) if not ok]
    assert not failed, failed


@needs_clip
def test_live_face_comes_back_elsewhere():
    """A face on the left, nobody, then on the right: the live chain follows, and the person mask is the new picture's."""
    import live
    frames = os.path.join(ROOT, "data", "sample-gaze", "frames")
    f = cv2.resize(cv2.imread(os.path.join(frames, "00180.jpg"))[:, 420:1500], (720, 720), interpolation=cv2.INTER_AREA)
    left, right, none = (np.full((720, 1280, 3), 128, np.uint8) for _ in range(3))
    left[:, :720], right[:, 560:] = f, f
    c = live.LiveChain(1280, 720)
    a = c(left, 0.0)
    gone = [c(none, i / 10) for i in range(1, 8)]
    e = gone[-1]
    assert [int(g["ok"][0] if np.ndim(g["ok"]) else g["ok"]) for g in gone][live.EVERY["face_det_lite"] - 1:] == [0, 0]  # noticed at the next look of the detector
    assert np.abs(e["mask"].astype(int) - a["mask"]).mean() > 5
    for i in range(8, 16):
        b = c(right, i / 10)
        assert b["ok"] == 1
        assert abs(b["mesh"][:, 0].mean() - a["mesh"][:, 0].mean() - 560) < 40, b["box"]
        x0, y0, x1, y1 = b["box"]
        assert x0 < b["mesh"][:, 0].mean() < x1 and y0 < b["mesh"][:, 1].mean() < y1
