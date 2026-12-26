"""Bring every model file into models/ from its public source and check its SHA-256.

    .venv/bin/python scripts/fetch_models.py [--all] [--cache FOLDER]    (FOLDER: where downloaded zips are kept or already are)

--all also brings the models no layer draws, MobileFaceNet (an identity vector) among them. The tests of the author's clips use them.
"""
import argparse
import hashlib
import io
import os
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models"
RELEASE = "v0.70.0"

# our name: (AI Hub model id, file inside its release zip, SHA-256)
MODELS = {
    "face_det_lite.tflite": ("face_det_lite", "face_det_lite.tflite", "1b683b45f2bbbd3cb4427a9592d356c2ca2b3cc42ea26617b3e048e1fb96d5ae"),
    "facemap_3dmm.tflite": ("facemap_3dmm", "facemap_3dmm.tflite", "478e2a402c1b9b0c140686ee6453ccccfd11cd0fc585b71089476e76123e64ea"),
    "eyegaze.tflite": ("eyegaze", "eyegaze.tflite", "3dae7ca45e84a251728f57e051d18c9d380d1e3042d0411313387159e9a66545"),
    "mediapipe_face_landmarks.tflite": ("mediapipe_face", "face_landmark_detector.tflite", "8c92d38961649ae773f28deeb86d59aac7a5c4529f2b3b0e4c88ff292708802f"),
    "hrnet_face.tflite": ("hrnet_face", "hrnet_face.tflite", "0224ab37e3b3e9b62493750be7de855dddc8b15fdbbe300684ca7897039aafb3"),
    "sixd_repnet.tflite": ("sixd_repnet", "pose_estimator.tflite", "11fb4fc3cf3213ef92be200d352ede5c7cb8ee2dcbb97c2d79415de746d2fb50"),
    "face_attrib_net.tflite": ("face_attrib_net", "face_attrib_net.tflite", "21565d55313ba3ce86df9e712e9f6c47ae69ac8ff20a5ae06b072cdb20c97b9d"),
    "face_attrib_net_w8a8.tflite": ("face_attrib_net", "face_attrib_net.tflite", "a31aea0d31e329e724aa72d3152a47a3e8011872f1d8aaabd6f0246c5ca9031d", "w8a8"),  # for the NPU: the float file answers wrongly there
    "mobile_facenet.tflite": ("mobile_facenet", "face_recognizer.tflite", "739531feb8a527658d8719bc2b2f058f6629f650fe47e4c5200a8260942be6e0"),
    "retinaface.tflite": ("mobile_facenet", "face_detector.tflite", "b1dbf014b8f5be8d0c7faafb295b4c01c376a149aa01acd5d0b9523aaca3fdfa"),
    "mediapipe_selfie.tflite": ("mediapipe_selfie", "mediapipe_selfie.tflite", "83ca82ee2a938836e64002be2fe0b44b9bcbe7a2b3c70c1b6e96b5fd2978e75f"),
    "depth_anything_v2.tflite": ("depth_anything_v2", "depth_anything_v2.tflite", "83c522c1de290937b67b39e5bdce7de17d93f395d7d2df78e9b7ed1c61b23a53"),
}
EXTRA = ("mediapipe_face_landmarks.tflite", "hrnet_face.tflite", "mobile_facenet.tflite", "retinaface.tflite")
# the 3D face basis that turns FaceMap's 265 numbers into points
BASIS = {
    "3dmm/meanFace.npy": ("facemap_3dmm/v1/meanFace.npy", "e3208f297372c80878910f1bfb2df703efdc6b2beb437d6ad3cbccf864e1976b"),
    "3dmm/shapeBasis.npy": ("facemap_3dmm/v1/shapeBasis.npy", "8c037c5615b83369531bc6f6f94d0f7f1b46b36ad41b73002542f9c1be970544"),
    "3dmm/blendShape.npy": ("facemap_3dmm/v1/blendShape.npy", "15476b06029b948048b1b9aa5273983036e5f185ab1667fd68193d4ebe9b829a"),
}

# Google's current landmark model and its expression model, inside MediaPipe's task file (a zip)
TASK = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
GOOGLE = {
    "google_face_landmarks.tflite": (TASK, "face_landmarks_detector.tflite", "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5"),
    "face_blendshapes.tflite": (TASK, "face_blendshapes.tflite", "4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082"),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def get(url):
    print("  downloading", url)
    with urllib.request.urlopen(url) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="folder with <model>-tflite-float.zip files, or their unpacked folders")
    ap.add_argument("--all", action="store_true", help="also the models no layer draws")
    args = ap.parse_args()
    out = os.path.join(ROOT, "models")
    os.makedirs(os.path.join(out, "3dmm"), exist_ok=True)
    zips, bad = {}, 0

    def member(model, name, kind="float"):
        folder = f"{model}-tflite-{kind}"
        if args.cache and os.path.exists(p := os.path.join(args.cache, folder, name)):
            return open(p, "rb").read()
        if folder not in zips:
            zips[folder] = zipfile.ZipFile(io.BytesIO(get(f"{BASE}/{model}/releases/{RELEASE}/{folder}.zip")))
        return zips[folder].read(next(n for n in zips[folder].namelist() if n.endswith("/" + name) or n == name))

    jobs = [(k, w, lambda m=m, n=n, q=q: member(m, n, *q)) for k, (m, n, w, *q) in MODELS.items() if args.all or k not in EXTRA]
    jobs += [(k, w, lambda u=u: get(f"{BASE}/{u}")) for k, (u, w) in BASIS.items()]
    jobs += [(k, w, lambda u=u, n=n: zipfile.ZipFile(io.BytesIO(get(u))).read(n)) for k, (u, n, w) in GOOGLE.items()]
    for name, want, load in jobs:
        path = os.path.join(out, name)
        if os.path.exists(path) and sha(open(path, "rb").read()) == want:
            print("ok      ", name)
            continue
        data = load()
        if sha(data) != want:
            print("MISMATCH", name, "got", sha(data))
            bad += 1
            continue
        with open(path, "wb") as f:
            f.write(data)
        print("fetched ", name, f"{len(data) / 1e6:.1f} MB")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
