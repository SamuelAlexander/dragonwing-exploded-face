"""Frames of a clip as BGR uint8, with the clip's own color matrix (OpenCV's reader assumes BT.601)."""
import json
import subprocess

import numpy as np


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate,color_space,color_range,nb_frames,pix_fmt",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    a, b = s["avg_frame_rate"].split("/")
    return s["width"], s["height"], int(a) / int(b), s


def frames(path, start=0.0, seconds=None):
    w, h, _, s = probe(path)
    matrix = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601"}.get(s.get("color_space"), "bt709")
    rng = "full" if s.get("color_range") == "pc" else "limited"
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", path]
    if seconds is not None:
        cmd += ["-t", str(seconds)]
    cmd += ["-map", "0:v:0", "-fps_mode", "passthrough", "-vf",
            f"scale=in_color_matrix={matrix}:in_range={rng}:out_range=full:flags=bicubic+accurate_rnd+full_chroma_int,format=bgr24",
            "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    while True:
        b = p.stdout.read(size)
        if len(b) < size:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()
