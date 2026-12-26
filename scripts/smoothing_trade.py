"""What each strength of the One Euro filters takes away (shake on a still second) and costs (lag on the fastest move and blink).

    .venv/bin/python scripts/smoothing_trade.py [NAME]      # reads data/NAME/raw.npz, writes results/smoothing-NAME.json
"""
import json
import os
import sys

import numpy as np

import chain as C
import check_glue as G
import message

SETS = {"heavier: speed gain / 4": (1.0, 0.25), "heavier: speed gain / 2": (1.0, 0.5), "used": (1.0, 1.0), "lighter: speed gain x 2": (1.0, 2.0),
        "lighter: both x 2": (2.0, 2.0)}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "sample-gaze"
    folder = os.path.join(C.ROOT, "data", name)
    raw = {k: v for k, v in np.load(os.path.join(folder, "raw.npz")).items() if k not in ("mask", "depth")}
    fps = message.read(folder)[1]["fps"]
    m = G.moments(raw, fps)
    out = {"clip": name, "windows": {k: v for k, v in m.items() if k != "openness"}, "filters_used": C.FILTERS, "sets": {}}
    print(out["windows"])
    for label, (a, b) in SETS.items():
        sm = C.Smoother({k: (f * a, g * b) for k, (f, g) in C.FILTERS.items()})
        rows = [sm({k: raw[k][i] for k in raw}, float(raw["t"][i, 0])) for i in range(len(raw["t"]))]
        rec = {k: np.stack([np.asarray(r[k]).reshape(raw[k][0].shape) for r in rows]) for k in raw}
        s = G.smoothing(raw, rec, fps, m)
        out["sets"][label] = s
        print(label)
        for k in G.LAYERS:
            v = s[k]
            print(f"  {k:5s} shake {v['jitter_raw']:.3f} -> {v['jitter_smooth']:.3f} %   lag {v['lag_frames_fast_move']:.2f} frames"
                  + (f"   blink {v['lag_frames_blink_lids']:.2f}" if "lag_frames_blink_lids" in v else ""))
        for k in ("gaze", "rot"):
            v = s[k]
            print(f"  {k:5s} step  {v['step_deg_raw']:.2f} -> {v['step_deg_smooth']:.2f} deg   lag {v['lag_frames_fast_move']:.2f} frames")
    json.dump(out, open(os.path.join(C.ROOT, "results", f"smoothing-{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
