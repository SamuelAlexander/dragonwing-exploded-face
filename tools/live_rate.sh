#!/bin/bash
# Live rate with a clip as the camera, the page open beside it:  tools/live_rate.sh CLIP [--wait]     --wait: first wait for a quiet Mac
# Writes results/live-mac.json (models) and results/live-page.json (page). About 45 s once it starts.
set -eu
cd "$(dirname "$0")/.."; clip=$1
idle() { top -l 2 -n 0 -s 5 | awk '/CPU usage/ {v=$7} END {printf "%d", v}'; }
if [ "${2:-}" = --wait ]; then n=0; while [ $n -lt 3 ]; do if [ "$(idle)" -ge 75 ]; then n=$((n+1)); else n=0; sleep 20; fi; done; fi
before=$(idle)
.venv/bin/python scripts/live.py --no-page --source "$clip" --measure 32 --out results/live-mac.json > /dev/null 2>&1 & p=$!
sleep 4; node tools/livecheck.mjs 20 "${SHOT:-/tmp/live.jpg}" results/live-page.json; wait $p
.venv/bin/python - "$before" <<'P'
import json, sys
for f in ("results/live-mac.json", "results/live-page.json"):
    d = json.load(open(f)); d["mac_idle_before_percent"] = int(sys.argv[1]); json.dump(d, open(f, "w"), indent=1)
d = json.load(open("results/live-mac.json")); print("results/s", d["messages_per_s"], "gap ms", d["gap_ms"], "delay ms", d["delay_ms"], "depth/s", d["depth_per_s"], "idle before", sys.argv[1], "%")
P
