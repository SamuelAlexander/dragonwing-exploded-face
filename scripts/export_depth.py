"""Depth Anything V2 Small in the camera's own shape instead of a padded 518 x 518 square: fewer patches, less time on the NPU.

    python scripts/export_depth.py OUT 518x294 448x252

Same weights and code as AI Hub's depth_anything_v2 (qai_hub_models), compiled on AI Hub to a float .tflite. Needs an AI Hub account.
"""
import json, sys

import qai_hub as hub
import torch
from qai_hub_models.models.depth_anything_v2.model import DepthAnythingV2
from qai_hub_models.utils.input_spec import make_torch_inputs

out, sizes = sys.argv[1], [tuple(map(int, s.split("x"))) for s in sys.argv[2:]]
dev, model, jobs = hub.Device("Dragonwing IQ-9075 EVK"), DepthAnythingV2.from_pretrained().to("cpu"), {}
for w, h in sizes:
    spec = model.get_input_spec(height=h, width=w)
    traced = torch.jit.trace(model, make_torch_inputs(spec), check_trace=False)
    jobs[w, h] = hub.submit_compile_job(model=traced, input_specs=spec, device=dev, name=f"depth_anything_v2_{w}x{h}",
                                        options=f"--target_runtime tflite --output_names {','.join(model.get_output_names())} --force_channel_last_input image")
    print("submitted", w, h, jobs[w, h].job_id, flush=True)
for (w, h), j in jobs.items():
    j.wait()
    print(w, h, j.job_id, j.get_status().state, j.get_status().message, flush=True)
    if j.get_status().success:
        print("saved", j.get_target_model().download(f"{out}/depth_anything_v2_{w}x{h}.tflite"), flush=True)
json.dump({f"{w}x{h}": j.job_id for (w, h), j in jobs.items()}, open(f"{out}/jobs.json", "w"))
