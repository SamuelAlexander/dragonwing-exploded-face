# The message between the models and the picture

The tracker (the IQ-9075's NPU or a Mac's CPU) sends a record per camera frame. The view knows nothing else about the
models. A recorded clip is the same records back to back, so the scene, the preview and the live version share all code.

## Record
Fixed size, little endian, fields in the order of `layout.json`. `layout.json` is
`{"stride": bytes, "w": 1920, "h": 1080, "fps": 30, "n": 567, "fields": [{"name","dtype","shape","offset"}, ...]}`,
`dtype` is `f32`, `f16` (half float) or `u8`, every offset a multiple of 4. All 2D points are pixels of the source frame, y down.

| Field | dtype, shape | From | Meaning |
|---|---|---|---|
| `t` | f32 [1] | camera | seconds |
| `ok` | f32 [1] | chain | 1 when a face was found on this frame, else 0 (`mask` and `depth` are still this frame's; the other fields hold the last good values) |
| `box` | f32 [4] | Face-Det-Lite | x0, y0, x1, y1 |
| `score` | f32 [1] | Face-Det-Lite | 0 to 1 |
| `five` | f32 [5,2] | Face-Det-Lite | right eye, left eye, nose, right and left mouth corner (his right) |
| `mesh` | f32 [468,3] | MediaPipe face landmarks | x, y in pixels, z in the same unit, smaller is nearer the camera |
| `p68` | f32 [68,2] | FaceMap 3DMM | iBUG-68 points, pixels |
| `v68` | f32 [68,3] | FaceMap 3DMM | the same points in the model's 3D space, scaled to pixels: x, y as `p68`, z relative to their mean, smaller is nearer |
| `hr` | f32 [29,2] | HRNetFace | its landmarks, pixels |
| `eyes` | f32 [2,34,2] | EyeGaze | his right eye, his left eye: 0-15 lids, 16-31 iris edge, 32 iris center, 33 eyeball center |
| `gaze` | f32 [2,3] | EyeGaze | unit direction per eye, camera space: x right, y down, z into the scene (looking at the lens is 0,0,-1) |
| `rot` | f32 [3,3] | 6DRepNet | head rotation, rows, same axes as `gaze`; identity is a face looking straight at the lens |
| `attr` | f32 [4] | Face Attributes | eyes closed, glasses, sunglasses, mask: 0 to 1 |
| `emb` | f32 [128] | MobileFaceNet | the identity vector, unit length; all zeros unless `--all` was given |
| `face` | f32 [52] | MediaPipe Blendshape V2 | what the face does, 0 to 1 each, names in `FACE_NAMES` of `scripts/decode.py` (left and right are his own) |
| `mask` | u8 [256,256] | MediaPipe Selfie | person 0 to 255, over the whole frame squashed to 256 x 256 |
| `depth` | f16 [H,W] | Depth Anything V2 | relative inverse depth over the whole frame, 0 to 1, 1 nearest, scaled per clip and not per frame |

Values are lightly smoothed (One Euro filter) except `score`, `attr`, `emb` and `face`. Raw values stay in the clip's `raw.npz`.

## Live
`scripts/live.py` answers on its own port (8780), to pages of the same machine only. `/layout` is `layout.json`, with `epoch`, the clock in seconds at `t` = 0. `/next?after=N`
waits for a result newer than N and returns the record, followed directly by the camera frame as a JPEG that is upside down (as the GPU takes it); the header `X-N` holds its number.
The page asks for the next one when it has the last, so results never queue. Depth travels at 256 x 144. The picture and the results belong to the same frame, except depth: it is some
frames old and carried along with the picture's own motion (optical flow). On the Mac the slower models are spread over a few frames as well.
