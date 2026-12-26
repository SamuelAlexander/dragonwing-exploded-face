# Model files

`scripts/fetch_models.py` downloads everything here and checks each SHA-256. The `.tflite` files are the float versions prebuilt by
Qualcomm AI Hub, release v0.70.0 (LiteRT 1.4.2, QAIRT 2.51), from
`https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/<model>/releases/v0.70.0/<model>-tflite-float.zip`.
They are the same files the NPU takes. None of them is in git. Licenses are the ones AI Hub lists in each model's `manifest.yaml`.

| File here | AI Hub model, file | Input | License | Upstream | SHA-256 |
|---|---|---|---|---|---|
| `face_det_lite.tflite` | face_det_lite | 480x640 gray | BSD-3-Clause | Qualcomm | `1b683b45f2bbbd3cb4427a9592d356c2ca2b3cc42ea26617b3e048e1fb96d5ae` |
| `facemap_3dmm.tflite` | facemap_3dmm | 128x128 | BSD-3-Clause | Qualcomm | `478e2a402c1b9b0c140686ee6453ccccfd11cd0fc585b71089476e76123e64ea` |
| `eyegaze.tflite` | eyegaze | 96x160 gray | BSD-3-Clause, as AI Hub lists it; the upstream repository has no license file (26 Dec 2026) | david-wb/gaze-estimation | `3dae7ca45e84a251728f57e051d18c9d380d1e3042d0411313387159e9a66545` |
| `mediapipe_face_landmarks.tflite` | mediapipe_face, `face_landmark_detector` | 192x192 | Apache-2.0 | MediaPipe, by way of zmurez/MediaPipePyTorch | `8c92d38961649ae773f28deeb86d59aac7a5c4529f2b3b0e4c88ff292708802f` |
| `hrnet_face.tflite` | hrnet_face | 256x256 | MIT | HRNet/HRNet-Facial-Landmark-Detection (HR18-COFW) | `0224ab37e3b3e9b62493750be7de855dddc8b15fdbbe300684ca7897039aafb3` |
| `sixd_repnet.tflite` | sixd_repnet, `pose_estimator` | 224x224 | MIT | thohemp/6DRepNet (300W-LP) | `11fb4fc3cf3213ef92be200d352ede5c7cb8ee2dcbb97c2d79415de746d2fb50` |
| `face_attrib_net.tflite` | face_attrib_net | 128x128 | BSD-3-Clause | Qualcomm | `21565d55313ba3ce86df9e712e9f6c47ae69ac8ff20a5ae06b072cdb20c97b9d` |
| `face_attrib_net_w8a8.tflite` | face_attrib_net, `...-tflite-w8a8.zip` | 128x128, 8 bits | BSD-3-Clause | Qualcomm; used on the NPU, where the float file answers wrongly | `a31aea0d31e329e724aa72d3152a47a3e8011872f1d8aaabd6f0246c5ca9031d` |
| `mobile_facenet.tflite` | mobile_facenet, `face_recognizer` | 2 x 112x112 | Apache-2.0 | foamliu/MobileFaceNet | `739531feb8a527658d8719bc2b2f058f6629f650fe47e4c5200a8260942be6e0` |
| `retinaface.tflite` | mobile_facenet, `face_detector` | 640x640 | Apache-2.0 | foamliu/MobileFaceNet; only used to check the alignment | `b1dbf014b8f5be8d0c7faafb295b4c01c376a149aa01acd5d0b9523aaca3fdfa` |
| `mediapipe_selfie.tflite` | mediapipe_selfie | 256x256 | Apache-2.0 | MediaPipe | `83ca82ee2a938836e64002be2fe0b44b9bcbe7a2b3c70c1b6e96b5fd2978e75f` |
| `depth_anything_v2.tflite` | depth_anything_v2 (Small) | 518x518 | MIT (code, as listed); the Small weights are Apache-2.0 | depth-anything/Depth-Anything-V2-Small-hf | `83c522c1de290937b67b39e5bdce7de17d93f395d7d2df78e9b7ed1c61b23a53` |
| `google_face_landmarks.tflite` | none: Google's `face_landmarker.task` (float16, version 1), `face_landmarks_detector.tflite` | 256x256 | Apache-2.0 | [MediaPipe](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task); the default | `c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5` |
| `face_blendshapes.tflite` | none: `face_blendshapes.tflite` in the same `face_landmarker.task` (Blendshape V2) | 146 points | Apache-2.0 | MediaPipe | `4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082` |

FaceMap's basis (its 265 numbers to 68 points), from `.../qai-hub-models/models/facemap_3dmm/v1/`, BSD-3-Clause:

| File here | SHA-256 |
|---|---|
| `3dmm/meanFace.npy` | `e3208f297372c80878910f1bfb2df703efdc6b2beb437d6ad3cbccf864e1976b` |
| `3dmm/shapeBasis.npy` | `8c037c5615b83369531bc6f6f94d0f7f1b46b36ad41b73002542f9c1be970544` |
| `3dmm/blendShape.npy` | `15476b06029b948048b1b9aa5273983036e5f185ab1667fd68193d4ebe9b829a` |

Face-Det-Lite, FaceMap and EyeGaze give the same outputs as the older exports in the dragonwing-gaze-attention project (largest difference
0.0012 heatmap cells on an eye point; frame at 3.0 s of `sample-gaze.mov`).
