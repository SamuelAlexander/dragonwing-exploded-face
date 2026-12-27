# Take a face apart into what AI models see

A picture of a person comes apart in 3D. Every layer is what a model sees in that frame, and all of them move with the face.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** Python, LiteRT, three.js  
**Models:** nine, all ready-made, no training  
**Difficulty:** Intermediate  
**Time:** About 15 minutes, once the board is set up  
**No board yet?** Step 1 needs just a computer, and runs slower there  
**Repository:** https://github.com/SamuelAlexander/dragonwing-exploded-face

![A man looks at the camera. His cutout lifts off the picture, turns into a depth map and back, and then landmarks, a wireframe, a white face surface and two eyeballs line up next to him. He smiles and looks around and every layer does the same. Then it all slides back into the picture](images/hero.gif)

*A recorded clip of me, shortened. Every frame went through all nine models on the board, and I rendered the 3D view afterwards.*

A face model usually gives you dots on a photo, and a second model gives you dots on another photo. I wanted to see what many of them see at the same moment, side by side, on a moving face. So I built a view that pulls the picture apart like an exploded drawing of a machine.

Nine models run together on the board's NPU. With a clip in place of the camera I get 30 results per second, as fast as the clip plays, typically 25 ms after the frame. Two models run less often: depth 10 times a second, and the face detector on every third frame.

## What you're looking at

![The whole row: the picture with a hole in it, the person cutout, landmarks, wireframe, a white surface with orange cheeks labeled Mouth open and Smile, and two eyeballs with orange rays](images/row.jpg)

*Six things at once, from left to right: the picture, the person, landmarks, wireframe, expression and gaze.*

The photo itself is never bent or painted on. It stays a flat picture, and only the cutout and the drawings leave it.

**The person and the depth map.** One model says which pixels are me, and another says how near each pixel is. Where both agree, I get cut out. That second opinion matters: the first model on its own keeps parts of my chair.

![The outline of the man lifts off the picture and leaves a hole. The view turns, and his cutout changes into a gray relief of his head and shoulders](images/lift.gif)

*The cutout turns into the depth map for a moment. The hole it leaves is part of the drawing.*

**Landmarks, wireframe, surface.** A model gives 68 points, and I join them with lines. The next gives 468 points in 3D, which make the wireframe and the surface.

![Lines of the landmark face break up into dashes, fly to the right and knit into a wireframe of a face, which then becomes a white surface with contour lines](images/knit.gif)

*A closer view. The dashes that fly from layer to layer are my drawing. The models don't feed each other that way: each works on the picture itself.*

**Expression.** The expression model reads 146 of those points, irises included, and returns 52 strengths such as "left mouth corner up". I turn these into a few plain words. The part of the face that moves gets the color, and the bar shows how much.

![The man laughs, opens his mouth and calms down. Next to him the white surface makes the same faces, with orange on the cheeks and jaw and the words Smile and Mouth open under it](images/expression.gif)

*Cropped to the person and the expression layer. It says what the face does, never what I feel. My resting face is subtracted first, because the model sees a slight pout in it.*

**Gaze.** The last model looks at a small crop of each eye and returns a direction.

![The man looks to the side and back to the camera. Two wireframe eyeballs next to him turn the same way, with orange rays for the direction](images/gaze.gif)

*Cropped to the person and the eyes. Both rays use the average of the two eyes, because the raw answers sometimes cross.*

## How it works

![Which model makes which layer. The picture goes to nine models on the Dragonwing IQ-9075, each with its time: MediaPipe Selfie makes the person, Depth Anything V2 the depth map, FaceMap 3DMM the landmarks, MediaPipe face landmarks the wireframe, MediaPipe Blendshapes the expression, EyeGaze the gaze. Three helpers, Face-Det-Lite, 6DRepNet and Face Attributes, find the face, the head turn and closed eyes](images/how-it-works.png)

The board sends a record per frame, with the points, the mask, the depth map and the scores. The page draws from that record and knows nothing about the models, so the same page plays a recording, renders a film or shows the live view. The format is in [docs/MESSAGE.md](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/main/docs/MESSAGE.md).

Depth is the slow model, at 65 ms. It has an NPU core to itself and delivers 10 times a second. In between, optical flow moves the last depth map along with the picture.

**When the models are unsure, the layers go home.** Two landmark models look at the same face independently. If their points drift apart, the head turns too far or no face is found, the drawings slide back onto the face and disappear until both agree again. While I blink, the rays go in.

![All layers fly back from the row into the picture, lie on the face for a moment as a thin wireframe, and are gone](images/close.gif)

*Closing the view is also a check: for a moment every layer lies on the face it came from.*

## Step 1: run it on your own computer

You need [uv](https://docs.astral.sh/uv/), Node.js, ffmpeg and Google Chrome. I tested this on a Mac with Apple silicon. The models are a download of about 350 MB.

```bash
git clone https://github.com/SamuelAlexander/dragonwing-exploded-face.git
cd dragonwing-exploded-face
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
npm install
.venv/bin/python scripts/fetch_models.py
```

Film yourself for about 22 seconds with your phone, face in the middle. That's as long as the whole sequence. Cut the clip to a square and run every frame through the models:

```bash
ffmpeg -i my-clip.mov -an -vf "crop='min(iw,ih)':'min(iw,ih)',scale=1080:1080,fps=30" me.mp4
.venv/bin/python scripts/run_clip.py me.mp4 --seconds 22
node tools/serve.mjs
```

My M1 Pro takes about 660 ms for a frame, so 22 seconds of video need about 7 minutes. For a quick first look use `--seconds 8`: everything moves until second 8, then your last frame stands still.

Then open http://localhost:8770/web/?play&clip=/data/me and watch yourself come apart. Drag the slider to look at any moment.

To save it as a video, run `tools/film.sh film.mp4 --clip /data/me` in a second terminal. The film is 21.3 s long. Add `--look tall --w 1080 --h 1350` for the upright version.

![The landmarks and the wireframe up close, both with the mouth wide open](images/landmarks.jpg)

*The two landmark models up close, mid laugh. The lips are worth checking on your own clip: they show best how well the points follow.*

## Step 2: run it on the board's NPU

Set up the board with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device) if you haven't yet. The NPU is reached through Qualcomm's QNN delegate:

```bash
ls -l /usr/lib/libQnnTFLiteDelegate.so      # already there? skip the next two lines
sudo apt-add-repository -y ppa:ubuntu-qcom-iot/qcom-ppa
sudo apt install -y libqnn1
```

I ran version 2.46. The archive now offers 2.49, which I haven't tested.

Then, on the board:

```bash
sudo apt install -y git python3-venv
git clone https://github.com/SamuelAlexander/dragonwing-exploded-face.git
cd dragonwing-exploded-face
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/fetch_models.py
```

From your computer, copy the clip of Step 1 to the board:

```bash
scp me.mp4 ubuntu@<your board>:dragonwing-exploded-face/
```

Then start the live version on the board, with the clip as the camera:

```bash
.venv/bin/python scripts/live.py --npu --no-page --source me.mp4
```

The first start took 19 s on my board, while the NPU prepared the models. After that they come from a cache, and a start takes 5 s.

The models run on the board, and your computer draws the picture, so ignore the address the board prints. On your computer, open a tunnel to the board. In a second terminal, start the page's server, unless it's still running from Step 1:

```bash
ssh -N -L 8780:localhost:8780 ubuntu@<your board>
```

```bash
node tools/serve.mjs
```

Open http://localhost:8770/web/?live&feed=8780 and press Space. The view opens, and Space closes it again. `f` is full screen, `i` shows the rates.

![The live view, drawn by the board: picture, person, landmarks, wireframe, surface and gaze](images/live-board.jpg)

*The live view with a clip as the camera, models and drawing both on the board.*

**A real camera:** `--source 0` takes `/dev/video0`. If Qualcomm's IMSDK is installed, a USB webcam is often `/dev/video2`, so that's `--source 2`. I haven't tried a webcam yet. All my runs, live ones included, used a recorded clip.

> **Gotcha:** the board can draw the page too, but its Firefox comes as a snap package and draws on the CPU in there. `scripts/board_page.py` starts the same Firefox outside the snap, where it finds the GPU. That's how I measured the page. It needs three.js there: first run `scp -r node_modules ubuntu@<your board>:dragonwing-exploded-face/` on your computer.

> **Gotcha:** the float version of Face Attributes gives wrong answers on this NPU, without any error. The 8-bit version is fine, and the script picks it for you.

> **Gotcha:** stop the live version with Ctrl+C, never with `kill -9`. Up to kernel 6.8.0-1093, the memory of the NPU otherwise stays taken until the next reboot. 6.8.0-1096 frees it.

## How fast is it?

| On the IQ-9075, with a clip as the camera | |
|---|---|
| Results | 30 per second, the clip's own rate |
| From a frame to its results | 25 ms (median), 95 % within 29 ms |
| New depth maps | 10 per second |
| Page drawn on the board, 1712 x 963 | 57 pictures per second |
| From a frame to its finished drawing on the board | 158 ms (median) |

The picture was 720 x 720, the NPU ran in its high-performance mode and the CPU at full clock. The camera itself and the monitor would add their own delay.

I measured the 158 ms in a pass of its own, where the page waits for the GPU after every step and draws fewer pictures. Most of it isn't the models. It's the trip into Firefox and the drawing.

## Does it read a face right?

Mostly. I recorded a take where a voice asked me for a movement every four seconds, and counted how long the right word stood.

![Bar chart of 13 movements. Smiles and the right wink 100 percent, raised brows 98, kiss 92, squint 87, lips to the left 80, left wink 69, blinking 56, mouth wide open 52. Eyes wide open, frown and lips to the right 0](images/expressions.png)

*I tuned the words on this same take, so it's the friendly test. On a second take, a wide open mouth was called "Smile" the whole time.*

A few more limits:

- **It has only seen my face.** I tested no one else.
- **A frown barely registers.** Wide eyes are read as raised brows.
- **Gaze is coarse.** It gets left, right, up and down right on both takes, but looking into the lens reads as 2 to 4 degrees to the side.
- **A chin can slip.** With the mouth wide open or the head tilted down, the 68 points sit a little below the real jaw.
- **A single face.** With several people it follows the one that's biggest in the picture.

## What it doesn't do

There is no guess about emotion, age, sex or who you are. Nothing from the live view is stored. The scripts can also run a face recognition model that returns 128 numbers for a face, but no layer shows it and it's off by default. If you switch it on with `--all`, do that with your own face or ask first: those numbers can identify a person. Its files aren't part of the normal download: run `.venv/bin/python scripts/fetch_models.py --all` first.

## Credits

- **Models from [Qualcomm AI Hub](https://aihub.qualcomm.com):** Face-Det-Lite, FaceMap 3DMM and Face Attributes by Qualcomm, [MediaPipe Selfie](https://github.com/google-ai-edge/mediapipe) by Google, [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Small), [EyeGaze](https://github.com/david-wb/gaze-estimation) by david-wb, [6DRepNet](https://github.com/thohemp/6DRepNet).
- **Straight from Google:** MediaPipe's face landmarks and Blendshapes.
- **Drawing:** [three.js](https://threejs.org). Font: Montserrat, SIL Open Font License.
- Licenses and checksums of every model file: [models/SOURCES.md](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/main/models/SOURCES.md).

Code: Apache-2.0. The films and pictures show me. Please don't use them to train or test anything that recognizes people. Parts that aren't mine are in [THIRD-PARTY-NOTICES.md](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/main/THIRD-PARTY-NOTICES.md).
