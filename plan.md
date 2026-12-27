# Trash Sorting Prototype — Plan

## Goal

A rudimentary real-time prototype: place an item of trash on a **plain surface under a fixed, downward-facing camera**: my **iPhone**, streamed to the Mac as a webcam with Continuity Camera. Once the item is still, the system finds it and labels it **Recyclable**, **Compost**, or **Garbage**. Detection runs on **YOLO26** (Ultralytics). It is built and tuned first as a **Python + OpenCV** app, then ported to run **entirely in the browser** (OpenCV.js + ONNX Runtime Web, no server).

This is a learning project: I write the code myself; this plan says what to build and in what order, not how.

### Why a surface instead of holding items up
- No fingers hiding the object, and no hand detector needed.
- Fixed camera and a fixed background, so frames are consistent and easy to compare.
- The scene is still when classifying, so there's no motion blur.
- Closer to public datasets (TACO is litter on the ground; TrashNet is objects on plain backgrounds) and to a real sorting bin (items on a tray).

## Success criteria (prototype)

- **Python app:** runs live on the iPhone feed (Continuity Camera) at ≥15 FPS (YOLO26n/s on CPU or Apple Silicon MPS).
- **Browser app:** runs in Chrome with no backend at ≥10 FPS (YOLO26n, reduced input size if needed). *(Stretch: also runs in Safari on the iPhone itself.)*
- Shows a bounding box, the item's class, its bin (color-coded), and confidence.
- Shows **"No object"** when the drop zone is empty or nothing passes the confidence and stability checks.
- Makes a decision within **~1.5 s** after the item is placed and the hand is gone.
- Reaches ≥80% correct bin calls on a small held-out set of real clips of items placed on the surface, in **both** the Python and browser versions (they should agree).

---

## Step zero: write the rules

Before any code, write down my local rules for the three bins in `configs/bins.yaml` (as comments first, mapping later). Decide the edge cases up front:
- Greasy pizza box, coffee cup (paper vs. lined), "compostable" plastic cups
- Soft plastics / film, chip bags, styrofoam
- Dirty containers (rinse required?)

**Rule of thumb:** when unsure, the app says Garbage (avoids contaminating recycling).

---

## Physical setup

- **Camera:** iPhone pointing straight down (top-down), on a phone tripod, desk lamp arm, or shelf mount. **Fixed height**, roughly 40–70 cm, so items appear at a consistent size. Mark the mount position so it can be put back the same way. (See "Camera: iPhone" below.)
- **Surface:** plain, matte, single color that contrasts with most trash (a mid-gray or dark mat works better than white, since white paper and styrofoam vanish on white). No patterns, no gloss.
- **Lighting:** even and steady, ideally overhead or from two sides, to reduce hard shadows and glare. Avoid a window that changes through the day.
- **Drop zone:** a marked rectangle on the mat (tape the corners). The app only looks inside its matching region of the frame.
- **Calibration:** store the zone's frame coordinates and a reference photo of the empty surface in `configs/setup.yaml`. Re-calibrate if the camera moves.

### Camera: iPhone

The iPhone camera is far better than the laptop webcam and is easy to mount pointing down. Three ways to use it, in order:

1. **Continuity Camera (default, now).** Built into macOS Ventura+ / iOS 16+. Same Apple ID on both, Wi-Fi + Bluetooth on, phone locked and stationary on the mount. The iPhone appears as a normal camera, so YOLO still runs on the Mac.
   - CLI check: `yolo predict model=yolo26n.pt source=1 show=True save=False` ✅ (works; on my Mac the iPhone is camera **1**). 
   - The index can change (e.g. after plugging in another camera), so keep it in `setup.yaml` as `camera_index`, not hard-coded. `calibrate.py` can list the available indices and show a preview of each.
   - Turn off Center Stage / Portrait / Studio Light effects in the macOS Video Effects menu; they crop, blur, or re-light the frame and would break the fixed drop zone.
   - Check that the feed keeps running with the phone pointed straight down; if it drops, tilt slightly or fall back to option 2.
   - Keep the phone on a charger during long capture sessions.
2. **Streaming app (fallback).** If Continuity Camera misbehaves, an app like Camo, or one that streams the camera over Wi-Fi, shows up as a webcam or gives a stream URL that OpenCV can open. Nothing else in the pipeline changes.
3. **Run everything on the iPhone (later, Milestone 6b).** Open the browser build in Safari on the phone itself: camera, model, and overlay all on-device, no Mac. Safari only grants camera access on HTTPS, so host `web/` on HTTPS (e.g. GitHub Pages) instead of the local server.

A native iOS app with a Core ML export is also possible but is a separate Swift project; out of scope.

---

## Architecture

### Primary: a single fine-tuned YOLO26 detector + stability check

One fine-tuned YOLO model does both localization and categorization. YOLO26 is NMS-free (end-to-end), which also makes the browser port easier: no non-max suppression to rewrite in JavaScript.

**Start simple:** the model labels every frame live; the app only *acts* (bin banner, `on_decision`) once the same label has held for N frames in a row. On a still scene with my hand gone, that alone usually behaves like "use the label once my hand is out of frame." A **motion gate** is an *add-if-needed* upgrade (see Runtime logic).

```
Webcam frame ──► crop to drop zone
                     │
                     ▼
       [optional, add if needed] Motion gate: still for ~0.5 s?
                     │
                     ▼
        YOLO26 (fine-tuned) ──► detections (box, material class, conf)
                     │
                     ▼
        Confidence filter (conf ≥ 0.60) + one-item check
                     │
                     ▼
        Temporal stability (same class for N=3–5 frames)
                     │
                     ▼
        Material class ──► bin mapping (Recyclable/Compost/Garbage)
                     │
                     ▼
        UI overlay (+ later: trigger a bin light / motor)
```

The same pipeline exists twice: once in Python (`src/`), once in JavaScript (`web/`). The model file (`.onnx`), `bins.yaml` and `setup.yaml` (exported to JSON) are shared. Frame differencing, thresholding and contours are all available in OpenCV.js, so the motion gate (if added) and Option B's locator port directly.

**Class design:** train on **material/item classes** (for example `plastic_bottle`, `aluminum_can`, `glass_bottle`, `paper`, `cardboard`, `food_waste`, `paper_cup`, `chip_bag`, `styrofoam`, `other`), not directly on the 3 bins. Map classes to bins in a config file (`bins.yaml`). Reasons:
- Recycling rules differ by city, so changing one line of config beats retraining.
- Fine-grained classes are visually more coherent, which makes learning easier than lumping "Garbage" items together.
- It maps cleanly onto TACO's and RealWaste's category labels.

### Option B: background-subtraction crop + classifier (now cheap)

With a known, plain background, finding the item doesn't need a detector:
1. **Locate:** compare the current frame with the empty-surface reference (background subtraction / thresholding), take the largest contour in the zone, and crop it with some padding.
2. **Classify:** run a trash **classifier** on the crop. Candidates:
   - **MobileNetV3-Large / EfficientNet-B0**, fine-tuned in my own PyTorch training loop (best for learning; MobileNetV3 is very fast and well suited to the browser).
   - **YOLO26n-cls** via Ultralytics (fastest to train; good comparison point).

Why it's worth trying: classifiers only need one label per image (no boxes), and TrashNet / RealWaste are already single-object images. Weak spots: shadows and items close to the surface color confuse the crop, and two touching items merge into one blob.

Build the pipeline so either path can be swapped in without rewriting the rest (`locator` → `classifier` interface, mirrored in `web/`). **Decide at Milestone 5** by comparing both on the same held-out clips.

---

## Data

### Sources
| Source | What it gives | Notes |
|---|---|---|
| **TACO** | Real-world litter photos with COCO-format boxes/masks, about 60 categories | Main detection data. Convert to YOLO format and remap categories to our classes. Mostly litter on the ground, which is closer to the surface setup than handheld was, but backgrounds are messier. |
| **RealWaste** | ~4.7k landfill images, 9 material classes incl. **Food Organics** and **Vegetation** (CC BY 4.0) | Classification only. Best public source for the **compost** classes, which TACO and TrashNet cover poorly. Use for the Option B classifier, the learning side-quest, and pseudo-boxed detection data if compost is short. |
| **TrashNet** | About 2.5k single-object images (glass, paper, cardboard, plastic, metal, trash) | Classification only, plain backgrounds, **no compost class**. Good match for Option B; optional extra data. |
| **Own captures** | Items placed on *my* surface, under *my* camera and lighting, top-down at the fixed height | **Most important for real-world accuracy** (models trained only on clean data drop sharply on real-world images). Target 50–150 images per class, more for confusable classes. |
| Negatives | Empty surface, surface with only shadows, hand alone in the zone | No labels. Teaches the "no object" case and that hands and shadows aren't trash. |

### What the custom captures must cover
Trash rarely looks like a product photo. Shoot **top-down from the fixed mount** and include:
- **Crushed / dented** bottles and cans
- **Crumpled / torn** paper, folded cardboard
- **Many orientations:** rotated, upside down, on its side, label up and label down
- Items placed **at different spots in the zone**, including near the edges
- Dirty or used items (food-stained containers, half-eaten food)
- Transparent and white items (clear plastic, styrofoam) — the hardest against the surface
- Lighting variation within what the setup allows (lamp on/off, daytime/evening)
- *(If multi-item is ever supported)* two items touching or overlapping

### Labeling
- Tool: Label Studio, CVAT, or Roboflow (export in YOLO format).
- **Speed-up:** pre-label with a model (pretrained YOLO26 boxes, background-subtraction contours, or SAM 3 text prompts like "plastic bottle" on a GPU), then correct by hand. Correcting is much faster than drawing. On a plain background, contour-based boxes will often be nearly right already.
- One box per item, tight around the object (not its shadow).
- Split **by capture session**, not by random frame, so near-duplicate frames don't leak into val/test.
- Split 70 / 20 / 10 (train / val / test).

### Augmentation
Ultralytics built-ins, adjusted for a top-down camera:
- **Full 0–360° rotation** and **vertical + horizontal flips**: from above, an item can lie at any angle
- Mosaic, mixup, HSV jitter (brightness/contrast especially), modest scale changes (the camera height is fixed)
- Perspective/shear to imitate crumpling
- Shadow / uneven-lighting simulation and mild noise to match webcam conditions
- Light random erasing only (occlusion by fingers is no longer the main problem)

---

## Training

- Base model: `yolo26n.pt` (fastest, and the browser target) → try `yolo26s.pt` if accuracy is short; check it still meets the browser FPS goal.
- Image size 640, about 100 epochs with early stopping (`patience=20`). Also evaluate at 320–416 for the browser build. Cropping to the drop zone first may let a smaller input size work.
- Stage A: fine-tune on TACO (remapped) + RealWaste compost classes (pseudo-boxed).
- Stage B: continue fine-tuning on that data mixed with own top-down captures, weighting the custom set up.
- Track per-class mAP50, mAP50-95, and the **confusion matrix**. Bin-level errors (for example recyclable → garbage) matter more than within-bin mistakes (can ↔ bottle).
- **Export to ONNX** for both the Python app and the browser. (Ultralytics' TF.js export is deprecated; ONNX is the path for ONNX Runtime Web.) Try INT8 quantization later for speed.

---

## Runtime logic

### Why not just read the live label?
Watching the screen, I can. But for the app to act on its own (banner, LED, servo, logging) it needs a rule for *when* to take the label, because per-frame labels flicker (`bottle 0.62` → `cup 0.58` → nothing → `bottle 0.65`) and frames where my hand is leaving can get brief confident wrong labels. The stability check is that rule; at 30 FPS, N = 4 frames is ~0.13 s, so it doesn't feel like waiting.

### Version 1 (start here): stability only
Two states:

| State | Meaning | Moves to |
|---|---|---|
| **WATCHING** | Run the model every frame, fill the stability buffer; live labels shown | DECIDED when the same class wins N frames in a row |
| **DECIDED** | Show and hold the result; fire `on_decision(bin)` once | WATCHING after K frames (~0.5 s) of "No object" (item removed) |

### Version 2 (add only if needed): motion gate
Add this only if testing shows early or wrong decisions while my hand is still in the zone, e.g. the model confidently labels the item mid-placement, or the hand itself gets labeled.
- Compare each frame with the previous one inside the zone (grayscale, slight blur, absolute difference, threshold).
- "Still" means the changed-pixel fraction stays under a small threshold for a settle time (~0.3–0.5 s).
- Only fill the stability buffer while still; any motion clears it. A DECIDED result also resets on motion (item removed or adjusted).
- If Option B is used, re-capture the empty-surface reference automatically when the zone has been empty and still for a while, so slow lighting changes don't break it.

### Confidence threshold and "No Object"
- `CONF_THRESHOLD = 0.60`: ignore any detection below it.
- Only count detections whose box center is inside the drop zone.
- **One item at a time (prototype):** if more than one detection passes, show "One item at a time" instead of guessing. (Classifying each item separately is a later extension.)
- With no passing detection, the state is **"No object"**.

### Temporal stability
- Keep a rolling buffer of the last **N = 3–5** frame results (start at 4, tune). With the motion gate, only while still.
- Emit a decision only when the **same class** wins every frame in the buffer (or ≥N−1 of N, if strict matching is too jittery).
- Hold the decision until the item is removed (K frames of "No object", or motion if the gate is added), so it doesn't re-trigger over and over.
- Optional: smooth confidence with an EMA across frames.
- In the browser, buffer by **frames processed**, not wall-clock time, since FPS will be lower. (A motion settle time, if added, can still use wall-clock time.)

### Output
- **Python:** OpenCV window with the drop-zone outline, box, class name, bin label, confidence, current state, and a colored bin banner (🔵 Recyclable / 🟢 Compost / ⚫ Garbage).
- **Browser:** the same overlay drawn on a `<canvas>` over the `<video>` feed.
- Hook function `on_decision(bin)`, used later to drive a bin light / servo (Python: serial to an Arduino; browser: the Web Serial API in Chrome).

---

## Browser port (how the pieces fit)

| Piece | Python version | Browser version |
|---|---|---|
| Camera | `cv2.VideoCapture(camera_index)` (iPhone via Continuity Camera) | `getUserMedia` → `<video>`, frames via OpenCV.js (`cv.VideoCapture`). On the Mac, pick the iPhone with `deviceId`; on the iPhone itself, request the rear camera (`facingMode: "environment"`) |
| Zone crop (+ motion gate if added) | `motion.py`, `setup.yaml` | `motion.js`, `setup.json`, same OpenCV calls in OpenCV.js |
| Preprocessing | resize/letterbox, BGR→RGB, normalize | same steps in OpenCV.js — **must match Python exactly** |
| Inference | Ultralytics / ONNX Runtime | ONNX Runtime Web (WASM; WebGPU where available) |
| Stabilizer + bins | `stabilizer.py`, `bins.yaml` | `stabilizer.js`, `bins.json` (exported from yaml) |
| Overlay | `cv2.rectangle/putText` | canvas 2D drawing |

Notes:
- Serve `web/` from a local server (`python -m http.server`); webcam access needs `localhost` or HTTPS. To open it on the iPhone, it must be HTTPS (e.g. GitHub Pages).
- On the iPhone, the video element needs `playsinline` and `muted`, or Safari will try to go fullscreen / refuse to autoplay.
- Debug tip: run the same saved image through Python and the browser and compare the raw outputs. Most port bugs are preprocessing mismatches (color order, normalization, letterbox padding).
- The browser may pick a different camera resolution than Python; request the same resolution, or the zone coordinates won't line up.

---

## Proposed project structure

```
trashsorting/
├── plan.md
├── requirements.txt         # ultralytics, opencv-python, pyyaml, torch, torchvision
├── configs/
│   ├── data.yaml            # YOLO dataset config (paths, class names)
│   ├── bins.yaml            # class → bin mapping, thresholds (conf, N frames)
│   └── setup.yaml           # camera_index, camera resolution, drop-zone coords, (motion thresholds, settle time if added)
├── data/                    # (gitignored) raw + processed datasets, empty-surface reference
├── scripts/
│   ├── calibrate.py         # list/preview camera indices, mark the drop zone, save the empty-surface reference
│   ├── convert_taco.py      # COCO → YOLO, category remap
│   ├── prep_realwaste.py    # class remap; optional pseudo-boxes for compost
│   ├── prep_trashnet.py     # (optional) extra classifier data
│   ├── capture.py           # top-down capture tool for custom images
│   └── export_configs.py    # bins.yaml + setup.yaml → web/*.json
├── src/
│   ├── motion.py            # zone crop; (optional) frame differencing / settle detection
│   ├── detector.py          # YOLO26 wrapper (primary)
│   ├── locator.py           # Option B: background-subtraction crop
│   ├── classifier.py        # Option B: crop classifier
│   ├── stabilizer.py        # confidence filter + N-frame voting
│   ├── bins.py              # class → bin mapping
│   └── app.py               # webcam loop, state machine, overlay
├── classifier/              # learning side-quest: own PyTorch MobileNetV3 loop
│   └── train_classifier.py
├── web/
│   ├── index.html           # video + canvas
│   ├── main.js              # webcam loop, state machine, preprocessing, overlay
│   ├── motion.js            # port of motion.py
│   ├── stabilizer.js        # port of stabilizer.py
│   ├── bins.json
│   ├── setup.json
│   └── model.onnx
├── train.py
└── tests/
    ├── test_stabilizer.py   # voting/threshold logic (reuse cases for JS)
    └── test_motion.py       # (if motion gate added) state transitions on recorded frame sequences
```

---

## Milestones and timeline

Assumes about 5–8 hours a week. Adjust freely.

| # | Milestone | Done when… | Time |
|---|---|---|---|
| 0 | **Rules + setup:** write bin rules; environment; Ultralytics installed. ~~Pretrained YOLO26n runs on the iPhone feed via Continuity Camera (`source=2`)~~ ✅. **Mount the iPhone top-down**, pick the surface and lighting, mark the drop zone. Pretrained YOLO26n runs on the top-down feed with items lying in the zone (COCO "bottle", "cup", "banana"). | Boxes appear live on items lying on the surface. | Week 1 |
| 1 | **Baseline demo (Python):** calibration script (camera index + drop zone); confidence threshold + N-frame stabilizer + WATCHING/DECIDED states + bin overlay, using pretrained COCO classes mapped to bins. Write `test_stabilizer.py`. Note any early/wrong decisions while the hand is in frame; add the motion gate only if they happen. | Placing an item gives one stable decision after the hand leaves; removing it resets to "No object"; tests pass. | Weeks 1–2 |
| 2 | **Data prep:** download TACO + RealWaste (+ TrashNet optional), convert/remap, finalize class list and `bins.yaml`. | `data.yaml` loads; class counts checked. | Weeks 2–3 |
| 2b | *(Recommended side-quest)* **Own classifier:** fine-tune MobileNetV3 on RealWaste in my own PyTorch loop; compare with YOLO26n-cls. Teaches transfer learning, and becomes the Option B classifier. | Test accuracy + confusion matrix for both. | +1 week, parallel to 3 |
| 3 | **Custom capture:** build the capture tool; record crushed, crumpled, rotated, transparent/white items top-down, plus negatives (empty, shadows, hand only); pre-label from contours or a model, then correct. | 50–150 labeled images per class, split by session. | Weeks 3–5 |
| 4 | **Fine-tune:** Stage A then Stage B; read the confusion matrix; collect more of the worst classes. | Bin-level errors understood and reduced. | Weeks 5–6 |
| 5 | **Integrate, tune, evaluate (Python):** swap the fine-tuned model into the app; tune `CONF_THRESHOLD`, N, K (and motion thresholds, if added) on held-out clips; measure bin accuracy; build Option B (locator + classifier from 2b) and compare on the same clips; pick one. | ≥80% bin accuracy, ≥15 FPS, decision within ~1.5 s; Option A vs. B decided. | Weeks 6–7 |
| 6 | **Browser port:** export ONNX; build `web/` with OpenCV.js + ONNX Runtime Web; port stabilizer, overlay (and motion gate, if added); match preprocessing and camera resolution; test at 320/416/640. | Runs in Chrome with no backend, ≥10 FPS, agrees with Python on the test clips. | Weeks 7–9 |
| 6b | *(Optional)* **On-device iPhone:** host `web/` on HTTPS (e.g. GitHub Pages); open it in Safari on the iPhone; rear camera, `playsinline`; check FPS and accuracy on the phone. | Works on the iPhone with no Mac, ≥10 FPS. | After 6 |
| 7 | *(Optional)* **Multiple items:** classify each item in the zone separately instead of "one at a time". | Two separated items each get their own correct label. | Week 10+ |
| 8 | *(Optional)* **Hardware / polish:** `on_decision` → LEDs/servo (serial or Web Serial); INT8 quantization; phone-friendly page. | Whatever's fun. | Week 10+ |

**This week:** finish Milestone 0 — write the rules, mount the iPhone top-down, get pretrained YOLO26n boxes on items lying in the zone. (iPhone feed already works.)

---

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Domain gap (TACO outdoor litter ≠ my indoor surface) | Weight own top-down captures heavily in Stage B |
| Few compost examples in TACO | Add RealWaste Food Organics / Vegetation; capture real food scraps |
| Classifying while the hand is still in frame | N-frame stability first; add the motion gate if it still happens |
| Shadows or glare detected as objects / merged into crops | Even lighting, matte surface, shadow-only negatives, shadow augmentation; boxes labeled without shadows |
| Transparent or white items blend into the surface | Mid-gray/dark mat; extra captures of these items; check them specifically in the confusion matrix |
| iPhone feed drops or camera index changes | Phone on charger and locked; `camera_index` in `setup.yaml`; preview indices in `calibrate.py`; streaming app as fallback |
| macOS video effects alter the frame (Center Stage crop, Portrait blur) | Turn them off in the Video Effects menu before calibrating |
| Camera bumped or lighting changes | Marked mount position; re-run calibration; auto-refresh the empty-surface reference |
| Several items in the zone at once | "One item at a time" message for the prototype; multi-item is Milestone 7 |
| Ambiguous items (greasy pizza box, coffee cups, soft plastics) | Explicit classes plus local rules in `bins.yaml`; default to Garbage when unsure |
| Flicker / premature decisions | 0.60 threshold, N-frame voting, hold until the item is removed; motion gate if needed |
| Class imbalance | Oversample rare classes; collect more custom images for them |
| Browser too slow | YOLO26n, zone crop + smaller input size (320–416), WebGPU backend, INT8 quantization |
| Python and browser disagree | Compare raw outputs on the same saved image; fix preprocessing and resolution mismatches first |
| Labeling boxes takes forever | Pre-label from background-subtraction contours or a model, correct by hand; Option B needs no boxes at all |
