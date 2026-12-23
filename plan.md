# Trash Sorting Prototype — Plan

## Goal

A rudimentary real-time prototype: hold an object up to the webcam, the system finds the object in your hand, and labels it **Recyclable**, **Compost**, or **Garbage**. Detection runs on **YOLO26** (Ultralytics). It is built and tuned first as a **Python + OpenCV** app, then ported to run **entirely in the browser** (OpenCV.js + ONNX Runtime Web, no server).

This is a learning project: I write the code myself; this plan says what to build and in what order, not how.

## Success criteria (prototype)

- **Python app:** runs live on a laptop webcam at ≥15 FPS (YOLO26n/s on CPU or Apple Silicon MPS).
- **Browser app:** runs in Chrome with no backend at ≥10 FPS (YOLO26n, reduced input size if needed).
- Shows a bounding box, the item's class, its bin (color-coded), and confidence.
- Shows **"No object"** when nothing passes the confidence and stability checks.
- Reaches ≥80% correct bin calls on a small held-out set of real webcam clips of items in a hand — in **both** the Python and browser versions (they should agree).

---

## Step zero: write the rules

Before any code, write down my local rules for the three bins in `configs/bins.yaml` (as comments first, mapping later). Decide the edge cases up front:
- Greasy pizza box, coffee cup (paper vs. lined), "compostable" plastic cups
- Soft plastics / film, chip bags, styrofoam
- Dirty containers (rinse required?)

**Rule of thumb:** when unsure, the app says Garbage (avoids contaminating recycling).

---

## Architecture

### Primary: a single fine-tuned YOLO26 detector

One fine-tuned YOLO model does both localization and categorization. This is the default path because it is simpler, faster, and usually accurate enough. YOLO26 is NMS-free (end-to-end), which also makes the browser port easier — no non-max suppression to rewrite in JavaScript.

```
Webcam frame ──► YOLO26 (fine-tuned) ──► detections (box, material class, conf)
                                              │
                                              ▼
                              Confidence filter (conf ≥ 0.60)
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

The same pipeline exists twice: once in Python (`src/`), once in JavaScript (`web/`). The model file (`.onnx`) and `bins.yaml` (exported to JSON) are shared.

**Class design:** train on **material/item classes** (for example `plastic_bottle`, `aluminum_can`, `glass_bottle`, `paper`, `cardboard`, `food_waste`, `paper_cup`, `chip_bag`, `styrofoam`, `other`), not directly on the 3 bins. Map classes to bins in a config file (`bins.yaml`). Reasons:
- Recycling rules differ by city, so changing one line of config beats retraining.
- Fine-grained classes are visually more coherent, which makes learning easier than lumping "Garbage" items together.
- It maps cleanly onto TACO's and RealWaste's category labels.

### Optional: two-stage "Detect-then-Classify"

Use this only if messy backgrounds hurt accuracy in testing:
1. Stage 1: a generic detector (pretrained YOLO26, or a 1-class "held item" fine-tune) crops the item out of the hand.
2. Stage 2: a trash **classifier** runs on the tight crop. Candidates:
   - **MobileNetV3-Large / EfficientNet-B0**, fine-tuned in my own PyTorch training loop (best for learning; MobileNetV3 is very fast and well suited to the browser).
   - **YOLO26n-cls** via Ultralytics (fastest to train; good comparison point).

Build the pipeline so the classifier stage can be added without rewriting the rest (`detector.py` → `classifier.py` interface, mirrored in `web/`).

---

## Data

### Sources
| Source | What it gives | Notes |
|---|---|---|
| **TACO** | Real-world litter photos with COCO-format boxes/masks, about 60 categories | Main detection data. Convert to YOLO format and remap categories to our classes. Outdoor litter, so the domain gap is large. |
| **RealWaste** | ~4.7k landfill images, 9 material classes incl. **Food Organics** and **Vegetation** (CC BY 4.0) | Classification only. Best public source for the **compost** classes, which TACO and TrashNet cover poorly. Use for the stage-2 classifier, the learning side-quest, and pseudo-boxed detection data if compost is short. |
| **TrashNet** | About 2.5k single-object images (glass, paper, cardboard, plastic, metal, trash) | Classification only, plain backgrounds, **no compost class**. Lower priority — optional extra classifier data. |
| **Own webcam captures** | Items held in *my* hand, *my* lighting, *my* background | **Most important for real-world accuracy** (models trained only on clean data drop sharply on real-world images). Target 50–150 images per class, more for confusable classes. |
| Background / hand-only frames | Empty hand, empty frame | Negative examples (no labels) to teach the "no object" case. |

### Focus on deformable and occluded objects
Trash rarely looks like a product photo. The custom capture set must cover:
- **Crushed / dented** bottles and cans
- **Crumpled / torn** paper, folded cardboard
- **Partial occlusion by fingers**: grip items from different sides and cover 10–40% of the object
- Dirty or used items (food-stained containers, half-eaten food)
- Labels facing toward and away from the camera, plus different distances and angles
- Different lighting (daylight, lamp, dim) and backgrounds

### Labeling
- Tool: Label Studio, CVAT, or Roboflow (export in YOLO format).
- **Speed-up:** pre-label with a model (pretrained YOLO26 boxes, or SAM 3 text prompts like "plastic bottle" on a GPU), then correct by hand. Correcting is much faster than drawing.
- One box per item, tight around the visible object (not the hand).
- Split **by capture session**, not by random frame, so near-duplicate frames don't leak into val/test.
- Split 70 / 20 / 10 (train / val / test).

### Augmentation
Ultralytics built-ins plus extras aimed at the deformable/occlusion problem:
- Mosaic, mixup, HSV jitter, scale, rotation, flips (default pipeline)
- **Random erasing / cutout** to simulate finger occlusion
- Perspective/shear to imitate crumpling
- Motion blur and low-light noise to match webcam conditions

---

## Training

- Base model: `yolo26n.pt` (fastest, and the browser target) → try `yolo26s.pt` if accuracy is short; check it still meets the browser FPS goal.
- Image size 640, about 100 epochs with early stopping (`patience=20`). Also evaluate at 320–416 for the browser build.
- Stage A: fine-tune on TACO (remapped) + RealWaste compost classes (pseudo-boxed).
- Stage B: continue fine-tuning on that data mixed with own webcam captures, weighting the webcam set up.
- Track per-class mAP50, mAP50-95, and the **confusion matrix**. Bin-level errors (for example recyclable → garbage) matter more than within-bin mistakes (can ↔ bottle).
- **Export to ONNX** for both the Python app and the browser. (Ultralytics' TF.js export is deprecated; ONNX is the path for ONNX Runtime Web.) Try INT8 quantization later for speed.

---

## Runtime logic

### Confidence threshold and "No Object"
- `CONF_THRESHOLD = 0.60`: ignore any detection below it.
- If several detections pass, take the highest-confidence one (or the largest box nearest the center, since the item is held up to the camera).
- With no passing detection, the state is **"No object"**.

### Temporal stability
- Keep a rolling buffer of the last **N = 3–5** frame results (start at 4, tune).
- Emit a decision only when the **same class** wins every frame in the buffer (or ≥N−1 of N, if strict matching is too jittery).
- After a decision, hold it until the item leaves the frame (K frames of "No object") so it doesn't re-trigger over and over.
- Prevents flickering guesses while the item is entering the frame.
- Optional: smooth confidence with an EMA across frames.
- In the browser, buffer by **frames processed**, not wall-clock time, since FPS will be lower.

### Output
- **Python:** OpenCV window with box, class name, bin label, confidence, and a colored bin banner (🔵 Recyclable / 🟢 Compost / ⚫ Garbage).
- **Browser:** the same overlay drawn on a `<canvas>` over the `<video>` feed.
- Hook function `on_decision(bin)`, used later to drive a bin light / servo (Python: serial to an Arduino; browser: the Web Serial API in Chrome).

---

## Browser port (how the pieces fit)

| Piece | Python version | Browser version |
|---|---|---|
| Camera | `cv2.VideoCapture` | `getUserMedia` → `<video>`, frames via OpenCV.js (`cv.VideoCapture`) |
| Preprocessing | resize/letterbox, BGR→RGB, normalize | same steps in OpenCV.js — **must match Python exactly** |
| Inference | Ultralytics / ONNX Runtime | ONNX Runtime Web (WASM; WebGPU where available) |
| Stabilizer + bins | `stabilizer.py`, `bins.yaml` | `stabilizer.js`, `bins.json` (exported from yaml) |
| Overlay | `cv2.rectangle/putText` | canvas 2D drawing |

Notes:
- Serve `web/` from a local server (`python -m http.server`); webcam access needs `localhost` or HTTPS.
- Debug tip: run the same saved image through Python and the browser and compare the raw outputs. Most port bugs are preprocessing mismatches (color order, normalization, letterbox padding).

---

## Proposed project structure

```
trashsorting/
├── plan.md
├── requirements.txt         # ultralytics, opencv-python, pyyaml, torch, torchvision
├── configs/
│   ├── data.yaml            # YOLO dataset config (paths, class names)
│   └── bins.yaml            # class → bin mapping, thresholds (conf, N frames)
├── data/                    # (gitignored) raw + processed datasets
├── scripts/
│   ├── convert_taco.py      # COCO → YOLO, category remap
│   ├── prep_realwaste.py    # class remap; optional pseudo-boxes for compost
│   ├── prep_trashnet.py     # (optional) extra classifier data
│   ├── capture_webcam.py    # quick capture tool for custom images
│   └── export_bins_json.py  # bins.yaml → web/bins.json
├── src/
│   ├── detector.py          # YOLO26 wrapper
│   ├── classifier.py        # optional stage-2 classifier
│   ├── stabilizer.py        # confidence filter + N-frame voting
│   ├── bins.py              # class → bin mapping
│   └── app.py               # webcam loop + overlay
├── classifier/              # learning side-quest: own PyTorch MobileNetV3 loop
│   └── train_classifier.py
├── web/
│   ├── index.html           # video + canvas
│   ├── main.js              # webcam loop, preprocessing, overlay
│   ├── stabilizer.js        # port of stabilizer.py
│   ├── bins.json
│   └── model.onnx
├── train.py
└── tests/
    └── test_stabilizer.py   # unit tests for voting/threshold logic (reuse cases for JS)
```

---

## Milestones and timeline

Assumes about 5–8 hours a week. Adjust freely.

| # | Milestone | Done when… | Time |
|---|---|---|---|
| 0 | **Rules + setup:** write bin rules; environment; Ultralytics installed; pretrained YOLO26n runs on the webcam (COCO "bottle", "cup"). | Boxes appear live on the webcam. | Week 1 |
| 1 | **Baseline demo (Python):** confidence threshold + N-frame stabilizer + bin overlay, using pretrained COCO classes mapped to bins. Write `test_stabilizer.py`. | Rough but working end-to-end demo; tests pass. | Weeks 1–2 |
| 2 | **Data prep:** download TACO + RealWaste (+ TrashNet optional), convert/remap, finalize class list and `bins.yaml`. | `data.yaml` loads; class counts checked. | Weeks 2–3 |
| 2b | *(Recommended side-quest)* **Own classifier:** fine-tune MobileNetV3 on RealWaste in my own PyTorch loop; compare with YOLO26n-cls. Teaches transfer learning, and becomes the stage-2 classifier if needed. | Test accuracy + confusion matrix for both. | +1 week, parallel to 3 |
| 3 | **Custom capture:** build the capture tool; record crushed, crumpled, finger-occluded items plus negatives; pre-label, then correct. | 50–150 labeled images per class, split by session. | Weeks 3–5 |
| 4 | **Fine-tune:** Stage A then Stage B; read the confusion matrix; collect more of the worst classes. | Bin-level errors understood and reduced. | Weeks 5–6 |
| 5 | **Integrate, tune, evaluate (Python):** swap the fine-tuned model into the app; tune `CONF_THRESHOLD` and N on held-out clips; measure bin accuracy; list failure cases. | ≥80% bin accuracy, ≥15 FPS. | Weeks 6–7 |
| 6 | **Browser port:** export ONNX; build `web/` with OpenCV.js + ONNX Runtime Web; port stabilizer and overlay; match preprocessing; test at 320/416/640. | Runs in Chrome with no backend, ≥10 FPS, agrees with Python on the test clips. | Weeks 7–9 |
| 7 | *(Optional)* **Two-stage:** add crop + classifier if backgrounds/hands still cause errors. | Accuracy improves on the failure cases. | Week 10+ |
| 8 | *(Optional)* **Hardware / polish:** `on_decision` → LEDs/servo (serial or Web Serial); INT8 quantization; phone-friendly page. | Whatever's fun. | Week 10+ |

**This week:** finish Milestone 0 — write the rules, get pretrained YOLO26n boxes on the webcam.

---

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Domain gap (TACO outdoor litter ≠ hand-held indoor webcam) | Weight own webcam captures heavily in Stage B |
| Few compost examples in TACO | Add RealWaste Food Organics / Vegetation; capture real food scraps |
| Hand detected as the object | Tight labels excluding the hand; hand-only negative frames |
| Ambiguous items (greasy pizza box, coffee cups, soft plastics) | Explicit classes plus local rules in `bins.yaml`; default to Garbage when unsure |
| Flicker / premature decisions | 0.60 threshold, N-frame voting, hold-until-removed |
| Class imbalance | Oversample rare classes; collect more custom images for them |
| Browser too slow | YOLO26n, smaller input size (320–416), WebGPU backend, INT8 quantization |
| Python and browser disagree | Compare raw outputs on the same saved image; fix preprocessing mismatches first |
| Labeling boxes takes forever | Pre-label with a model, correct by hand; fall back to the classifier route for some classes |