# Trash Sorting Prototype — Plan

## Goal

A rudimentary real-time prototype: hold an object up to the webcam, the system finds the object in your hand, and labels it **Recyclable**, **Compost**, or **Garbage**. Detection runs on **YOLO26** (Ultralytics).

## Success criteria (prototype)

- Runs live on a laptop webcam at ≥15 FPS (YOLO26n/s on CPU or Apple Silicon MPS).
- Shows a bounding box, the item's class, its bin (color-coded), and confidence.
- Shows **"No object"** when nothing passes the confidence and stability checks.
- Reaches ≥80% correct bin calls on a small held-out set of real webcam clips of items in a hand.

---

## Architecture

### Primary: a single fine-tuned YOLO26 detector

Following the tip, one fine-tuned YOLO model does both localization and categorization. This is the default path because it is simpler, faster, and usually accurate enough.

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

**Class design:** train on **material/item classes** (for example `plastic_bottle`, `aluminum_can`, `glass_bottle`, `paper`, `cardboard`, `food_waste`, `paper_cup`, `chip_bag`, `styrofoam`, `other`), not directly on the 3 bins. Map classes to bins in a config file (`bins.yaml`). Reasons:
- Recycling rules differ by city, so changing one line of config beats retraining.
- Fine-grained classes are visually more coherent, which makes learning easier than lumping "Garbage" items together.
- It maps cleanly onto TACO's category labels.

### Optional: two-stage "Detect-then-Classify"

Use this only if messy backgrounds hurt accuracy in testing:
1. Stage 1: a generic detector (pretrained YOLO26 using COCO `person`/hand-held objects, or a 1-class "held item" fine-tune) crops the item out of the hand.
2. Stage 2: a trash classifier (YOLO26-cls) runs on the tight crop.

Build the pipeline so the classifier stage can be added without rewriting the rest (`detector.py` → `classifier.py` interface).

---

## Data

### Sources
| Source | What it gives | Notes |
|---|---|---|
| **TACO** | Real-world litter photos with COCO-format boxes/masks, about 60 categories | Main detection data. Convert to YOLO format and remap categories to our classes. |
| **TrashNet** | About 2.5k single-object images (glass, paper, cardboard, plastic, metal, trash) | Classification only, on plain backgrounds. Auto-generate boxes (object fills most of the frame / pseudo-label with a generic detector, then check by hand). Good for the optional stage-2 classifier. |
| **Own webcam captures** | Items held in *my* hand, *my* lighting, *my* background | **Most important for real-world accuracy.** Target 50–150 images per class. |
| Background / hand-only frames | Empty hand, empty frame | Negative examples (no labels) to teach the "no object" case. |

### Focus on deformable and occluded objects (tip)
Trash rarely looks like a product photo. The custom capture set must cover:
- **Crushed / dented** bottles and cans
- **Crumpled / torn** paper, folded cardboard
- **Partial occlusion by fingers**: grip items from different sides and cover 10–40% of the object
- Dirty or used items (food-stained containers, half-eaten food)
- Labels facing toward and away from the camera, plus different distances and angles
- Different lighting (daylight, lamp, dim) and backgrounds

### Labeling
- Tool: Label Studio, CVAT, or Roboflow (export in YOLO format).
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

- Base model: `yolo26n.pt` (fastest) → move to `yolo26s.pt` if accuracy is short of target.
- Image size 640, about 100 epochs with early stopping (`patience=20`).
- Stage A: fine-tune on TACO (remapped) + TrashNet (pseudo-boxed).
- Stage B: continue fine-tuning on that data mixed with own webcam captures, weighting the webcam set up.
- Track per-class mAP50, mAP50-95, and the **confusion matrix**. Bin-level errors (for example recyclable → garbage) matter more than within-bin mistakes (can ↔ bottle).
- Export to ONNX / CoreML for faster local inference if needed.

---

## Runtime logic

### Confidence threshold and "No Object" (tip)
- `CONF_THRESHOLD = 0.60`: ignore any detection below it.
- If several detections pass, take the highest-confidence one (or the largest box nearest the center, since the item is held up to the camera).
- With no passing detection, the state is **"No object"**.

### Temporal stability (tip)
- Keep a rolling buffer of the last **N = 3–5** frame results (start at 4, tune).
- Emit a decision only when the **same class** wins every frame in the buffer (or ≥N−1 of N, if strict matching is too jittery).
- After a decision, hold it until the item leaves the frame (K frames of "No object") so it doesn't re-trigger over and over.
- Prevents flickering guesses while the item is entering the frame.
- Optional: smooth confidence with an EMA across frames.

### Output
- OpenCV window: box, class name, bin label, confidence, and a colored bin banner (🔵 Recyclable / 🟢 Compost / ⚫ Garbage).
- Hook function `on_decision(bin)`, used later to drive a bin light / servo (for example over serial to an Arduino).

---

## Proposed project structure

```
trashsorting/
├── plan.md
├── requirements.txt         # ultralytics, opencv-python, pyyaml
├── configs/
│   ├── data.yaml            # YOLO dataset config (paths, class names)
│   └── bins.yaml            # class → bin mapping, thresholds (conf, N frames)
├── data/                    # (gitignored) raw + processed datasets
├── scripts/
│   ├── convert_taco.py      # COCO → YOLO, category remap
│   ├── prep_trashnet.py     # pseudo-box generation
│   └── capture_webcam.py    # quick capture tool for custom images
├── src/
│   ├── detector.py          # YOLO26 wrapper
│   ├── classifier.py        # optional stage-2 classifier
│   ├── stabilizer.py        # confidence filter + N-frame voting
│   ├── bins.py              # class → bin mapping
│   └── app.py               # webcam loop + overlay
├── train.py
└── tests/
    └── test_stabilizer.py   # unit tests for voting/threshold logic
```

---

## Milestones

1. **Setup**: environment, install Ultralytics, confirm YOLO26 pretrained model runs on the webcam (COCO classes, e.g. "bottle", "cup").
2. **Baseline demo**: webcam app with confidence threshold and N-frame stabilizer, using pretrained COCO classes mapped to bins (rough, but proves the pipeline end to end).
3. **Data prep**: download TACO + TrashNet, convert/remap, write `bins.yaml`.
4. **Custom capture**: record and label webcam images with crushed, crumpled, and finger-occluded items, plus negatives.
5. **Fine-tune**: Stage A then Stage B training, then look at the confusion matrix.
6. **Integrate and tune**: swap the fine-tuned model into the app, tune `CONF_THRESHOLD` and N on held-out clips.
7. **Evaluate**: bin accuracy on the held-out webcam test set; list failure cases.
8. **(Optional) Two-stage**: add a crop + classifier if backgrounds/hands still cause errors.
9. **(Optional) Hardware**: connect `on_decision` to LEDs/servo.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Domain gap (TACO outdoor litter ≠ hand-held indoor webcam) | Weight own webcam captures heavily in Stage B |
| Hand detected as the object | Tight labels excluding the hand; hand-only negative frames |
| Ambiguous items (greasy pizza box, coffee cups, soft plastics) | Explicit classes plus local rules in `bins.yaml`; default to Garbage when unsure |
| Flicker / premature decisions | 0.60 threshold, N-frame voting, hold-until-removed |
| Class imbalance | Oversample rare classes; collect more custom images for them |
