"""
Written with assistance of Claude.
goal:
Convert the TACO dataset (COCO JSON) into a YOLO detection dataset.

Usage (from the repo root):
    python scripts/convert_taco.py

What it does:
  1. Reads TACO's annotations.json and configs/taco_map.yaml (TACO category -> our class).
  2. For every image: applies the EXIF rotation (TACO's boxes are drawn on the
     upright image, but ~560 files are stored sideways), shrinks it so the
     longest side is <= --max-side, and saves it without EXIF.
  3. Converts each box from COCO pixels [x_min, y_min, w, h] to YOLO
     normalized "class x_center y_center width height".
  4. Splits images randomly into train/val and writes data.yaml.
  5. Draws boxes on a few random images into --check-dir so you can eyeball them.

Output layout:
    data/taco_yolo/
      data.yaml
      images/{train,val}/batch_1_000006.jpg ...
      labels/{train,val}/batch_1_000006.txt ...
"""

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--taco", default="data/raw/taco/TACO/data", help="folder containing annotations.json and batch_*/")
    p.add_argument("--map", default="configs/taco_map.yaml", help="class list + TACO category mapping")
    p.add_argument("--out", default="data/taco_yolo", help="output dataset folder")
    p.add_argument("--max-side", type=int, default=1280, help="resize so the longest side is at most this (0 = keep)")
    p.add_argument("--val", type=float, default=0.2, help="fraction of images for validation")
    p.add_argument("--seed", type=int, default=42, help="random seed for the split")
    p.add_argument("--check", type=int, default=12, help="number of preview images to draw")
    p.add_argument("--check-dir", default="data/taco_check", help="where preview images go")
    p.add_argument("--overwrite", action="store_true", help="delete --out first if it exists")
    p.add_argument("--workers", type=int, default=None, help="parallel processes (default: all cores)")
    return p.parse_args()


def coco_to_yolo(bbox, img_w, img_h):
    """COCO [x_min, y_min, w, h] in pixels -> YOLO (xc, yc, w, h) in 0..1, clipped to the image.

    Returns None for boxes that end up (almost) empty after clipping.
    """
    x, y, w, h = bbox
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(img_w), x + w), min(float(img_h), y + h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return ((x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h)


def process_image(job):
    """Rotate upright, resize, save the image, and write its label file. Runs in a worker process."""
    src, dst_img, dst_lbl, ann_size, lines = job
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)  # TACO boxes match the EXIF-rotated (upright) image
        if im.size != tuple(ann_size):
            return f"size mismatch {src}: image {im.size} vs annotation {tuple(ann_size)}"
        im = im.convert("RGB")
        if MAX_SIDE and max(im.size) > MAX_SIDE:
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)  # normalized labels are unaffected
        im.save(dst_img, quality=92)  # saved without EXIF, so nothing can rotate it again
    Path(dst_lbl).write_text("".join(lines))  # empty file = image with no objects (background)
    return None


def draw_preview(img_path, lbl_path, names, out_path):
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        lw = max(2, W // 300)
        for line in Path(lbl_path).read_text().splitlines():
            c, xc, yc, w, h = line.split()
            xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
            box = [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]
            d.rectangle(box, outline=(255, 40, 40), width=lw)
            d.text((box[0] + lw, box[1] + lw), names[int(c)], fill=(255, 255, 0))
        im.save(out_path, quality=85)


def main():
    args = parse_args()
    global MAX_SIDE
    MAX_SIDE = args.max_side

    taco, out = Path(args.taco), Path(args.out)
    cfg = yaml.safe_load(Path(args.map).read_text())
    names = cfg["classes"]
    class_id = {n: i for i, n in enumerate(names)}

    coco = json.loads((taco / "annotations.json").read_text())
    taco_names = {c["id"]: c["name"] for c in coco["categories"]}

    # TACO category id -> our class id (or None = drop). Fail loudly on typos.
    cat_to_cls = {}
    for cid, tname in taco_names.items():
        target = cfg["map"].get(tname, "drop")
        if target != "drop" and target not in class_id:
            raise SystemExit(f"taco_map.yaml maps '{tname}' to unknown class '{target}'")
        cat_to_cls[cid] = None if target == "drop" else class_id[target]
    unknown = set(cfg["map"]) - set(taco_names.values())
    if unknown:
        raise SystemExit(f"taco_map.yaml has names that are not TACO categories: {sorted(unknown)}")

    # Group YOLO label lines per image.
    lines_per_image = defaultdict(list)
    sizes = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    dropped, degenerate = Counter(), 0
    for a in coco["annotations"]:
        cls = cat_to_cls[a["category_id"]]
        if cls is None:
            dropped[taco_names[a["category_id"]]] += 1
            continue
        box = coco_to_yolo(a["bbox"], *sizes[a["image_id"]])
        if box is None:
            degenerate += 1
            continue
        lines_per_image[a["image_id"]].append(f"{cls} " + " ".join(f"{v:.6f}" for v in box) + "\n")

    # Random train/val split by image (each TACO photo is a different scene).
    images = sorted(coco["images"], key=lambda im: im["id"])
    random.Random(args.seed).shuffle(images)
    n_val = round(len(images) * args.val)
    split_of = {im["id"]: ("val" if i < n_val else "train") for i, im in enumerate(images)}

    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} already exists; pass --overwrite to rebuild it")
        shutil.rmtree(out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    jobs = []
    for im in images:
        stem = im["file_name"].replace("/", "_").rsplit(".", 1)[0]  # batch_1/000006.jpg -> batch_1_000006
        s = split_of[im["id"]]
        jobs.append((
            str(taco / im["file_name"]),
            str(out / "images" / s / f"{stem}.jpg"),
            str(out / "labels" / s / f"{stem}.txt"),
            sizes[im["id"]],
            lines_per_image.get(im["id"], []),
        ))

    print(f"Converting {len(jobs)} images (max side {MAX_SIDE or 'original'}) ...")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(MAX_SIDE,)) as ex:
        errors = [e for e in ex.map(process_image, jobs, chunksize=8) if e]
    if errors:
        print(f"\n{len(errors)} images had problems:")
        print("\n".join(errors[:20]))

    # data.yaml WITHOUT a `path:` key: Ultralytics then uses the yaml's own folder,
    # so the dataset folder can be zipped and moved (e.g. to Colab) as-is.
    (out / "data.yaml").write_text(
        "# Generated by scripts/convert_taco.py. Class order comes from configs/taco_map.yaml.\n"
        + yaml.safe_dump({"train": "images/train", "val": "images/val",
                          "names": {i: n for i, n in enumerate(names)}}, sort_keys=False)
    )

    # Report.
    counts = {s: Counter() for s in ("train", "val")}
    empty = Counter()
    for im in images:
        lines = lines_per_image.get(im["id"], [])
        if not lines:
            empty[split_of[im["id"]]] += 1
        for line in lines:
            counts[split_of[im["id"]]][int(line.split()[0])] += 1
    print(f"\n{'id':>3}  {'class':<18}{'train':>7}{'val':>7}")
    for i, n in enumerate(names):
        print(f"{i:>3}  {n:<18}{counts['train'][i]:>7}{counts['val'][i]:>7}")
    print(f"     {'TOTAL boxes':<18}{sum(counts['train'].values()):>7}{sum(counts['val'].values()):>7}")
    print(f"     {'images':<18}{len(images) - n_val:>7}{n_val:>7}")
    print(f"     {'  with no boxes':<18}{empty['train']:>7}{empty['val']:>7}")
    print(f"\nDropped boxes: {dict(dropped)}; degenerate boxes skipped: {degenerate}")

    # Previews to check by eye.
    if args.check:
        chk = Path(args.check_dir)
        shutil.rmtree(chk, ignore_errors=True)
        chk.mkdir(parents=True)
        labeled = [j for j in jobs if j[4]]
        for j in random.Random(args.seed + 1).sample(labeled, min(args.check, len(labeled))):
            draw_preview(j[1], j[2], names, chk / Path(j[1]).name)
        print(f"Preview images with boxes: {chk}/")
    print(f"Dataset ready: {out / 'data.yaml'}")


MAX_SIDE = 0


def _init_worker(max_side):
    global MAX_SIDE
    MAX_SIDE = max_side


if __name__ == "__main__":
    main()
