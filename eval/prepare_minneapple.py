"""Convert MinneApple (detection part) to COCO and create a fixed train/val/test split.

MinneApple `detection.tar.gz` contains
    train/images/*.png  + train/masks/*.png   (670 images with instance masks)
    test/images/*.png                          (331 images; their labels are published separately
                                               in test_data.zip, which we do NOT use for annotation)
Each mask PNG stores one integer id per apple (0 = background).

Outputs (in --out):
    train.json / val.json / test.json   COCO ground truth (RLE masks), split with a fixed seed
    unlabeled_test_images.txt           the 331 official test images (no labels in detection.tar.gz) -
                                        annotate these from scratch in DenseLabel for the exported
                                        dataset (submission item 4)
    split_summary.json                  counts per split

Ground-truth labels are only used for training and evaluation, never exported as our own work.

Split strategies
  --split image   (old default) random per image. LEAKY for MinneApple: training images are every
                  5th frame of 10 videos, so neighbouring near-identical frames land in train AND test
                  (measured: 77/100 test images have a training near-duplicate, see docs).
  --split group   whole videos (file-name prefix before the frame number) go to exactly one split.
                  The assignment is chosen by a fixed rule BEFORE looking at any results: among 20,000
                  seeded random assignments, take the one whose val/test image counts are closest to
                  --val/--test, tie-broken by how close the apples-per-image of val/test is to the
                  overall average. Writes split_manifest.json (video -> split).

Usage:
    python eval/prepare_minneapple.py --src data/raw/minneapple/detection --out data/minneapple
"""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from common import SEED, geo, save_json

IMG_EXT = {".png", ".jpg", ".jpeg"}


def find_dir(root: Path, *parts: str) -> Path:
    direct = root.joinpath(*parts)
    if direct.is_dir():
        return direct
    hits = [p for p in root.rglob(parts[-1]) if p.is_dir() and p.parent.name == parts[0]]
    if not hits:
        raise SystemExit(f"Could not find {'/'.join(parts)} under {root}")
    return hits[0]


def instances_from_mask(mask_path: Path, min_area: int) -> list[np.ndarray]:
    m = np.array(Image.open(mask_path))
    if m.ndim == 3:
        m = m[..., 0]
    ids = [v for v in np.unique(m) if v != 0]
    if len(ids) == 1 and ids[0] == 255:  # binary mask -> split into connected components
        n, cc = cv2.connectedComponents((m > 0).astype(np.uint8))
        inst = [cc == i for i in range(1, n)]
    else:
        inst = [m == v for v in ids]
    return [x for x in inst if x.sum() >= min_area]


def video_of(path: Path) -> str:
    """Video id = file name without the trailing frame number (20150919_174151_image105.png ->
    20150919_174151_image)."""
    m = re.match(r"^(.*?)(\d+)$", path.stem)
    return m.group(1) if m else path.stem


def count_instances(mask_path: Path, min_area: int) -> int:
    return len(instances_from_mask(mask_path, min_area))


def group_report(paths, expect_videos: int | None = None) -> dict:
    """Video groups found in the REAL file names, with a plausibility check. Frames of one video
    share the file name up to the trailing frame number. The check fails when the naming pattern
    does not produce video groups (e.g. every image its own group, or everything one group)."""
    groups: dict[str, int] = {}
    for p in paths:
        groups[video_of(Path(p))] = groups.get(video_of(Path(p)), 0) + 1
    sizes = sorted(groups.values())
    n_img, n_vid = len(paths), len(groups)
    problems = []
    if n_vid < 3:
        problems.append(f"only {n_vid} video group(s) - cannot make train/val/test")
    if sizes and sizes[len(sizes) // 2] < 2:
        problems.append("median video has fewer than 2 frames - file names probably do not encode the video")
    if n_vid > n_img / 2:
        problems.append(f"{n_vid} groups for {n_img} images - grouping looks like one group per image")
    if expect_videos is not None and n_vid != expect_videos:
        problems.append(f"found {n_vid} videos, expected {expect_videos}")
    print(f"video groups in the real file names: {n_vid} videos, {n_img} images "
          f"(frames per video: min {sizes[0] if sizes else 0}, median {sizes[len(sizes) // 2] if sizes else 0}, max {sizes[-1] if sizes else 0})")
    for g in sorted(groups):
        print(f"  {g}: {groups[g]} images")
    for pr in problems:
        print("PROBLEM:", pr)
    return {"n_videos": n_vid, "n_images": n_img, "images_per_video": dict(sorted(groups.items())), "problems": problems}


def group_assignment(pairs, n_val: int, n_test: int, min_area: int, seed: int, tries: int = 20000):
    """Assign whole videos to train/val/test (see module docstring for the rule)."""
    groups: dict[str, list] = {}
    for p, m in pairs:
        groups.setdefault(video_of(p), []).append((p, m))
    names = sorted(groups)
    if len(names) < 3:
        raise SystemExit(f"Need at least 3 videos for a group split, found {len(names)}")
    imgs = {g: len(groups[g]) for g in names}
    apples = {g: sum(count_instances(m, min_area) for _, m in groups[g]) for g in names}
    density = sum(apples.values()) / sum(imgs.values())
    rng = random.Random(seed)
    best, best_key = None, None
    for _ in range(tries):
        order = names[:]
        rng.shuffle(order)
        k_test = rng.randint(1, max(1, len(order) // 3))
        k_val = rng.randint(1, max(1, len(order) // 3))
        test_g, val_g, train_g = order[:k_test], order[k_test:k_test + k_val], order[k_test + k_val:]
        if not train_g:
            continue
        n_te, n_va = sum(imgs[g] for g in test_g), sum(imgs[g] for g in val_g)
        dens = lambda gs: sum(apples[g] for g in gs) / max(sum(imgs[g] for g in gs), 1)  # noqa: E731
        key = (abs(n_te - n_test) + abs(n_va - n_val), round(abs(dens(test_g) - density) + abs(dens(val_g) - density), 3))
        if best_key is None or key < best_key:
            best_key, best = key, (sorted(train_g), sorted(val_g), sorted(test_g))
    train_g, val_g, test_g = best
    manifest = {g: s for s, gs in (("train", train_g), ("val", val_g), ("test", test_g)) for g in gs}
    split = {s: [x for g in gs for x in groups[g]] for s, gs in (("train", train_g), ("val", val_g), ("test", test_g))}
    info = {"videos": {g: {"split": manifest[g], "images": imgs[g], "apples": apples[g]} for g in names},
            "selection_key": {"size_deviation": best_key[0], "density_deviation": best_key[1]}, "tries": tries}
    return split["train"], split["val"], split["test"], info


def to_coco(items: list[tuple[Path, Path]], image_root: Path, min_area: int) -> dict:
    images, anns = [], []
    ann_id = 1
    for img_id, (img_path, mask_path) in enumerate(items, start=1):
        w, h = Image.open(img_path).size
        images.append({"id": img_id, "file_name": str(img_path.relative_to(image_root)), "width": w, "height": h})
        for m in instances_from_mask(mask_path, min_area):
            rle = geo.mask_to_rle(m)
            anns.append({
                "id": ann_id, "image_id": img_id, "category_id": 1, "segmentation": rle,
                "area": float(m.sum()), "bbox": geo.mask_bbox(m), "iscrowd": 0,
            })
            ann_id += 1
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "apple"}]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder that contains train/ and test/ of MinneApple detection")
    ap.add_argument("--out", default="data/minneapple")
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--min-area", type=int, default=4, help="drop annotation noise smaller than this (pixels)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--split", choices=["image", "group"], default="image",
                    help="image = random per image (leaky for video frames); group = whole videos per split")
    ap.add_argument("--report-groups", action="store_true",
                    help="only print the video groups found in the real file names and check them; writes nothing")
    ap.add_argument("--expect-videos", type=int, default=None, help="fail unless exactly this many videos are found")
    args = ap.parse_args()

    src, out = Path(args.src).resolve(), Path(args.out)
    img_dir, mask_dir = find_dir(src, "train", "images"), find_dir(src, "train", "masks")
    pairs = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            m = mask_dir / p.name
            if not m.exists():
                m = next(iter(mask_dir.glob(p.stem + ".*")), None)
            if m is not None:
                pairs.append((p, m))
    if not pairs:
        raise SystemExit("No image/mask pairs found")
    if args.report_groups or args.split == "group":
        rep = group_report([p for p, _ in pairs], args.expect_videos)
        if rep["problems"]:
            raise SystemExit("video grouping check FAILED - group split not written")
        if args.report_groups:
            return
    out.mkdir(parents=True, exist_ok=True)
    summary = {"split": args.split}
    if args.split == "group":
        train, val, test, info = group_assignment(pairs, args.val, args.test, args.min_area, args.seed)
        info["split"] = "group"
        info["group_check"] = {k: rep[k] for k in ("n_videos", "n_images")}
        save_json(info, out / "split_manifest.json")
        for g, v in info["videos"].items():
            print(f"  video {g}: {v['images']} images, {v['apples']} apples -> {v['split']}")
        summary["videos"] = {s_: sorted(g for g, v in info["videos"].items() if v["split"] == s_) for s_ in ("train", "val", "test")}
    else:
        rng = random.Random(args.seed)
        rng.shuffle(pairs)
        test, val, train = pairs[: args.test], pairs[args.test: args.test + args.val], pairs[args.test + args.val:]
    for name, items in (("train", train), ("val", val), ("test", test)):
        coco = to_coco(sorted(items), src, args.min_area)
        coco["info"] = {"description": f"MinneApple {name} split ({args.split}-level, seed {args.seed})", "image_root": str(src)}
        save_json(coco, out / f"{name}.json")
        n = len(coco["annotations"])
        summary[name] = {"images": len(items), "instances": n, "instances_per_image": round(n / max(len(items), 1), 1)}
        print(f"{name:5s}: {len(items)} images, {n} apples")

    try:
        test_dir = find_dir(src, "test", "images")
        unlabeled = sorted(str(p) for p in test_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    except SystemExit:
        unlabeled = []
    (out / "unlabeled_test_images.txt").write_text("\n".join(unlabeled) + "\n")
    summary["unlabeled_test_images"] = len(unlabeled)
    summary["seed"] = args.seed
    save_json(summary, out / "split_summary.json")
    print(f"unlabeled test images (for the exported dataset): {len(unlabeled)}")


if __name__ == "__main__":
    main()
