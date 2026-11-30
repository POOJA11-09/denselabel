"""Does the AI assistance generalise to new image types and new, mixed classes?

Builds two small test sets with ground-truth masks from public datasets, outside agriculture, in
which several classes appear in the same image:

  animals : COCO val2017 images with at least two different animal species
            (cat, dog, bird, horse, sheep, cow, elephant, bear, zebra, giraffe)
  litter  : TACO images with at least two different kinds of litter
            (bottle, can, bottle cap, cup, cigarette, plastic bag)

Then SAM 3 is run exactly as in the app (one text prompt per label name of the "project") and
evaluated with evaluate.py (class-aware mask AP) plus a class-aware F1 and a count of label
confusions, both computed here.

Usage (lab, needs internet once for the download):
    python eval/generalization_test.py prepare --set animals --out data/gen/animals --n 25
    python eval/generalization_test.py prepare --set litter  --out data/gen/litter  --n 25
    python eval/predict.py --gt data/gen/animals/gt.json --model sam3 --out data/gen/animals/sam3.json
    python eval/generalization_test.py score --gt data/gen/animals/gt.json --pred data/gen/animals/sam3.json \
        --threshold 0.40 --out-dir data/results_grouped/gen_animals
"""
from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from common import SEED, CocoGT, geo, load_json, match_instances, md_table, save_json

HERE = Path(__file__).resolve().parent
COCO_ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
TACO_ANN = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]
TACO_MAP = {"Bottle": "bottle", "Can": "can", "Bottle cap": "bottle cap", "Cup": "cup",
            "Cigarette": "cigarette", "Plastic bag & wrapper": "plastic bag"}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "denselabel-eval/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def save_image(data: bytes, w: int, h: int, path: Path) -> bool:
    """Save with the orientation the annotations use (raw or EXIF-rotated, whichever matches)."""
    img = Image.open(io.BytesIO(data))
    for cand in (img, ImageOps.exif_transpose(img)):
        if cand.size == (w, h):
            cand.convert("RGB").save(path, quality=92)
            return True
    return False


def prepare(args) -> None:
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    if args.set == "animals":
        cache = out / "instances_val2017.json"
        if not cache.exists():
            print("downloading COCO annotations (241 MB) ...", flush=True)
            with zipfile.ZipFile(io.BytesIO(fetch(COCO_ANN))) as zf:
                cache.write_bytes(zf.read("annotations/instances_val2017.json"))
        src = json.loads(cache.read_text())
        cats = [c for c in src["categories"] if c["name"] in ANIMALS]
        keep_cat = {c["id"] for c in cats}
        by_img = defaultdict(list)
        for a in src["annotations"]:
            if a["category_id"] in keep_cat:
                by_img[a["image_id"]].append(a)
        ok = [i for i, anns in by_img.items()
              if len({a["category_id"] for a in anns}) >= 2 and not any(a["iscrowd"] for a in anns)]
        images = {im["id"]: im for im in src["images"]}
        url = lambda im: im["coco_url"]
        new_cats = [{"id": c["id"], "name": c["name"], "supercategory": "animal"} for c in cats]
        cat_of = lambda a: a["category_id"]
        source = "COCO val2017 (Lin et al., ECCV 2014); annotations CC BY 4.0, images under their Flickr licences"
    else:
        src = json.loads(fetch(TACO_ANN))
        sup = {c["id"]: c["supercategory"] for c in src["categories"]}
        names = sorted(set(TACO_MAP.values()))
        new_cats = [{"id": k + 1, "name": n, "supercategory": "litter"} for k, n in enumerate(names)]
        cid = {c["name"]: c["id"] for c in new_cats}
        by_img = defaultdict(list)
        for a in src["annotations"]:
            if sup[a["category_id"]] in TACO_MAP and not a.get("iscrowd", 0):
                by_img[a["image_id"]].append(a)
        ok = [i for i, anns in by_img.items() if len({TACO_MAP[sup[a["category_id"]]] for a in anns}) >= 2]
        images = {im["id"]: im for im in src["images"]}
        url = lambda im: im["flickr_url"]
        cat_of = lambda a: cid[TACO_MAP[sup[a["category_id"]]]]
        source = "TACO (Proenca & Simoes, arXiv:2003.06975, 2020), CC BY 4.0"
    ok.sort()
    rng.shuffle(ok)
    print(f"{len(ok)} candidate images with at least two classes; taking {args.n}", flush=True)
    out_images, out_anns, aid = [], [], 1
    for img_id in ok:
        if len(out_images) >= args.n:
            break
        im = images[img_id]
        name = f"{args.set}_{img_id}.jpg"
        try:
            if not save_image(fetch(url(im)), im["width"], im["height"], out / "images" / name):
                print("  skip (size mismatch)", img_id)
                continue
        except Exception as e:  # noqa: BLE001
            print("  skip (download failed)", img_id, e)
            continue
        out_images.append({"id": img_id, "file_name": f"images/{name}", "width": im["width"], "height": im["height"],
                           "source_url": url(im)})
        for a in by_img[img_id]:
            out_anns.append({"id": aid, "image_id": img_id, "category_id": cat_of(a), "segmentation": a["segmentation"],
                             "area": a["area"], "bbox": a["bbox"], "iscrowd": 0})
            aid += 1
        print(f"  {len(out_images)}/{args.n} {name}", flush=True)
    gt = {"info": {"description": f"DenseLabel generalisation test '{args.set}'", "source": source},
          "images": out_images, "annotations": out_anns, "categories": new_cats}
    save_json(gt, out / "gt.json")
    counts = Counter(c["name"] for a in out_anns for c in new_cats if c["id"] == a["category_id"])
    print(f"wrote {out / 'gt.json'}: {len(out_images)} images, {len(out_anns)} objects, per class {dict(counts)}")


def score(args) -> None:
    out = Path(args.out_dir)
    run = lambda cmd: subprocess.run([sys.executable, *map(str, cmd)], check=True)
    run([HERE / "evaluate.py", "--gt", args.gt, "--pred", args.pred, "--threshold", args.threshold,
         "--out-dir", out, "--gallery", "4", "--name", args.name or out.name])
    gt = CocoGT(args.gt)
    names = {c["id"]: c["name"] for c in gt.categories}
    preds = [p for p in load_json(args.pred) if p["score"] >= args.threshold]
    by_img = defaultdict(list)
    for p in preds:
        by_img[p["image_id"]].append(p)
    per_cls = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    confusions = Counter()
    for img_id in gt.ids():
        g_anns = gt.by_image[img_id]
        g_masks = gt.masks(img_id)
        p_list = by_img.get(img_id, [])
        p_masks = [geo.rle_to_mask(p["segmentation"]) for p in p_list]
        for cid in names:  # class-aware matching: a mask only counts with the right label
            gi = [k for k, a in enumerate(g_anns) if a["category_id"] == cid]
            pi = [k for k, p in enumerate(p_list) if p["category_id"] == cid]
            m = match_instances([p_masks[k] for k in pi], [g_masks[k] for k in gi], 0.5) if (gi or pi) else None
            if m:
                per_cls[cid]["tp"] += m.tp
                per_cls[cid]["fp"] += m.fp
                per_cls[cid]["fn"] += m.fn
        # label confusion: right object (IoU >= 0.5), wrong label
        for p, pm in zip(p_list, p_masks):
            for a, gm in zip(g_anns, g_masks):
                if a["category_id"] != p["category_id"] and geo.mask_iou(pm, gm) >= 0.5:
                    confusions[f"{names[a['category_id']]} labelled as {names[p['category_id']]}"] += 1
                    break
    rows = []
    for cid, n in names.items():
        c = per_cls[cid]
        if c["tp"] + c["fn"] == 0:
            continue
        pr = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        rc = c["tp"] / (c["tp"] + c["fn"])
        rows.append({"class": n, "objects": c["tp"] + c["fn"], "precision": pr, "recall": rc,
                     "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0})
    tot = {k: sum(per_cls[c][k] for c in per_cls) for k in ("tp", "fp", "fn")}
    pr = tot["tp"] / (tot["tp"] + tot["fp"]) if tot["tp"] + tot["fp"] else 0.0
    rc = tot["tp"] / (tot["tp"] + tot["fn"]) if tot["tp"] + tot["fn"] else 0.0
    m = load_json(out / "metrics.json")
    summary = {"images": len(gt.ids()), "objects": len(gt.data["annotations"]), "threshold": args.threshold,
               "mask_AP_class_aware": m["mask"]["AP"], "mask_AP50": m["mask"]["AP50"],
               "class_aware": {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, **tot},
               "class_agnostic_f1": m["at_threshold"]["f1"], "mean_iou_matched": m["at_threshold"]["mean_iou_matched"],
               "per_class": rows, "label_confusions": dict(confusions.most_common())}
    save_json(summary, out / "generalization.json")
    md = [f"# Generalisation test: {args.name or out.name}", "",
          f"{summary['images']} images, {summary['objects']} objects, SAM 3 with one prompt per class, threshold {args.threshold}", "",
          f"- mask AP (class-aware): {summary['mask_AP_class_aware']:.3f}, AP50 {summary['mask_AP50']:.3f}",
          f"- class-aware precision / recall / F1 at IoU 0.5: {pr:.3f} / {rc:.3f} / {summary['class_aware']['f1']:.3f}",
          f"- class-agnostic F1 (right object, any label): {summary['class_agnostic_f1']:.3f}",
          f"- mean IoU of matched masks: {summary['mean_iou_matched']:.3f}", "", md_table(rows), "",
          "Label confusions (object found, wrong label): " + (", ".join(f"{k}: {v}" for k, v in confusions.most_common()) or "none")]
    (out / "generalization.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--set", choices=["animals", "litter"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=25)
    s = sub.add_parser("score")
    s.add_argument("--gt", required=True)
    s.add_argument("--pred", required=True)
    s.add_argument("--threshold", type=float, default=0.40)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--name", default=None)
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else score(a)


if __name__ == "__main__":
    main()
