"""Tier 1 - latency of every model as the user experiences it (p50 / p95, GPU vs CPU).

Measures on N images of a split:
    sam2_embed      first click on a new image (image encoder + decoder)
    sam2_click      every further click on the same image (cached embedding -> decoder only)
    sam3_suggest    "AI Suggest" for one prompt on a new image
    maskrcnn_coco   zero-shot Mask R-CNN
    maskrcnn_ft     fine-tuned Mask R-CNN (if --checkpoint is given)

Run once with the GPU and once with CUDA_VISIBLE_DEVICES="" to get the CPU numbers.

Usage:
    python eval/latency_benchmark.py --gt data/minneapple/test.json --images 20 \
        --checkpoint data/results/maskrcnn_full.pt --out data/results/latency_gpu.json
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image

from common import CocoGT, Timer, md_table, percentile, save_json


def stats(name, xs):
    xs = list(xs)
    return {"model": name, "n": len(xs), "p50_ms": percentile(xs, 50), "p95_ms": percentile(xs, 95), "mean_ms": float(np.mean(xs)) if xs else float("nan")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--clicks", type=int, default=5)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--skip-sam3", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from app.ml.maskrcnn import MaskRCNNPredictorWrapper, coco_class_map
    from app.ml.runtime import get_device
    from app.ml.sam2_interactive import Sam2Interactive
    from app.ml.sam3_concept import Sam3Concept

    gt = CocoGT(args.gt)
    ids = gt.ids()[: args.images]
    images = [Image.open(gt.image_path(i)).convert("RGB") for i in ids]
    rng = np.random.default_rng(0)
    rows = []

    sam2 = Sam2Interactive("facebook/sam2.1-hiera-tiny")
    sam2.load()
    sam2.segment("warm", images[0], points=[(10, 10, True)])
    embed, click = [], []
    for i, im in zip(ids, images):
        with Timer() as t:
            sam2.segment(("b", i), im, points=[(im.width / 2, im.height / 2, True)])
        embed.append(t.ms)
        for _ in range(args.clicks):
            x, y = rng.uniform(0, im.width), rng.uniform(0, im.height)
            with Timer() as t:
                sam2.segment(("b", i), im, points=[(x, y, True)])
            click.append(t.ms)
    rows += [stats("sam2 first click (embed+decode)", embed), stats("sam2 next click (cached)", click)]

    if not args.skip_sam3:
        try:
            sam3 = Sam3Concept("facebook/sam3", token=os.environ.get("HF_TOKEN"))
            sam3.load()
            prompt = gt.categories[0]["name"]
            sam3.predict("warm", images[0], [prompt])
            xs = []
            for i, im in zip(ids, images):
                with Timer() as t:
                    sam3.predict(("b3", i), im, [prompt])
                xs.append(t.ms)
            rows.append(stats("sam3 AI suggest (1 prompt)", xs))
        except Exception as exc:  # noqa: BLE001
            print("SAM 3 skipped:", exc)

    coco = MaskRCNNPredictorWrapper("maskrcnn_coco")
    cmap = coco_class_map([gt.categories[0]["name"]])
    if cmap:
        coco.predict(images[0], cmap)
        xs = []
        for im in images:
            with Timer() as t:
                coco.predict(im, cmap)
            xs.append(t.ms)
        rows.append(stats("maskrcnn COCO zero-shot", xs))
    if args.checkpoint:
        ft = MaskRCNNPredictorWrapper("ft", weights_path=args.checkpoint, num_classes=len(gt.categories) + 1)
        ft.predict(images[0], {1: 0})
        xs = []
        for im in images:
            with Timer() as t:
                ft.predict(im, {1: 0})
            xs.append(t.ms)
        rows.append(stats("maskrcnn fine-tuned", xs))

    device = get_device()
    try:
        import torch

        if device == "cuda":
            device = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    save_json({"device": device, "rows": rows}, args.out)
    print(f"device: {device}\n" + md_table(rows, floatfmt=".0f"))


if __name__ == "__main__":
    main()
