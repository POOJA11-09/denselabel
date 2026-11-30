"""Run a model over a COCO split and write COCO results (RLE masks + scores) and latencies.

Models:
    sam3                 SAM 3 text prompt (prompt = --prompt, default: category name)
    maskrcnn_coco        COCO-pretrained Mask R-CNN, zero-shot (category must be a COCO class)
    maskrcnn:<ckpt.pt>   our fine-tuned Mask R-CNN checkpoint (from eval/train.py or the app)

A low score threshold (0.05) is used so that AP can be computed over the full precision-recall
curve; the operating threshold for the app is chosen later by threshold_sweep.py.

Usage:
    python eval/predict.py --gt data/minneapple/test.json --model sam3 --out data/results/sam3_test.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import CocoGT, Timer, geo, percentile, save_json


def build_predictor(model: str, gt: CocoGT, prompt: str | None, token: str | None):
    names = [c["name"] for c in gt.categories]
    cat_ids = [c["id"] for c in gt.categories]
    if model == "sam3":
        from app.ml.sam3_concept import Sam3Concept

        m = Sam3Concept("facebook/sam3", token=token)
        m.load()
        prompts = [prompt] if prompt else names

        def run(img_id, image, thr):
            return [(p.mask, p.score, cat_ids[p.class_index]) for p in m.predict(("eval", img_id), image, prompts, threshold=thr)]

        return run
    if model == "maskrcnn_coco":
        from app.ml.maskrcnn import MaskRCNNPredictorWrapper, coco_class_map

        m = MaskRCNNPredictorWrapper("maskrcnn_coco")
        m.load()
        cmap = coco_class_map([prompt] if prompt else names)
        if not cmap:
            raise SystemExit(f"{names} is not a COCO category")

        def run(img_id, image, thr):
            return [(p.mask, p.score, cat_ids[p.class_index]) for p in m.predict(image, cmap, threshold=thr)]

        return run
    if model.startswith("maskrcnn:"):
        from app.ml.maskrcnn import MaskRCNNPredictorWrapper

        ckpt = model.split(":", 1)[1]
        m = MaskRCNNPredictorWrapper("finetuned", weights_path=ckpt, num_classes=len(cat_ids) + 1)
        m.load()
        cmap = {i + 1: i for i in range(len(cat_ids))}

        def run(img_id, image, thr):
            return [(p.mask, p.score, cat_ids[p.class_index]) for p in m.predict(image, cmap, threshold=thr)]

        return run
    raise SystemExit(f"unknown model {model}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (quick test)")
    ap.add_argument("--hf-token", default=None)
    args = ap.parse_args()

    import os

    gt = CocoGT(args.gt)
    run = build_predictor(args.model, gt, args.prompt, args.hf_token or os.environ.get("HF_TOKEN"))
    ids = gt.ids()[: args.limit] if args.limit else gt.ids()
    results, lat = [], []
    for i, img_id in enumerate(ids):
        image = Image.open(gt.image_path(img_id)).convert("RGB")
        with Timer() as t:
            preds = run(img_id, image, args.threshold)
        lat.append(t.ms)
        for mask, score, cat in preds:
            results.append({"image_id": img_id, "category_id": cat, "segmentation": geo.mask_to_rle(mask),
                            "bbox": geo.mask_bbox(mask), "score": round(float(score), 5)})
        if (i + 1) % 10 == 0 or i + 1 == len(ids):
            print(f"{i + 1}/{len(ids)} images, {len(results)} predictions, median {np.median(lat):.0f} ms/image")
    save_json(results, args.out)
    meta = {
        "model": args.model, "gt": args.gt, "images": len(ids), "predictions": len(results),
        "latency_ms": {"p50": percentile(lat[1:] or lat, 50), "p95": percentile(lat[1:] or lat, 95), "first_call": lat[0] if lat else None},
    }
    try:
        import torch

        meta["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        pass
    save_json(meta, Path(args.out).with_suffix(".meta.json"))
    print(meta)


if __name__ == "__main__":
    main()
