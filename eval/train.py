"""Fine-tune Mask R-CNN on the MinneApple train split (same training code as the app's Train button).

Validation mask AP is computed after every epoch on --val and the best epoch is kept.
--fraction trains on a random subset of the training images (used by learning_curve.py).

Usage:
    python eval/train.py --train data/minneapple/train.json --val data/minneapple/val.json \
        --out data/results/maskrcnn_full.pt --epochs 20
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

from common import SEED, CocoGT, load_json, save_json, seed_everything


def samples_from_coco(gt: CocoGT, ids=None):
    from app.ml.maskrcnn import TrainSample

    out = []
    for img_id in ids or gt.ids():
        im = gt.images[img_id]
        cats = [a["category_id"] for a in gt.by_image[img_id]]
        masks = gt.rles(img_id)
        cat_index = {c["id"]: i + 1 for i, c in enumerate(gt.categories)}
        out.append(TrainSample(str(gt.image_path(img_id)), im["height"], im["width"],
                               masks=[(m, cat_index[c]) for m, c in zip(masks, cats)]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--ids-file", default=None,
                    help="JSON list of training image ids to use (overrides --fraction; used by active_learning.py)")
    ap.add_argument("--workers", type=int, default=int(__import__("os").environ.get("WORKERS", 0)),
                    help="DataLoader workers (0 is safe in containers with small /dev/shm)")
    args = ap.parse_args()

    import torch

    from app.ml.maskrcnn import train_maskrcnn

    seed_everything(args.seed)
    train_gt, val_gt = CocoGT(args.train), CocoGT(args.val)
    ids = train_gt.ids()
    if args.ids_file:
        wanted = set(load_json(args.ids_file))
        ids = [i for i in ids if i in wanted]
        if len(ids) != len(wanted):
            raise SystemExit(f"--ids-file: {len(wanted) - len(ids)} ids are not in {args.train}")
    elif args.fraction < 1.0:
        ids = sorted(random.Random(args.seed).sample(ids, max(2, round(len(ids) * args.fraction))))
    train_s, val_s = samples_from_coco(train_gt, ids), samples_from_coco(val_gt)
    print(f"training on {len(train_s)} images, validating on {len(val_s)}")
    t0 = time.time()
    state, history = train_maskrcnn(
        train_s, num_classes=len(train_gt.categories) + 1, epochs=args.epochs, lr=args.lr,
        batch_size=args.batch_size, val_samples=val_s, seed=args.seed, num_workers=args.workers,
        progress=lambda p, m: print(f"\r{p * 100:5.1f}% {m}", end="", flush=True),
    )
    print()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    best = max(history, key=lambda h: h.get("val_segm_AP", -1))
    save_json({"args": vars(args), "train_images": len(train_s), "minutes": (time.time() - t0) / 60,
               "best": best, "history": history}, Path(args.out).with_suffix(".history.json"))
    print("best epoch:", best)


if __name__ == "__main__":
    main()
