"""Tier 2 - reproducible effort measurement with a simulated annotator.

A real user study is small and noisy. This script replays three annotation workflows on every
ground-truth object of the test split and counts the interactions (clicks/keys) each needs to
reach the target quality (IoU >= --iou, default 0.90). It is fully reproducible.

Workflows
1. manual polygon     vertices needed for a polygon with IoU >= target (Douglas-Peucker on the
                      GT outline with the largest tolerance that still reaches the target) + 1 to close.
2. click SAM          the standard interactive-segmentation protocol (as in RITM / SAM papers):
                      first click at the interior point farthest from the border, then each next
                      click in the largest error region (positive in missed area, negative in extra
                      area), until IoU >= target or --max-clicks. +1 to confirm.
3. concept + review   the concept model's proposals above the threshold: 1 key for "AI suggest",
                      1 for "accept all", 2 per false positive (select + reject), proposals with
                      IoU < target are refined with SAM clicks (select + refine + clicks + confirm),
                      missed objects are added with workflow 2.

Realistic fallback (policy): an annotator who has not reached the target after --fallback-after
SAM clicks deletes the mask and draws the polygon by hand (clicks spent + 1 delete + manual cost).
Pure NoC (no fallback, up to --max-clicks) is reported separately as the standard metric.

One click sequence per object is simulated up to the highest target, so a single run reports
several quality targets (--targets, default 0.5,0.75,0.85): the result is a curve showing for
which quality level AI assistance pays off. Results are also broken down by object size.

NoC@IoU (number of clicks) and the percentage of objects that never reach the target are
reported, plus per-image totals by difficulty (number of objects) to show where the AI helps
least (Tier 1).

Usage:
    python eval/simulate_annotator.py --gt data/minneapple/test.json \
        --pred data/results/sam3_test.json --threshold 0.4 --out-dir data/results/simulation
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from common import CocoGT, geo, load_json, match_instances, md_table, result_masks, results_by_image, save_json, seed_everything

EPSILONS = [12, 8, 6, 4, 3, 2.5, 2, 1.5, 1.0, 0.75, 0.5]


def _crop_box(*masks: np.ndarray, margin: int = 3) -> tuple[slice, slice]:
    """Bounding box (with margin) of the union of masks - all per-object work is done on this crop,
    which is ~1000x smaller than the full 1280x720 image."""
    union = masks[0].copy()
    for m in masks[1:]:
        if m is not None:
            union |= m
    ys, xs = np.nonzero(union)
    if len(xs) == 0:
        return slice(0, union.shape[0]), slice(0, union.shape[1])
    h, w = union.shape
    return (slice(max(int(ys.min()) - margin, 0), min(int(ys.max()) + margin + 1, h)),
            slice(max(int(xs.min()) - margin, 0), min(int(xs.max()) + margin + 1, w)))


def manual_vertices(gt_mask: np.ndarray, target: float) -> tuple[int, bool]:
    ys, xs = _crop_box(gt_mask)
    g = gt_mask[ys, xs]
    h, w = g.shape
    last = None
    for eps in EPSILONS:
        polys = geo.mask_to_polygons(g, epsilon=eps)
        if not polys:
            continue
        n = sum(len(p) // 2 for p in polys)
        last = n
        if geo.mask_iou(g, geo.polygons_to_mask(polys, h, w)) >= target:
            return n, True
    return (last or 3), False


def crop_iou(gt: np.ndarray, pred: np.ndarray) -> float:
    ys, xs = _crop_box(gt, pred)
    return geo.mask_iou(gt[ys, xs], pred[ys, xs])


def next_click(gt: np.ndarray, pred: np.ndarray | None) -> tuple[int, int, bool] | None:
    """Click in the largest error region at the point farthest from its border."""
    ys, xs = _crop_box(gt, pred)
    g = gt[ys, xs]
    if pred is None:
        err, positive = g, True
    else:
        p = pred[ys, xs]
        fn, fp = g & ~p, p & ~g
        positive = fn.sum() >= fp.sum()
        err = fn if positive else fp
    if not err.any():
        return None
    lab, n = ndimage.label(err)
    if n > 1:
        sizes = ndimage.sum(err, lab, range(1, n + 1))
        err = lab == (int(np.argmax(sizes)) + 1)
    dist = ndimage.distance_transform_edt(np.pad(err, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(x) + xs.start, int(y) + ys.start, positive


def sam_clicks(sam2, key, image, gt: np.ndarray, targets: list[float], max_clicks: int, init_box=None) -> dict[float, int | None]:
    """Clicks needed to reach each IoU target (None = not reached within max_clicks).
    0 clicks = the box prompt alone (refinement of a proposal) already reaches the target."""
    need: dict[float, int | None] = {t: None for t in targets}
    points: list[tuple[float, float, bool]] = []
    pred = None

    def record(k: int, iou: float) -> bool:
        for t in targets:
            if need[t] is None and iou >= t:
                need[t] = k
        return all(v is not None for v in need.values())

    if init_box is not None:  # refinement starts from the proposal's box (as the app does)
        pred, _ = sam2.segment(key, image, points=None, box=init_box)
        if record(0, crop_iou(gt, pred)):
            return need
    for k in range(1, max_clicks + 1):
        c = next_click(gt, pred)
        if c is None:
            record(k - 1, 1.0)
            return need
        points.append((c[0] + 0.5, c[1] + 0.5, c[2]))
        pred, _ = sam2.segment(key, image, points=points, box=init_box)
        if record(k, crop_iou(gt, pred)):
            return need
    return need


def policy_cost(clicks: int | None, fallback_after: int, manual_cost: int) -> int:
    """Interactions of a realistic annotator: SAM clicks + Enter if the target is reached within
    `fallback_after` clicks, otherwise those clicks + delete + drawing the polygon by hand."""
    if clicks is not None and clicks <= fallback_after:
        return clicks + 1
    return fallback_after + 1 + manual_cost


SIZE_BINS = [(0, 150, "tiny (<150 px)"), (150, 400, "small (150-400 px)"), (400, 1000, "medium (400-1000 px)"), (1000, 10**9, "large (>1000 px)")]


def size_bin(area: int) -> str:
    return next(label for lo, hi, label in SIZE_BINS if lo <= area < hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True, help="concept-model results (predict.py) on the same split")
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--targets", default="0.5,0.75,0.85", help="IoU quality targets")
    ap.add_argument("--iou", type=float, default=None, help="(deprecated) single target, same as --targets X")
    ap.add_argument("--max-clicks", type=int, default=10)
    ap.add_argument("--fallback-after", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sam2", default="facebook/sam2.1-hiera-tiny")
    args = ap.parse_args()
    seed_everything()
    targets = sorted({float(t) for t in (str(args.iou) if args.iou else args.targets).split(",")})
    fb = args.fallback_after

    from app.ml.sam2_interactive import Sam2Interactive

    if args.sam2 == "random-init-for-tests":  # used only by selftest.py (no download)
        from transformers import Sam2Config, Sam2ImageProcessor, Sam2Model, Sam2Processor

        sam2 = Sam2Interactive("random", model=Sam2Model(Sam2Config()).eval(), processor=Sam2Processor(image_processor=Sam2ImageProcessor()))
    else:
        sam2 = Sam2Interactive(args.sam2)
    sam2.load()
    gt = CocoGT(args.gt)
    by_img = results_by_image(load_json(args.pred))
    ids = gt.ids()[: args.limit] if args.limit else gt.ids()
    obj_rows, img_rows = [], []
    for n_img, img_id in enumerate(ids, start=1):
        image = Image.open(gt.image_path(img_id)).convert("RGB")
        key = ("sim", img_id)
        gms = gt.masks(img_id)
        pms, _ = result_masks(by_img.get(img_id, []), args.threshold)
        m = match_instances(pms, gms, 0.5)
        matched = {gi: pi for pi, gi in m.pred_to_gt.items()}
        row_img = {"image_id": img_id, "objects": len(gms), "tp": m.tp, "fp": m.fp, "fn": m.fn}
        totals = {t: {"manual": 0, "click_sam": 0, "concept": 2 + 2 * m.fp, "manual_pure_ok": 0} for t in targets}
        for gi, g in enumerate(gms):
            area = int(g.sum())
            row = {"image_id": img_id, "gt_index": gi, "area": area, "size": size_bin(area), "detected": gi in matched}
            manual = {t: manual_vertices(g, t)[0] + 1 for t in targets}  # vertices + close
            need = sam_clicks(sam2, key, image, g, targets, args.max_clicks)
            if gi in matched:
                pm = pms[matched[gi]]
                prop_iou = float(m.iou[matched[gi], gi])
                ys, xs = np.nonzero(pm)
                box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                below = [t for t in targets if prop_iou < t]
                refine = sam_clicks(sam2, key, image, g, below, args.max_clicks, init_box=box) if below else {}
                row["proposal_iou"] = round(prop_iou, 4)
            for t in targets:
                tag = f"{int(t * 100)}"
                cs = policy_cost(need[t], fb, manual[t])
                if gi in matched:
                    if row["proposal_iou"] >= t:
                        cc = 0  # covered by "accept all"
                    else:  # select + refine key, then SAM clicks (or fallback to manual)
                        cc = 2 + policy_cost(refine.get(t), fb, manual[t])
                else:
                    cc = cs  # missed object: add it like in the click workflow
                totals[t]["manual"] += manual[t]
                totals[t]["click_sam"] += cs
                totals[t]["concept"] += cc
                row.update({f"manual_{tag}": manual[t], f"noc_{tag}": need[t], f"clicksam_{tag}": cs, f"concept_{tag}": cc})
            obj_rows.append(row)
        for t in targets:
            tag = f"{int(t * 100)}"
            row_img.update({f"manual_{tag}": totals[t]["manual"], f"click_sam_{tag}": totals[t]["click_sam"], f"concept_{tag}": totals[t]["concept"]})
        img_rows.append(row_img)
        sam2.clear_cache()
        t0 = targets[len(targets) // 2]
        tg = f"{int(t0 * 100)}"
        print(f"{n_img}/{len(ids)} images ({len(gms)} objects) @IoU{t0}: manual {row_img['manual_' + tg]}, "
              f"click-SAM {row_img['click_sam_' + tg]}, concept {row_img['concept_' + tg]} interactions", flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    obj = pd.DataFrame(obj_rows)
    img = pd.DataFrame(img_rows)
    obj.to_csv(out / "objects.csv", index=False)
    img.to_csv(out / "images.csv", index=False)

    n_obj = max(len(obj), 1)
    curve = []
    for t in targets:
        tag = f"{int(t * 100)}"
        man, cs, cc = obj[f"manual_{tag}"].sum(), obj[f"clicksam_{tag}"].sum(), img[f"concept_{tag}"].sum()
        noc = obj[f"noc_{tag}"]
        curve.append({
            "iou_target": t,
            "manual_per_object": man / n_obj, "click_sam_per_object": cs / n_obj, "concept_per_object": cc / n_obj,
            "saving_concept_vs_manual_%": 100 * (1 - cc / max(man, 1)),
            "saving_click_sam_vs_manual_%": 100 * (1 - cs / max(man, 1)),
            f"NoC_mean_reached": float(noc.dropna().mean()) if noc.notna().any() else float("nan"),
            "sam_reach_rate_%": 100 * float(noc.notna().mean()),
        })
    by_size = []
    for lo, hi, label in SIZE_BINS:
        sub = obj[obj["size"] == label]
        if len(sub) == 0:
            continue
        for t in targets:
            tag = f"{int(t * 100)}"
            by_size.append({"size": label, "iou_target": t, "objects": len(sub),
                            "detected_%": 100 * float(sub["detected"].mean()),
                            "sam_reach_rate_%": 100 * float(sub[f"noc_{tag}"].notna().mean()),
                            "manual": float(sub[f"manual_{tag}"].mean()), "click_sam": float(sub[f"clicksam_{tag}"].mean()),
                            "concept_objects_only": float(sub[f"concept_{tag}"].mean())})
    summary = {"threshold": args.threshold, "targets": targets, "fallback_after": fb, "max_clicks": args.max_clicks,
               "images": len(img), "objects": len(obj), "false_positives": int(img["fp"].sum()),
               "curve": curve, "by_size": by_size}
    save_json(summary, out / "summary.json")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = [c["iou_target"] for c in curve]
    ax.plot(xs, [c["manual_per_object"] for c in curve], "o-", color="#9aa39d", label="manual polygon")
    ax.plot(xs, [c["click_sam_per_object"] for c in curve], "o-", color="#5b8def", label="click SAM 2.1")
    ax.plot(xs, [c["concept_per_object"] for c in curve], "o-", color="#2f7d4f", label="AI suggest + review")
    ax.set_xlabel("required quality per object (IoU with ground truth)")
    ax.set_ylabel("interactions per object")
    ax.set_title(f"Simulated annotation effort ({len(obj)} objects, fallback after {fb} clicks)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "effort_vs_quality.png", dpi=160)

    md = [f"# Simulated annotator – {len(img)} images, {len(obj)} objects, proposal threshold {args.threshold}",
          f"Realistic policy: fall back to a manual polygon after {fb} unsuccessful SAM clicks; pure NoC up to {args.max_clicks} clicks.", "",
          "## Interactions per object by required quality", md_table(curve), "",
          "## By object size", md_table(by_size, floatfmt=".2f")]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
