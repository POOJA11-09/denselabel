"""Model quality on a held-out split: COCO AP, matching metrics, difficulty breakdown, failure analysis.

Outputs in --out-dir:
    metrics.json            COCO AP/AP50/AP75 (mask + box) and P/R/F1/mean IoU at the operating threshold
    per_image.csv           per-image counts (GT, TP, FP, FN), F1, mean IoU, difficulty bins
    difficulty.md / .json   quality by number of objects per image and by share of small objects   (Tier 1)
    failures.json           counts per failure category                                             (Tier 2)
    failures/*.png          gallery of the worst images with every error drawn and labelled         (Tier 2)
    report.md               all tables in Markdown, ready for the report

Failure categories (heuristic, at IoU 0.5 matching):
    missed_small      GT object < 32x32 px not found
    missed            GT object not found, no prediction overlaps it
    merged            one prediction covers >= 2 GT objects (each >= 50 % inside the prediction)
    poor_localization GT object only overlapped by predictions with IoU 0.1-0.5
    background_fp     prediction overlaps no GT object (IoU < 0.1) - e.g. a leaf or shadow
    duplicate_fp      prediction overlaps an already matched GT object
    coarse_boundary   matched, but IoU < 0.75 (needs correction to be usable)

Usage:
    python eval/evaluate.py --gt data/minneapple/test.json --pred data/results/sam3_test.json \
        --threshold 0.4 --out-dir data/results/eval_sam3
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common import CocoGT, coco_evaluate, geo, match_instances, md_table, result_masks, results_by_image, save_json, load_json

SMALL = 32 * 32
COUNT_BINS = [(0, 20, "≤20 objects"), (21, 50, "21–50 objects"), (51, 10**9, ">50 objects")]


def count_bin(n: int) -> str:
    return next(name for lo, hi, name in COUNT_BINS if lo <= n <= hi)


def classify(gt_masks, pred_masks, m) -> tuple[dict, list[tuple[str, int, str]]]:
    """Return failure counts and a list of (kind, index, category) for drawing."""
    cats = {k: 0 for k in ["missed_small", "missed", "merged", "poor_localization", "background_fp", "duplicate_fp", "coarse_boundary"]}
    marks: list[tuple[str, int, str]] = []
    iou = m.iou
    matched_gt = set(m.pred_to_gt.values())
    # merged predictions
    merged_gt: set[int] = set()
    for pi, pm in enumerate(pred_masks):
        inside = [gi for gi, gm in enumerate(gt_masks) if gm.sum() and (gm & pm).sum() / gm.sum() >= 0.5]
        if len(inside) >= 2:
            cats["merged"] += 1
            merged_gt.update(inside)
            marks.append(("pred", pi, "merged"))
    for gi, gm in enumerate(gt_masks):
        if gi in matched_gt:
            continue
        best = iou[:, gi].max() if iou.size else 0.0
        if gi in merged_gt:
            kind = None
        elif gm.sum() < SMALL:
            kind = "missed_small"
        elif best >= 0.1:
            kind = "poor_localization"
        else:
            kind = "missed"
        if kind:
            cats[kind] += 1
            marks.append(("gt", gi, kind))
    for pi in range(len(pred_masks)):
        if pi in m.pred_to_gt or any(k == "pred" and i == pi for k, i, _ in marks):
            continue
        best_gi = int(iou[pi].argmax()) if iou.size and iou.shape[1] else -1
        best = iou[pi].max() if iou.size and iou.shape[1] else 0.0
        if best < 0.1:
            kind = "background_fp"
        elif best_gi in matched_gt:
            kind = "duplicate_fp"
        else:
            kind = "poor_localization"
            cats[kind] += 0  # counted on the GT side already
            continue
        cats[kind] += 1
        marks.append(("pred", pi, kind))
    for pi, gi in m.pred_to_gt.items():
        if iou[pi, gi] < 0.75:
            cats["coarse_boundary"] += 1
            marks.append(("pred", pi, "coarse_boundary"))
    return cats, marks


def draw_gallery(gt: CocoGT, img_id: int, gt_masks, pred_masks, m, marks, path: Path, title: str) -> None:
    import cv2
    from PIL import Image

    img = np.array(Image.open(gt.image_path(img_id)).convert("RGB"))
    canvas = img.copy()
    colors = {"tp": (40, 120, 255), "gt": (255, 220, 0), "pred": (255, 40, 40), "coarse_boundary": (255, 140, 0)}

    def outline(mask, color, thick=2):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cs, -1, color, thick)

    for pi in m.pred_to_gt:
        outline(pred_masks[pi], colors["tp"], 1)
    for kind, i, cat in marks:
        mask = gt_masks[i] if kind == "gt" else pred_masks[i]
        col = colors["coarse_boundary"] if cat == "coarse_boundary" else colors[kind]
        outline(mask, col, 2)
        ys, xs = np.nonzero(mask)
        if len(xs):
            cv2.putText(canvas, cat.replace("_", " "), (int(xs.min()), max(10, int(ys.min()) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    legend = "blue=correct  yellow=missed GT  red=false positive  orange=coarse boundary"
    cv2.putText(canvas, f"{title} | {legend}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{title} | {legend}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--threshold", type=float, default=0.4, help="operating score threshold (see threshold_sweep.py)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gallery", type=int, default=12, help="number of worst images to draw")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    out = Path(args.out_dir)
    gt = CocoGT(args.gt)
    preds = load_json(args.pred)
    name = args.name or Path(args.pred).stem

    coco = {}
    for t in ("segm", "bbox"):
        coco[t] = coco_evaluate(gt.data, preds, t)
    by_img = results_by_image(preds)
    rows, all_fail = [], {}
    tp = fp = fn = 0
    ious: list[float] = []
    for img_id in gt.ids():
        gm = gt.masks(img_id)
        pm, scores = result_masks(by_img.get(img_id, []), args.threshold)
        m = match_instances(pm, gm, 0.5)
        cats, marks = classify(gm, pm, m)
        for k, v in cats.items():
            all_fail[k] = all_fail.get(k, 0) + v
        tp, fp, fn = tp + m.tp, fp + m.fp, fn + m.fn
        ious += m.matched_ious
        n = len(gm)
        small_share = float(np.mean([g.sum() < SMALL for g in gm])) if gm else 0.0
        rows.append({
            "image_id": img_id, "file": gt.images[img_id]["file_name"], "gt": n, "pred": len(pm), "tp": m.tp, "fp": m.fp,
            "fn": m.fn, "precision": round(m.precision, 4), "recall": round(m.recall, 4), "f1": round(m.f1, 4),
            "mean_iou": round(m.mean_iou, 4), "count_bin": count_bin(n), "small_share": round(small_share, 3),
            **{f"fail_{k}": v for k, v in cats.items()},
        })

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics = {
        "name": name, "threshold": args.threshold, "images": len(rows),
        "mask": {k: coco["segm"][k] for k in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100")},
        "box": {k: coco["bbox"][k] for k in ("AP", "AP50", "AP75")},
        "at_threshold": {"precision": precision, "recall": recall, "f1": f1, "mean_iou_matched": float(np.mean(ious)) if ious else 0.0,
                          "tp": tp, "fp": fp, "fn": fn},
        "failures": all_fail,
    }

    # difficulty breakdown (Tier 1: where does the AI help, where does it not?)
    diff = []
    for lo, hi, label in COUNT_BINS:
        sub = [r for r in rows if lo <= r["gt"] <= hi]
        if not sub:
            continue
        ids = [r["image_id"] for r in sub]
        ap = coco_evaluate(gt.data, [p for p in preds if p["image_id"] in set(ids)], "segm", image_ids=ids)["AP"]
        stp, sfp, sfn = (sum(r[k] for r in sub) for k in ("tp", "fp", "fn"))
        diff.append({"group": label, "images": len(sub), "mask_AP": ap,
                     "precision": stp / (stp + sfp) if stp + sfp else 0.0, "recall": stp / (stp + sfn) if stp + sfn else 0.0,
                     "mean_iou": float(np.mean([r["mean_iou"] for r in sub]))})
    med_small = float(np.median([r["small_share"] for r in rows])) if rows else 0
    for label, cond in ((f"small-object share > {med_small:.2f}", lambda r: r["small_share"] > med_small),
                        (f"small-object share ≤ {med_small:.2f}", lambda r: r["small_share"] <= med_small)):
        sub = [r for r in rows if cond(r)]
        if sub:
            stp, sfp, sfn = (sum(r[k] for r in sub) for k in ("tp", "fp", "fn"))
            diff.append({"group": label, "images": len(sub), "mask_AP": float("nan"),
                         "precision": stp / (stp + sfp) if stp + sfp else 0.0, "recall": stp / (stp + sfn) if stp + sfn else 0.0,
                         "mean_iou": float(np.mean([r["mean_iou"] for r in sub]))})
    metrics["difficulty"] = diff

    out.mkdir(parents=True, exist_ok=True)
    save_json(metrics, out / "metrics.json")
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    save_json(all_fail, out / "failures.json")

    worst = sorted(rows, key=lambda r: (r["f1"], -r["gt"]))[: args.gallery]
    for r in worst:  # recompute instead of caching all masks (memory)
        gm = gt.masks(r["image_id"])
        pm, _ = result_masks(by_img.get(r["image_id"], []), args.threshold)
        m = match_instances(pm, gm, 0.5)
        _, marks = classify(gm, pm, m)
        draw_gallery(gt, r["image_id"], gm, pm, m, marks, out / "failures" / f"img{r['image_id']}_f1_{r['f1']:.2f}.png",
                     f"{name} F1={r['f1']:.2f} GT={r['gt']}")

    total_fail = sum(all_fail.values()) or 1
    report = [
        f"# Evaluation: {name}",
        f"Images: {len(rows)} · operating threshold: {args.threshold}",
        "", "## COCO metrics (maxDets 300)",
        md_table([{"type": "mask", **metrics["mask"]}, {"type": "box", **metrics["box"]}]),
        "", f"## At threshold {args.threshold} (one-to-one matching at IoU 0.5)",
        md_table([metrics["at_threshold"]]),
        "", "## By difficulty",
        md_table(diff),
        "", "## Failure categories",
        md_table([{"category": k, "count": v, "share": v / total_fail} for k, v in sorted(all_fail.items(), key=lambda x: -x[1])]),
        "", f"Gallery of the {len(worst)} worst images: `failures/`",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
