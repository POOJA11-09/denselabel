"""Tier 1 - choose the app's default confidence threshold from data instead of guessing.

For every threshold t the annotator sees the proposals with score >= t. Reviewing costs:
    each true positive      -> covered by one "accept all" (cost ~0 per object)
    each false positive     -> select + reject           = 2 interactions
    each missed object      -> add with SAM clicks       = mean clicks per object (from simulate_annotator.py,
                                                            default 2.5 clicks + 1 confirm)
The threshold that minimises total review interactions on the VALIDATION split is recommended
(never tune on the test split). Precision/recall/F1 curves are plotted for the report.

Usage:
    python eval/threshold_sweep.py --gt data/minneapple/val.json --pred data/results/sam3_val.json \
        --out-dir data/results/threshold_sam3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import CocoGT, load_json, match_instances, md_table, result_masks, results_by_image, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fp-cost", type=float, default=2.0)
    ap.add_argument("--fn-cost", type=float, default=3.5, help="interactions to add one missed object (SAM clicks + confirm)")
    ap.add_argument("--accept-cost", type=float, default=0.0, help="interactions per accepted object (0 = accept-all)")
    args = ap.parse_args()

    gt = CocoGT(args.gt)
    by_img = results_by_image(load_json(args.pred))
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    # compute IoU matrices once with all predictions >= 0.05, then filter per threshold
    # (only the small IoU matrices are kept in memory, not the full-resolution masks)
    from common import masks_iou

    cache = []
    for img_id in gt.ids():
        gm = gt.masks(img_id)
        pm, scores = result_masks(by_img.get(img_id, []), 0.05)
        cache.append((masks_iou(pm, gm), len(gm), np.array(scores)))
    rows = []
    for t in thresholds:
        tp = fp = fn = 0
        for iou, n_gt, scores in cache:
            keep = [i for i, s in enumerate(scores) if s >= t]
            sub = iou[keep] if len(keep) else np.zeros((0, n_gt))
            m = match_instances([None] * len(keep), [None] * n_gt, 0.5, iou=sub)
            tp, fp, fn = tp + m.tp, fp + m.fp, fn + m.fn
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 0.0
        cost = fp * args.fp_cost + fn * args.fn_cost + tp * args.accept_cost
        rows.append({"threshold": float(t), "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                     "tp": tp, "fp": fp, "fn": fn, "review_interactions": cost,
                     "per_image": cost / max(len(cache), 1)})
    best_cost = min(rows, key=lambda x: x["review_interactions"])
    best_f1 = max(rows, key=lambda x: x["f1"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_json({"rows": rows, "recommended_threshold": best_cost["threshold"], "best_f1_threshold": best_f1["threshold"],
               "costs": {"fp": args.fp_cost, "fn": args.fn_cost, "accept": args.accept_cost}}, out / "threshold_sweep.json")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ts = [r["threshold"] for r in rows]
    ax1.plot(ts, [r["precision"] for r in rows], label="precision")
    ax1.plot(ts, [r["recall"] for r in rows], label="recall")
    ax1.plot(ts, [r["f1"] for r in rows], label="F1", linestyle="--")
    ax1.set_xlabel("confidence threshold")
    ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.plot(ts, [r["per_image"] for r in rows], color="black", label="review interactions / image")
    ax2.set_ylabel("review interactions per image")
    ax1.axvline(best_cost["threshold"], color="gray", linestyle=":")
    ax1.set_title(f"Threshold sweep – recommended {best_cost['threshold']:.2f} (min. review effort)")
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax1.legend(lines, [h.get_label() for h in lines], loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "threshold_sweep.png", dpi=160)
    md = [f"Recommended threshold (minimum review interactions): **{best_cost['threshold']:.2f}** · best F1 at {best_f1['threshold']:.2f}", "",
          md_table(rows, ["threshold", "precision", "recall", "f1", "fp", "fn", "per_image"])]
    (out / "threshold_sweep.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
