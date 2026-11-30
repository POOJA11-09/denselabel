"""Does an uncertainty score find the AI proposals that need human correction?

The editor's review queue shows AI proposals "least certain first". This script measures, on data
with ground truth, whether that order actually helps a reviewer: if a person reviews the
proposals in this order, how many of the proposals that need correction do they find early,
compared with a random order?

A proposal = a prediction with score >= --threshold (what the editor shows). It NEEDS CORRECTION if
  * it matches no ground-truth object at IoU 0.5 (false positive: delete it), or
  * it matches one, but with IoU < --usable-iou (default 0.75: outline must be fixed).
Missed objects (false negatives) cannot be found by reviewing proposals; they are reported
separately and are not part of the ranking.

Orderings compared (all on the TEST split):
  random      mean of 50 random orders (the baseline)
  confidence  lowest score first (what the editor does today)
  combined    logistic model on simple, domain-independent signals:
                1 - score, small mask (log area), bounding box touches the image border,
                max overlap (IoU) with another proposal, low fill of the bounding box
              The weights are fitted ONLY on the VALIDATION split (--val-gt/--val-pred).
              The test split is never used for fitting or for choosing anything.
  oracle      all proposals that need correction first (upper bound, not achievable)

Scores are treated as review signals, not as calibrated probabilities. A low score does not mean
a proposal is wrong; the script measures how often it is.

Measures (global ranking over all test proposals, and per image as in the editor's queue):
  * share of all proposals-needing-correction found after reviewing 5/10/20/30/50 % of proposals
  * error rate among the reviewed proposals at the same points
  * ROC-AUC of each score for "needs correction"
  * share of correct ("usable") proposals left after reviewing x % and fixing what was found

Usage:
    python eval/uncertainty_review.py --gt data/minneapple_grouped/test.json --pred data/results_grouped/sam3_test.json \
        --val-gt data/minneapple_grouped/val.json --val-pred data/results_grouped/sam3_val.json \
        --threshold 0.4 --out-dir data/results_grouped/uncertainty_sam3 --name "SAM 3"
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

from common import CocoGT, load_json, match_instances, md_table, results_by_image, save_json

FEATURES = ["one_minus_score", "small", "border", "overlap", "low_fill"]
FRACTIONS = [0.05, 0.10, 0.20, 0.30, 0.50]


def _rle(r: dict) -> dict:
    out = dict(r)
    if isinstance(out["counts"], str):
        out["counts"] = out["counts"].encode("ascii")
    return out


def proposals(gt: CocoGT, results: list[dict], threshold: float, usable_iou: float) -> tuple[list[dict], int, int]:
    """One row per proposal with its signals and whether it needs correction.
    Returns (rows, number of GT objects, number of missed GT objects)."""
    by_img = results_by_image(results)
    rows: list[dict] = []
    n_gt = n_missed = 0
    for img_id in gt.ids():
        im = gt.images[img_id]
        h, w = im["height"], im["width"]
        rs = sorted((r for r in by_img.get(img_id, []) if r["score"] >= threshold), key=lambda r: -r["score"])
        g = [_rle(x) for x in gt.rles(img_id)]
        p = [_rle(r["segmentation"]) for r in rs]
        n_gt += len(g)
        if not p:
            n_missed += len(g)
            continue
        iou_pg = np.asarray(mask_utils.iou(p, g, [0] * len(g))) if g else np.zeros((len(p), 0))
        iou_pg = iou_pg.reshape(len(p), len(g))
        m = match_instances([None] * len(p), [None] * len(g), 0.5, iou=iou_pg)
        n_missed += m.fn
        iou_pp = np.asarray(mask_utils.iou(p, p, [0] * len(p))).reshape(len(p), len(p))
        np.fill_diagonal(iou_pp, 0.0)
        areas = mask_utils.area(p).astype(float)
        boxes = mask_utils.toBbox(p)
        for i, r in enumerate(rs):
            x, y, bw, bh = boxes[i]
            matched_iou = float(iou_pg[i, m.pred_to_gt[i]]) if i in m.pred_to_gt else 0.0
            fp = i not in m.pred_to_gt
            rows.append({
                "image_id": img_id,
                "score": float(r["score"]),
                "one_minus_score": 1.0 - float(r["score"]),
                "small": -math.log(max(areas[i], 1.0)),
                "border": float(x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1),
                "overlap": float(iou_pp[i].max()) if len(p) > 1 else 0.0,
                "low_fill": 1.0 - float(areas[i] / max(bw * bh, 1.0)),
                "iou": matched_iou,
                "false_positive": fp,
                "needs_correction": fp or matched_iou < usable_iou,
            })
    return rows, n_gt, n_missed


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, steps: int = 3000, lr: float = 0.5):
    """Plain L2-regularised logistic regression (numpy, no extra dependency). Returns (mean, std, w, b)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return mu, sd, w, b


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """ROC-AUC via the rank-sum (Mann-Whitney) formula; higher score = more likely needs correction."""
    pos, neg = y.sum(), (~y).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def found_curve(priority: np.ndarray, y: np.ndarray, groups: np.ndarray | None, fractions) -> dict:
    """Share of errors found and error rate after reviewing each fraction of proposals.
    groups=None: one global queue; otherwise each image has its own queue (as in the editor)
    and the same fraction of every image's proposals is reviewed."""
    out = {}
    total_err = max(int(y.sum()), 1)
    for f in fractions:
        if groups is None:
            k = int(round(f * len(y)))
            idx = np.argsort(-priority, kind="mergesort")[:k]
        else:
            idx = []
            for g in np.unique(groups):
                sel = np.where(groups == g)[0]
                k = int(round(f * len(sel)))
                idx.extend(sel[np.argsort(-priority[sel], kind="mergesort")[:k]])
            idx = np.asarray(idx, dtype=int)
        n = max(len(idx), 1)
        found = int(y[idx].sum()) if len(idx) else 0
        out[f] = {"reviewed": int(len(idx)), "errors_found_share": found / total_err, "error_rate_in_reviewed": found / n,
                  "usable_share_after_fixing": 1.0 - (int(y.sum()) - found) / max(len(y), 1)}
    return out


def evaluate_orderings(rows: list[dict], combined: np.ndarray | None, seeds: int = 50) -> dict:
    y = np.array([r["needs_correction"] for r in rows], dtype=bool)
    groups = np.array([r["image_id"] for r in rows])
    conf = np.array([r["one_minus_score"] for r in rows])
    res = {}
    orderings = {"confidence": conf, "oracle": y.astype(float) + 1e-6 * conf}
    if combined is not None:
        orderings["combined"] = combined
    for name, pr in orderings.items():
        res[name] = {"global": found_curve(pr, y, None, FRACTIONS), "per_image": found_curve(pr, y, groups, FRACTIONS),
                     "auc": auc(pr, y) if name != "oracle" else 1.0}
    rng = np.random.default_rng(0)
    acc = {"global": [], "per_image": []}
    for _ in range(seeds):
        pr = rng.random(len(y))
        acc["global"].append(found_curve(pr, y, None, FRACTIONS))
        acc["per_image"].append(found_curve(pr, y, groups, FRACTIONS))
    res["random"] = {"auc": 0.5}
    for mode in ("global", "per_image"):
        res["random"][mode] = {f: {k: float(np.mean([c[f][k] for c in acc[mode]])) for k in acc[mode][0][f]} for f in FRACTIONS}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="TEST ground truth (evaluation only)")
    ap.add_argument("--pred", required=True, help="predictions on the test split")
    ap.add_argument("--val-gt", default=None, help="VALIDATION ground truth (used to fit the combined score)")
    ap.add_argument("--val-pred", default=None, help="predictions on the validation split")
    ap.add_argument("--threshold", type=float, required=True, help="operating threshold (chosen on validation)")
    ap.add_argument("--usable-iou", type=float, default=0.75)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="model")
    a = ap.parse_args()
    if a.val_gt and Path(a.val_gt).resolve() == Path(a.gt).resolve():
        raise SystemExit("--val-gt must not be the test split: the combined score would be fitted on test data")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, n_gt, n_missed = proposals(CocoGT(a.gt), load_json(a.pred), a.threshold, a.usable_iou)
    if not rows:
        raise SystemExit("no proposals above the threshold")
    combined, fitted = None, None
    if a.val_gt and a.val_pred:
        vrows, _, _ = proposals(CocoGT(a.val_gt), load_json(a.val_pred), a.threshold, a.usable_iou)
        Xv = np.array([[r[f] for f in FEATURES] for r in vrows])
        yv = np.array([r["needs_correction"] for r in vrows], dtype=float)
        if 0 < yv.sum() < len(yv):
            mu, sd, w, b = fit_logistic(Xv, yv)
            X = np.array([[r[f] for f in FEATURES] for r in rows])
            combined = ((X - mu) / sd) @ w + b
            fitted = {"fitted_on": str(a.val_gt), "val_proposals": len(vrows), "val_needs_correction_share": float(yv.mean()),
                      "weights_standardised": dict(zip(FEATURES, map(float, w))), "bias": float(b)}
    res = evaluate_orderings(rows, combined)
    y = np.array([r["needs_correction"] for r in rows])
    summary = {
        "model": a.name, "threshold": a.threshold, "usable_iou": a.usable_iou, "test_gt": str(a.gt),
        "proposals": len(rows), "needs_correction": int(y.sum()), "needs_correction_share": float(y.mean()),
        "false_positives": int(sum(r["false_positive"] for r in rows)),
        "gt_objects": n_gt, "missed_gt_objects_not_reachable_by_review": n_missed,
        "combined_score": fitted, "orderings": {k: {m: ({str(f): v for f, v in d.items()} if isinstance(d, dict) else d)
                                                    for m, d in o.items()} for k, o in res.items()},
    }
    save_json(summary, out / "uncertainty_summary.json")

    names = [n for n in ("random", "confidence", "combined", "oracle") if n in res]
    md = [f"# Uncertainty-guided review – {a.name} (threshold {a.threshold}, usable IoU ≥ {a.usable_iou})", "",
          f"{len(rows)} proposals on the test split, {int(y.sum())} need correction ({y.mean():.1%}); "
          f"{n_missed} of {n_gt} ground-truth objects are missed and cannot be found by reviewing proposals.", "",
          "ROC-AUC (needs correction): " + ", ".join(f"{n} {res[n]['auc']:.3f}" for n in names if n != "oracle"), ""]
    for mode, title in (("per_image", "Per image (as in the editor's review queue)"), ("global", "Global queue over all test images")):
        md += [f"## {title}: share of all proposals-needing-correction found", ""]
        md.append(md_table([{"reviewed": f"{int(f * 100)} %", **{n: res[n][mode][f]["errors_found_share"] for n in names}} for f in FRACTIONS]))
        md += ["", "Error rate among the reviewed proposals:", ""]
        md.append(md_table([{"reviewed": f"{int(f * 100)} %", **{n: res[n][mode][f]["error_rate_in_reviewed"] for n in names}} for f in FRACTIONS]))
        md.append("")
    if fitted:
        md += ["Combined score fitted on the validation split only: " + ", ".join(f"{k} {v:+.2f}" for k, v in fitted["weights_standardised"].items()), ""]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8))
    fr = [0.0] + FRACTIONS
    style = {"random": ("#999999", "--"), "confidence": ("#5b8def", "-"), "combined": ("#2f7d4f", "-"), "oracle": ("#cccccc", ":")}
    for n in names:
        ax.plot([f * 100 for f in fr], [0.0] + [res[n]["per_image"][f]["errors_found_share"] * 100 for f in FRACTIONS],
                "o" + style[n][1], color=style[n][0], label=n)
    ax.set_xlabel("proposals reviewed per image (%)")
    ax.set_ylabel("proposals needing correction found (%)")
    ax.set_title(f"Review order – {a.name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "review_curve.png", dpi=160)


if __name__ == "__main__":
    main()
