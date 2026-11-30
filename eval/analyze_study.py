"""Tier 1 - analyse the manual-vs-assisted user study with statistics, quality checks and costs.

Inputs (one pair per participant project, exported from the app):
    --sessions   Statistics tab -> sessions.csv   (time, interactions, mode per image)
    --exports    Export tab -> the ZIP or annotations/instances.json of the same project
    --gt         MinneApple ground truth containing the study images (e.g. test.json)

For every (participant, image) we compute active time, interactions, number of objects and the
QUALITY of the final annotations against ground truth (F1 at IoU 0.5, mean IoU, share of objects
with IoU >= 0.9). Then:
    - medians per mode, seconds per object, interactions per object
    - paired Wilcoxon signed-rank test on images annotated in both modes (by different people)
      plus Mann-Whitney U over all sessions; effect size (rank-biserial r); bootstrap 95 % CI of
      the median time saving
    - quality comparison (does assistance keep quality?)
    - cost model: hours and euros to label a dataset of --dataset-images images
    - seconds per interaction (to convert simulate_annotator.py interactions into time)

Usage:
    python eval/analyze_study.py --gt data/minneapple/test.json \
        --sessions study/P1_sessions.csv study/P2_sessions.csv \
        --exports study/P1_export.zip study/P2_export.zip --out-dir data/results/study
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import CocoGT, geo, match_instances, md_table, save_json


def load_export(path: str) -> dict:
    p = Path(path)
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as zf:
            return json.loads(zf.read("annotations/instances.json"))
    return json.loads(p.read_text())


def export_masks(coco: dict) -> dict[str, list[np.ndarray]]:
    ims = {im["id"]: im for im in coco["images"]}
    out: dict[str, list[np.ndarray]] = {Path(im["file_name"]).stem: [] for im in coco["images"]}
    for a in coco["annotations"]:
        im = ims[a["image_id"]]
        seg = a["segmentation"]
        m = geo.rle_to_mask(seg) if isinstance(seg, dict) else geo.polygons_to_mask(seg, im["height"], im["width"])
        out[Path(im["file_name"]).stem].append(m)
    return out


def rank_biserial(diffs: np.ndarray) -> float:
    from scipy.stats import rankdata

    d = diffs[diffs != 0]
    if len(d) == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    pos, neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((pos - neg) / (pos + neg))


def bootstrap_ci(manual: np.ndarray, assisted: np.ndarray, n: int = 5000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        m = rng.choice(manual, len(manual))
        a = rng.choice(assisted, len(assisted))
        vals.append(100 * (1 - np.median(a) / np.median(m)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _truthy(v) -> bool | None:
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return None
    return str(v).strip().lower() in ("true", "1", "yes")


def config_mismatches(sess: pd.DataFrame, expect_model: str | None, expect_threshold: float | None,
                      expect_one_click: bool | None) -> list[dict]:
    """Sessions whose logged configuration differs from the registered study conditions
    (USER_STUDY.md section 1, exclusion rule 3). Manual sessions must have used no AI model;
    assisted sessions must match the registered model, initial threshold and click mode."""
    out = []
    if "cfg_model" not in sess.columns:
        return out
    for r in sess.itertuples():
        reasons = []
        model = "" if pd.isna(r.cfg_model) else str(r.cfg_model)
        if not model:
            reasons.append("no configuration logged")
        elif r.mode == "manual":
            if model != "none":
                reasons.append(f"manual session used model {model}")
        else:
            if expect_model and model != expect_model:
                reasons.append(f"model {model} != {expect_model}")
            thr = getattr(r, "cfg_threshold", None)
            if expect_threshold is not None and (pd.isna(thr) or abs(float(thr) - expect_threshold) > 1e-6):
                reasons.append(f"threshold {thr} != {expect_threshold}")
            oc = _truthy(getattr(r, "cfg_one_click", None))
            if expect_one_click is not None and oc != expect_one_click:
                reasons.append(f"one_click {oc} != {expect_one_click}")
        if reasons:
            out.append({"session_id": int(r.session_id), "participant": str(r.participant), "file_name": str(r.file_name),
                        "mode": str(r.mode), "reasons": reasons})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--exports", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hourly-wage", type=float, default=13.90, help="EUR per hour (German minimum wage 2026 - adjust)")
    ap.add_argument("--dataset-images", type=int, default=1000)
    ap.add_argument("--expect-model", default=None, help="registered model of the assisted condition, e.g. maskrcnn_project")
    ap.add_argument("--expect-threshold", type=float, default=None, help="registered initial threshold of the assisted condition")
    ap.add_argument("--expect-one-click", choices=["true", "false"], default=None, help="registered click mode of the assisted condition")
    args = ap.parse_args()
    expect_oc = None if args.expect_one_click is None else args.expect_one_click == "true"
    if len(args.sessions) != len(args.exports):
        raise SystemExit("give one export per sessions.csv (same order)")

    from scipy.stats import mannwhitneyu, wilcoxon

    gt = CocoGT(args.gt)
    gt_by_stem = {Path(im["file_name"]).stem: img_id for img_id, im in gt.images.items()}
    rows = []
    excluded_sessions: list[str] = []
    mismatched: list[dict] = []
    config_unverified: list[str] = []
    for s_path, e_path in zip(args.sessions, args.exports):
        sess = pd.read_csv(s_path)
        # pre-registered exclusion: sessions whose interaction log was incomplete (telemetry_errors > 0)
        if "telemetry_errors" in sess.columns:
            bad = sess["telemetry_errors"].fillna(0) > 0
            if bad.any():
                print(f"{s_path}: excluding {int(bad.sum())} session(s) with incomplete interaction logs:",
                      sess.loc[bad, "file_name"].tolist())
                excluded_sessions.extend(sess.loc[bad, "file_name"].astype(str).tolist())
            sess = sess[~bad]
        # sessions without a single counted interaction were only opened (e.g. the study lead switched the
        # mode right after Done opened the next image): they contain no work and are not analysed
        if "interactions" in sess.columns:
            empty = sess["interactions"].fillna(0) <= 0
            if empty.any():
                print(f"{s_path}: ignoring {int(empty.sum())} session(s) without any interaction (opened only)")
            sess = sess[~empty]
        # pre-registered exclusion rule 3: configuration differs from the registered conditions
        if "cfg_model" not in sess.columns:
            print(f"WARNING {s_path}: no cfg_* columns (old export) - study configuration cannot be verified")
            config_unverified.append(str(s_path))
        else:
            if args.expect_model is None or args.expect_threshold is None or expect_oc is None:
                print("WARNING: --expect-model/--expect-threshold/--expect-one-click not all given - "
                      "assisted sessions are only partly verified")
            mism = config_mismatches(sess, args.expect_model, args.expect_threshold, expect_oc)
            for m_ in mism:
                print(f"{s_path}: excluding session {m_['session_id']} ({m_['participant']}, {m_['file_name']}, {m_['mode']}): "
                      + "; ".join(m_["reasons"]))
            mismatched.extend(mism)
            sess = sess[~sess["session_id"].isin([m_["session_id"] for m_ in mism])]
        masks = export_masks(load_export(e_path))
        sess["stem"] = sess["file_name"].map(lambda f: Path(str(f)).stem)
        agg = sess.groupby(["participant", "stem", "mode"], as_index=False).agg(
            active_seconds=("active_seconds", "sum"), interactions=("interactions", "sum"), sessions=("session_id", "count"))
        for r in agg.itertuples():
            if r.stem not in gt_by_stem:
                print(f"skip {r.stem}: not in ground truth")
                continue
            gms = gt.masks(gt_by_stem[r.stem])
            pms = masks.get(r.stem, [])
            m = match_instances(pms, gms, 0.5)
            hi = sum(1 for v in m.matched_ious if v >= 0.9)
            rows.append({"participant": r.participant or Path(s_path).stem, "image": r.stem, "mode": r.mode,
                         "active_seconds": r.active_seconds, "interactions": r.interactions, "objects_gt": len(gms),
                         "objects_annotated": len(pms), "f1": m.f1, "mean_iou": m.mean_iou, "iou90_share": hi / max(len(gms), 1),
                         "seconds_per_object": r.active_seconds / max(len(gms), 1),
                         "interactions_per_object": r.interactions / max(len(gms), 1)})
    df = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)
    if df.empty or df["mode"].nunique() < 2:
        raise SystemExit("Need sessions in both modes (manual and assisted)")

    def med(mode, col):
        return float(df[df["mode"] == mode][col].median())

    summary_rows = []
    for col in ("seconds_per_object", "interactions_per_object", "active_seconds", "f1", "mean_iou", "iou90_share"):
        summary_rows.append({"metric": col, "manual (median)": med("manual", col), "assisted (median)": med("assisted", col)})

    man = df[df["mode"] == "manual"]["seconds_per_object"].to_numpy()
    ast = df[df["mode"] == "assisted"]["seconds_per_object"].to_numpy()
    saving = 100 * (1 - np.median(ast) / np.median(man))
    ci = bootstrap_ci(man, ast)
    mw = mannwhitneyu(man, ast, alternative="greater")
    pivot = df.pivot_table(index="image", columns="mode", values="seconds_per_object", aggfunc="median").dropna()
    paired = {}
    if len(pivot) >= 5:
        d = (pivot["manual"] - pivot["assisted"]).to_numpy()
        w = wilcoxon(pivot["manual"], pivot["assisted"], alternative="greater")
        paired = {"pairs": int(len(pivot)), "wilcoxon_p": float(w.pvalue), "rank_biserial_r": rank_biserial(d)}
    qual = {}
    for col in ("f1", "mean_iou"):
        a, b = df[df["mode"] == "manual"][col], df[df["mode"] == "assisted"][col]
        qual[col] = {"manual": float(a.median()), "assisted": float(b.median()),
                     "mannwhitney_two_sided_p": float(mannwhitneyu(a, b, alternative="two-sided").pvalue)}

    objs = float(df["objects_gt"].median())
    cost = []
    for mode in ("manual", "assisted"):
        sec = med(mode, "seconds_per_object") * objs * args.dataset_images
        cost.append({"mode": mode, "hours": sec / 3600, "euros": sec / 3600 * args.hourly_wage})
    sec_per_interaction = {mode: float((df[df["mode"] == mode]["active_seconds"].sum()) / max(df[df["mode"] == mode]["interactions"].sum(), 1))
                           for mode in ("manual", "assisted")}
    result = {
        "n_participants": int(df["participant"].nunique()), "n_image_sessions": int(len(df)),
        "time_saving_per_object_%": float(saving), "excluded_sessions": excluded_sessions,
        "config_mismatches": mismatched, "config_unverified_files": config_unverified, "time_saving_95ci_%": ci,
        "mannwhitney_manual_slower_p": float(mw.pvalue), "paired": paired, "quality": qual,
        "cost_model": {"dataset_images": args.dataset_images, "median_objects_per_image": objs, "hourly_wage_eur": args.hourly_wage, "rows": cost},
        "seconds_per_interaction": sec_per_interaction,
    }
    save_json(result, out / "study_summary.json")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].boxplot([man, ast])
    axes[0].set_xticks([1, 2], ["manual", "AI-assisted"])
    axes[0].set_ylabel("seconds per object")
    axes[0].set_title(f"Time: {saving:.0f}% saved (95% CI {ci[0]:.0f}–{ci[1]:.0f}%)")
    axes[1].boxplot([df[df["mode"] == "manual"]["f1"], df[df["mode"] == "assisted"]["f1"]])
    axes[1].set_xticks([1, 2], ["manual", "AI-assisted"])
    axes[1].set_ylabel("F1 vs ground truth (IoU 0.5)")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Quality of the final annotations")
    fig.tight_layout()
    fig.savefig(out / "study.png", dpi=160)

    md = [
        f"# User study ({result['n_participants']} participants, {len(df)} image sessions)", "",
        md_table(summary_rows), "",
        f"**Time saved per object (median): {saving:.1f}%** (bootstrap 95% CI {ci[0]:.1f}–{ci[1]:.1f}%), "
        f"Mann-Whitney U (manual slower) p = {mw.pvalue:.4f}",
        f"Paired by image: {paired}" if paired else "Paired test: fewer than 5 images were annotated in both modes.",
        f"Quality: {json.dumps(qual)}", "",
        f"## Cost to label {args.dataset_images} images (~{objs:.0f} objects each) at €{args.hourly_wage}/h",
        md_table(cost), "",
        f"Seconds per interaction: {sec_per_interaction}",
    ]
    (out / "study_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
