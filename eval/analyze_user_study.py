"""User study analysis on the files exported from the app (one set per participant project):
sessions.csv, events.csv and the export ZIP (Statistics and Export tabs).

    python eval/analyze_user_study.py --gt data/minneapple_grouped/test.json \
        --participant P1 study/P1_sessions.csv study/P1_events.csv study/P1_export.zip \
        --participant P2 study/P2_sessions.csv study/P2_events.csv study/P2_export.zip \
        --participant P3 study/P3_sessions.csv study/P3_events.csv study/P3_export.zip \
        --out-dir data/results_grouped/study

Which sessions are measured (rules fixed in docs/USER_STUDY.md, applied mechanically):
  * the measured work on an image = the session containing the image's FIRST "done" event, plus
    earlier sessions on the same image in the SAME mode (continued work);
  * earlier sessions in the OTHER mode are excluded (the image was opened before the study lead
    switched the mode);
  * every session after the first "done" is excluded (image re-opened after Done - rule 2);
  * images without a "done" event are not analysed.
The participant pseudonym is taken from the command line (the editor field was left empty).

Quality: the participant's annotations of that image are compared with the MinneApple ground
truth (one-to-one matching at IoU 0.5: precision, recall, F1, mean IoU of matches). Only
annotations created in the measured condition count: manual sessions -> annotations with source
"manual"; AI-assisted sessions -> all annotations (AI proposals accepted + objects added by hand).
This keeps proposals added in an excluded re-opened session out of a manual measurement.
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


def measured_sessions(sess: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Apply the session rules; returns (rows to analyse, list of excluded sessions with reason)."""
    done_sessions = set(events.loc[events["type"] == "done", "session_id"])
    keep, excluded = [], []
    for img, g in sess.sort_values("session_id").groupby("image_id"):
        g = g.sort_values("session_id")
        first_done = next((s for s in g["session_id"] if s in done_sessions), None)
        if first_done is None:
            excluded += [{"session_id": int(s), "file_name": f, "reason": "image never marked done"} for s, f in zip(g.session_id, g.file_name)]
            continue
        mode = g.loc[g.session_id == first_done, "mode"].iloc[0]
        for r in g.itertuples():
            if r.session_id > first_done:
                excluded.append({"session_id": int(r.session_id), "file_name": r.file_name, "mode": r.mode, "reason": "re-opened after Done"})
            elif r.mode != mode:
                excluded.append({"session_id": int(r.session_id), "file_name": r.file_name, "mode": r.mode, "reason": "opened before the mode was switched"})
            else:
                keep.append(r._asdict())
    return pd.DataFrame(keep), excluded


def bootstrap_ratio_ci(manual: np.ndarray, ai: np.ndarray, n: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        m = np.median(rng.choice(manual, len(manual)))
        a = np.median(rng.choice(ai, len(ai)))
        vals.append((m - a) / m * 100)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--participant", nargs=4, action="append", required=True, metavar=("NAME", "SESSIONS", "EVENTS", "EXPORT"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hourly-wage", type=float, default=13.90, help="EUR per hour (German statutory minimum wage since 1 Jan 2026)")
    ap.add_argument("--dataset-images", type=int, default=1000)
    ap.add_argument("--objects-per-image", type=float, default=None,
                    help="objects per image for the cost table (default: mean of the --gt split)")
    ap.add_argument("--loose-iou", type=float, default=0.25,
                    help="secondary, looser match criterion ('the apple was found', coarse outline allowed); reported separately")
    a = ap.parse_args()

    gt = CocoGT(a.gt)
    gt_by_name = {Path(im["file_name"]).name: i for i, im in gt.images.items()}
    rows, excluded_all = [], []
    for name, s_path, e_path, x_path in a.participant:
        sess, events = pd.read_csv(s_path), pd.read_csv(e_path)
        measured, excluded = measured_sessions(sess, events)
        excluded_all += [{"participant": name, **e} for e in excluded]
        coco = load_export(x_path)
        ims = {im["id"]: im for im in coco["images"]}
        anns_by_file: dict[str, list[dict]] = {}
        for ann in coco["annotations"]:
            anns_by_file.setdefault(ims[ann["image_id"]]["file_name"], []).append(ann)
        for (fname, mode), g in measured.groupby(["file_name", "mode"]):
            gid = gt_by_name[fname]
            im = gt.images[gid]
            anns = anns_by_file.get(fname, [])
            if mode == "manual":
                anns = [x for x in anns if x.get("attributes", {}).get("source", "manual") == "manual"]
            pm = [geo.rle_to_mask(x["segmentation"]) if isinstance(x["segmentation"], dict)
                  else geo.polygons_to_mask(x["segmentation"], im["height"], im["width"]) for x in anns]
            gm = gt.masks(gid)
            m = match_instances(pm, gm, 0.5)
            ml = match_instances(pm, gm, a.loose_iou, iou=m.iou)
            secs = float(g["active_seconds"].sum())
            rows.append({
                "participant": name, "image": Path(fname).stem.replace("20150921_131729_", ""), "mode": mode,
                "gt_objects": len(gm), "annotated": len(pm), "active_seconds": round(secs, 2),
                "interactions": int(g["interactions"].sum()), "sec_per_gt_object": round(secs / max(len(gm), 1), 2),
                "precision": round(m.precision, 3), "recall": round(m.recall, 3), "f1": round(m.f1, 3),
                "mean_iou": round(m.mean_iou, 3), "tp": m.tp, "fp": m.fp, "fn": m.fn,
                "f1_loose": round(ml.f1, 3), "precision_loose": round(ml.precision, 3), "recall_loose": round(ml.recall, 3),
                "tp_loose": ml.tp, "fp_loose": ml.fp, "fn_loose": ml.fn,
                "median_best_iou": round(float(np.median(m.iou.max(1))), 3) if m.iou.size else 0.0,
            })
    df = pd.DataFrame(rows).sort_values(["participant", "mode", "image"])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "study_sessions_measured.csv", index=False)
    pd.DataFrame(excluded_all).to_csv(out / "study_sessions_excluded.csv", index=False)

    man, ai = df[df["mode"] == "manual"], df[df["mode"] == "assisted"]

    def summary(d: pd.DataFrame) -> dict:
        tp, fp, fn = d.tp.sum(), d.fp.sum(), d.fn.sum()
        return {"image_sessions": int(len(d)), "participants": int(d.participant.nunique()),
                "median_sec_per_gt_object": float(d.sec_per_gt_object.median()),
                "median_interactions_per_gt_object": float((d.interactions / d.gt_objects).median()),
                "pooled_precision": float(tp / max(tp + fp, 1)), "pooled_recall": float(tp / max(tp + fn, 1)),
                "pooled_f1": float(2 * tp / max(2 * tp + fp + fn, 1)), "mean_iou_matched": float(d.mean_iou.mean()),
                "pooled_precision_loose": float(d.tp_loose.sum() / max(d.tp_loose.sum() + d.fp_loose.sum(), 1)),
                "pooled_recall_loose": float(d.tp_loose.sum() / max(d.tp_loose.sum() + d.fn_loose.sum(), 1)),
                "pooled_f1_loose": float(2 * d.tp_loose.sum() / max(2 * d.tp_loose.sum() + d.fp_loose.sum() + d.fn_loose.sum(), 1)),
                "median_best_iou_per_annotation": float(d.median_best_iou.median())}

    res = {"manual": summary(man), "assisted": summary(ai)}
    mm, aa = res["manual"]["median_sec_per_gt_object"], res["assisted"]["median_sec_per_gt_object"]
    res["time_saving_per_gt_object_%"] = (mm - aa) / mm * 100
    res["time_saving_95ci_%_bootstrap"] = bootstrap_ratio_ci(man.sec_per_gt_object.values, ai.sec_per_gt_object.values)
    # same image, both conditions (different participants)
    paired = []
    for img in sorted(set(man.image) & set(ai.image)):
        m_, a_ = man[man.image == img], ai[ai.image == img]
        paired.append({"image": img, "gt_objects": int(m_.gt_objects.iloc[0]),
                       "manual_sec_per_obj": float(m_.sec_per_gt_object.median()), "ai_sec_per_obj": float(a_.sec_per_gt_object.median()),
                       "manual_f1": float(m_.f1.median()), "ai_f1": float(a_.f1.median()),
                       "manual_precision": float(m_.precision.median()), "ai_precision": float(a_.precision.median()),
                       "manual_recall": float(m_.recall.median()), "ai_recall": float(a_.recall.median())})
    # within participant (both conditions)
    within = []
    for p in sorted(set(man.participant) & set(ai.participant)):
        within.append({"participant": p, "manual_sec_per_obj": float(man[man.participant == p].sec_per_gt_object.median()),
                       "ai_sec_per_obj": float(ai[ai.participant == p].sec_per_gt_object.median()),
                       "manual_f1": float(man[man.participant == p].f1.median()), "ai_f1": float(ai[ai.participant == p].f1.median())})
    res["same_image"] = paired
    res["within_participant"] = within
    res["excluded_sessions"] = len(excluded_all)
    from scipy.stats import mannwhitneyu

    mw = mannwhitneyu(man.sec_per_gt_object, ai.sec_per_gt_object, alternative="greater")
    res["mannwhitney_manual_slower_p"] = float(mw.pvalue)
    # effect sizes for the unpaired comparison: rank-biserial r = 2U/(n1 n2) - 1 (= Cliff's delta)
    res["effect_size_rank_biserial"] = float(2 * mw.statistic / (len(man) * len(ai)) - 1)
    # cost to annotate a dataset at the measured median speed (extrapolation, see report)
    opi = a.objects_per_image if a.objects_per_image else sum(len(v) for v in gt.by_image.values()) / max(len(gt.images), 1)
    cost = []
    for mode, sec in (("manual", mm), ("AI-assisted", aa)):
        hours = sec * opi * a.dataset_images / 3600
        cost.append({"workflow": mode, "sec_per_object": round(sec, 2), "hours": round(hours, 1), "euros": round(hours * a.hourly_wage, 0)})
    res["cost_model"] = {"dataset_images": a.dataset_images, "objects_per_image": round(opi, 1), "hourly_wage_eur": a.hourly_wage, "rows": cost}
    save_json(res, out / "study_summary.json")

    cols = ["participant", "image", "mode", "gt_objects", "annotated", "active_seconds", "interactions",
            "sec_per_gt_object", "precision", "recall", "f1", "f1_loose", "median_best_iou"]
    md = [f"# User study ({df.participant.nunique()} participants, {len(df)} measured image sessions, "
          f"{len(excluded_all)} sessions excluded by the rules)", "",
          "| measure | manual | AI-assisted (SAM 3) |", "|---|---|---|"]
    for k in ("image_sessions", "median_sec_per_gt_object", "median_interactions_per_gt_object", "pooled_precision", "pooled_recall",
              "pooled_f1", "mean_iou_matched", "median_best_iou_per_annotation", "pooled_precision_loose", "pooled_recall_loose", "pooled_f1_loose"):
        f = (lambda v: f"{v:.3f}") if isinstance(res["manual"][k], float) else str
        md.append(f"| {k} | {f(res['manual'][k])} | {f(res['assisted'][k])} |")
    lo, hi = res["time_saving_95ci_%_bootstrap"]
    md += ["", f"Effect size (rank-biserial, manual slower): {res['effect_size_rank_biserial']:.2f}", "",
           f"## Cost to annotate {a.dataset_images} images with {opi:.1f} objects each at EUR {a.hourly_wage:.2f}/h", "", md_table(cost), ""]
    md += ["", f"Strict quality = one-to-one matching at IoU 0.5 (pre-registered); loose = IoU {a.loose_iou} "
               "(added after inspecting the data: participants drew many 3-point polygons).", "",
           f"Time saved per ground-truth apple (medians): **{res['time_saving_per_gt_object_%']:.1f} %** "
               f"(bootstrap 95 % CI {lo:.1f} – {hi:.1f} %), Mann-Whitney (manual slower) p = {res['mannwhitney_manual_slower_p']:.4f}", "",
           "## Same image in both conditions", "", md_table(paired), "",
           "## Within participant", "", md_table(within), "",
           "## All measured image sessions", "", md_table(df[cols].to_dict("records"))]
    (out / "study_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
