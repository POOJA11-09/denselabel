"""Tier 2 - how many labelled images does our own model need to beat SAM 3 zero-shot?

Trains Mask R-CNN on 10 / 25 / 50 / 100 % of the training split (same seed, same val/test), plus
optional absolute sizes (--sizes 20 -> 20 training images),
evaluates every model on the test split and plots mask AP against the number of training
images, with SAM 3 zero-shot as a horizontal reference line.

Usage:
    python eval/learning_curve.py --train data/minneapple/train.json --val data/minneapple/val.json \
        --test data/minneapple/test.json --sam3-metrics data/results/eval_sam3_test/metrics.json \
        --out-dir data/results/learning_curve --epochs 15
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import CocoGT, load_json, md_table, save_json

HERE = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fractions", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--sizes", default="",
                    help="extra points as absolute numbers of training images, e.g. '20' (how early does the model become useful?)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--sam3-metrics", default=None, help="metrics.json of SAM 3 on the same test split")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only print the planned training sizes")
    ap.add_argument("--full-checkpoint", default=None,
                    help="reuse this model (eval/train.py on 100%% of the training split) for the 1.0 point instead of retraining, "
                         "so the curve's last point is exactly the model reported in the main results")
    args = ap.parse_args()

    out = Path(args.out_dir)
    n_train = len(CocoGT(args.train).ids())
    rows = []
    points = [(float(f), f"frac{int(float(f) * 100):03d}", f"{int(float(f) * 100)}%") for f in args.fractions.split(",") if f.strip()]
    points += [(int(n) / n_train, f"n{int(n):04d}", f"{int(n)} images") for n in args.sizes.split(",") if n.strip()]
    points.sort(key=lambda p: p[0])
    if args.dry_run:
        for frac, tag, title in points:
            print(f"{tag}: {title} -> {max(2, round(n_train * frac))} of {n_train} training images")
        return
    for frac, tag, title in points:
        ckpt = out / f"{tag}.pt"
        pred = out / f"{tag}_test.json"
        ev = out / f"eval_{tag}"
        if frac >= 1.0 and args.full_checkpoint:
            import shutil

            full = Path(args.full_checkpoint)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(full, ckpt)
            shutil.copyfile(full.with_suffix(".history.json"), ckpt.with_suffix(".history.json"))
        elif not (args.skip_existing and ckpt.exists()):
            run([sys.executable, str(HERE / "train.py"), "--train", args.train, "--val", args.val, "--out", str(ckpt),
                 "--epochs", str(args.epochs), "--fraction", str(frac)])
        if not (args.skip_existing and pred.exists()):
            run([sys.executable, str(HERE / "predict.py"), "--gt", args.test, "--model", f"maskrcnn:{ckpt}", "--out", str(pred)])
        run([sys.executable, str(HERE / "evaluate.py"), "--gt", args.test, "--pred", str(pred), "--threshold", str(args.threshold),
             "--out-dir", str(ev), "--gallery", "4", "--name", f"Mask R-CNN {title}"])
        m = load_json(ev / "metrics.json")
        hist = load_json(ckpt.with_suffix(".history.json"))
        rows.append({"fraction": frac, "train_images": hist["train_images"], "mask_AP": m["mask"]["AP"], "mask_AP50": m["mask"]["AP50"],
                     "f1": m["at_threshold"]["f1"], "train_minutes": hist["minutes"]})
    sam3 = load_json(args.sam3_metrics) if args.sam3_metrics else None
    save_json({"rows": rows, "sam3": sam3["mask"] if sam3 else None, "n_train_total": n_train}, out / "learning_curve.json")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot([r["train_images"] for r in rows], [r["mask_AP"] for r in rows], "o-", label="fine-tuned Mask R-CNN", color="#2f7d4f")
    if sam3:
        ax.axhline(sam3["mask"]["AP"], color="#5b8def", linestyle="--", label="SAM 3 zero-shot (no training)")
    ax.set_xlabel("labelled training images")
    ax.set_ylabel("mask AP on test split")
    ax.set_title("Learning curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=160)
    crossover = next((r["train_images"] for r in rows if sam3 and r["mask_AP"] >= sam3["mask"]["AP"]), None)
    md = [md_table(rows), "", f"SAM 3 zero-shot mask AP: {sam3['mask']['AP']:.3f}" if sam3 else "",
          f"Fine-tuned model reaches SAM 3 with ≈ {crossover} labelled images" if crossover else "Fine-tuned model did not reach SAM 3 in the tested range"]
    (out / "learning_curve.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
