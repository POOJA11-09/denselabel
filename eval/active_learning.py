"""Does "most informative first" (the app's active-learning ordering) beat random selection?

Experiment (pool-based active learning, one or more rounds):
  1. Seed set: the same 20 random training images as the learning curve (seed 42), model M0.
  2. M0 predicts on every other training image (the unlabelled pool). Each image gets the app's own
     uncertainty score, services.image_uncertainty (sum of binary entropies of the detection scores),
     exactly what the "Find most informative images" button computes.
  3. Active arm:  seed set + the K most uncertain pool images.
     Random arm:  seed set + K random pool images, repeated with several seeds (variance).
  4. Every model is trained with the same recipe and seed (only the selection differs) and evaluated
     on the test split, which none of them saw.

Usage (GPU, about 10 min per trained model):
    python eval/active_learning.py --train data/minneapple_grouped/train.json \
        --val data/minneapple_grouped/val.json --test data/minneapple_grouped/test.json \
        --out-dir data/results_grouped/active_learning --threshold 0.30 \
        --seed-checkpoint data/results_grouped/learning_curve/n0020.pt
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

from common import SEED, CocoGT, load_json, md_table, save_json

HERE = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def video_of(file_name: str) -> str:
    stem = Path(file_name).name
    parts = stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 3 else stem


def subset_json(gt: CocoGT, ids: list[int], path: Path) -> None:
    keep = set(ids)
    data = dict(gt.data)
    data["images"] = [im for im in gt.data["images"] if im["id"] in keep]
    data["annotations"] = [a for a in gt.data["annotations"] if a["image_id"] in keep]
    data["info"] = {**gt.data.get("info", {}), "image_root": str(gt.image_root.resolve())}
    save_json(data, path)


def train_eval(args, name: str, ids: list[int], out: Path, gt: CocoGT) -> dict:
    ids_file, ckpt = out / f"{name}.ids.json", out / f"{name}.pt"
    pred, ev = out / f"{name}_test.json", out / f"eval_{name}"
    save_json(sorted(ids), ids_file)
    if not (args.skip_existing and ckpt.exists()):
        run([sys.executable, str(HERE / "train.py"), "--train", args.train, "--val", args.val, "--out", str(ckpt),
             "--epochs", str(args.epochs), "--ids-file", str(ids_file)])
    if not (args.skip_existing and pred.exists()):
        run([sys.executable, str(HERE / "predict.py"), "--gt", args.test, "--model", f"maskrcnn:{ckpt}", "--out", str(pred)])
    run([sys.executable, str(HERE / "evaluate.py"), "--gt", args.test, "--pred", str(pred), "--threshold", str(args.threshold),
         "--out-dir", str(ev), "--gallery", "0", "--name", name])
    m = load_json(ev / "metrics.json")
    hist = load_json(ckpt.with_suffix(".history.json"))
    return {"arm": name, "train_images": len(ids), "apples": sum(len(gt.by_image[i]) for i in ids),
            "mask_AP": m["mask"]["AP"], "mask_AP50": m["mask"]["AP50"], "f1": m["at_threshold"]["f1"],
            "recall": m["at_threshold"]["recall"], "best_epoch": hist["best"]["epoch"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed-size", type=int, default=20)
    ap.add_argument("--add", type=int, default=27, help="images added in the round (20 + 27 = 47 = the 10 %% learning-curve point)")
    ap.add_argument("--random-seeds", default="1,2,3")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threshold", type=float, default=0.30, help="operating threshold of the fine-tuned model (validation)")
    ap.add_argument("--seed-checkpoint", default=None, help="reuse the 20-image learning-curve model as M0")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gt = CocoGT(args.train)
    ids = gt.ids()
    # identical to eval/train.py --fraction for 20 images (same seed, same call) -> same seed set as n0020.pt
    seed_set = sorted(random.Random(SEED).sample(ids, args.seed_size))
    pool = [i for i in ids if i not in set(seed_set)]
    print(f"train split {len(ids)} images, seed set {len(seed_set)}, pool {len(pool)}, adding {args.add}")
    if args.dry_run:
        return

    # 1. model on the seed set
    m0 = out / "seed.pt"
    if args.seed_checkpoint and Path(args.seed_checkpoint).exists():
        import shutil

        src = Path(args.seed_checkpoint)
        h = load_json(src.with_suffix(".history.json"))
        if h["train_images"] != len(seed_set):
            raise SystemExit(f"{src} was trained on {h['train_images']} images, expected {len(seed_set)}")
        shutil.copyfile(src, m0)
        shutil.copyfile(src.with_suffix(".history.json"), m0.with_suffix(".history.json"))
        save_json(seed_set, out / "seed.ids.json")
    rows = [train_eval(args, "seed", seed_set, out, gt)]

    # 2. score the pool with the app's own uncertainty function
    pool_json, pool_pred = out / "pool.json", out / "pool_pred.json"
    subset_json(gt, pool, pool_json)
    if not (args.skip_existing and pool_pred.exists()):
        run([sys.executable, str(HERE / "predict.py"), "--gt", str(pool_json), "--model", f"maskrcnn:{m0}",
             "--out", str(pool_pred), "--threshold", "0.05"])
    from app.services import image_uncertainty

    scores: dict[int, list[float]] = {i: [] for i in pool}
    for p in load_json(pool_pred):
        scores[p["image_id"]].append(p["score"])
    unc = {i: image_uncertainty(s) for i, s in scores.items()}
    ranked = sorted(pool, key=lambda i: -unc[i])
    save_json([{"image_id": i, "file_name": gt.images[i]["file_name"], "uncertainty": unc[i], "gt_apples": len(gt.by_image[i])}
               for i in ranked], out / "pool_ranking.json")

    # 3. arms
    arms = {"active": seed_set + ranked[: args.add]}
    for s in [int(x) for x in args.random_seeds.split(",") if x.strip()]:
        arms[f"random_s{s}"] = seed_set + random.Random(s).sample(pool, args.add)
    selection = {}
    for name, sel in arms.items():
        added = sel[len(seed_set):]
        selection[name] = {"videos_added": dict(Counter(video_of(gt.images[i]["file_name"]) for i in added)),
                           "apples_added": sum(len(gt.by_image[i]) for i in added)}
        rows.append(train_eval(args, name, sel, out, gt))

    rnd = [r for r in rows if r["arm"].startswith("random")]
    act = next(r for r in rows if r["arm"] == "active")
    summary = {}
    if rnd:
        import statistics as st

        for k in ("mask_AP", "f1"):
            vals = [r[k] for r in rnd]
            summary[k] = {"random_mean": st.mean(vals), "random_min": min(vals), "random_max": max(vals),
                          "active": act[k], "active_minus_random_mean": act[k] - st.mean(vals)}
    save_json({"rows": rows, "selection": selection, "summary": summary, "seed_set": seed_set,
               "uncertainty": "app.services.image_uncertainty (sum of binary entropies of M0 scores >= 0.05)"},
              out / "active_learning.json")
    md = ["# Active learning vs random selection (test split)", "", md_table(rows), "",
          "Added images per arm (by video): " + "; ".join(f"{k}: {v['videos_added']} ({v['apples_added']} apples)" for k, v in selection.items()), ""]
    for k, v in summary.items():
        md.append(f"{k}: active {v['active']:.3f} vs random mean {v['random_mean']:.3f} "
                  f"(range {v['random_min']:.3f}-{v['random_max']:.3f}), difference {v['active_minus_random_mean']:+.3f}")
    (out / "active_learning.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
