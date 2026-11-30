"""Self-test of the evaluation pipeline on a small synthetic dataset (no downloads, CPU, ~1 min).

Creates fake orchard images with circular "apples" in MinneApple's format, then runs
prepare -> evaluate -> threshold sweep -> user-study analysis -> simulated annotator (with a
randomly initialised SAM 2, so effort numbers are meaningless - only the code path is tested).

Usage: python eval/selftest.py
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import geo, save_json  # noqa: E402


def disk(h, w, cx, cy, r):
    yy, xx = np.mgrid[:h, :w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def make_dataset(root: Path, n_train=12, n_test=3, rng=np.random.default_rng(0)):
    for split, n in (("train", n_train), ("test", n_test)):
        (root / split / "images").mkdir(parents=True)
        if split == "train":
            (root / split / "masks").mkdir(parents=True)
        for i in range(n):
            h, w = 120, 160
            img = np.zeros((h, w, 3), np.uint8)
            img[:] = (40, 90, 40)
            inst = np.zeros((h, w), np.uint16)
            for k in range(1, rng.integers(3, 9)):
                m = disk(h, w, rng.integers(10, w - 10), rng.integers(10, h - 10), rng.integers(4, 12))
                inst[m] = k
                img[m] = (200, 40, 40)
            Image.fromarray(img).save(root / split / "images" / f"{split}_{i:03d}.png")
            if split == "train":
                Image.fromarray(inst).save(root / split / "masks" / f"{split}_{i:03d}.png")


def fake_predictions(gt_path: Path, out: Path, rng=np.random.default_rng(1)):
    gt = json.loads(gt_path.read_text())
    res = []
    for a in gt["annotations"]:
        if rng.random() < 0.15:
            continue  # missed
        m = geo.rle_to_mask(a["segmentation"])
        m = np.roll(m, rng.integers(-1, 2), axis=1)
        res.append({"image_id": a["image_id"], "category_id": 1, "segmentation": geo.mask_to_rle(m), "bbox": geo.mask_bbox(m),
                    "score": float(rng.uniform(0.3, 0.99))})
    for im in gt["images"]:
        m = disk(im["height"], im["width"], 5, 5, 4)
        res.append({"image_id": im["id"], "category_id": 1, "segmentation": geo.mask_to_rle(m), "bbox": geo.mask_bbox(m),
                    "score": float(rng.uniform(0.05, 0.5))})
    save_json(res, out)


def fake_study(gt_path: Path, d: Path):
    gt = json.loads(gt_path.read_text())
    sess_files, exports = [], []
    for p, (first, second) in enumerate((("manual", "assisted"), ("assisted", "manual")), start=1):
        rows = []
        coco = {"images": [], "annotations": [], "categories": gt["categories"]}
        for k, im in enumerate(gt["images"]):
            mode = first if k % 2 == 0 else second
            n = sum(1 for a in gt["annotations"] if a["image_id"] == im["id"])
            secs = n * (9.0 if mode == "manual" else 3.5) + k
            rows.append({"session_id": k, "image_id": im["id"], "file_name": Path(im["file_name"]).name, "participant": f"P{p}",
                         "mode": mode, "active_seconds": secs, "interactions": n * (12 if mode == "manual" else 3)})
            coco["images"].append({**im, "file_name": Path(im["file_name"]).name})
            coco["annotations"] += [a for a in gt["annotations"] if a["image_id"] == im["id"]]
        sp = d / f"P{p}_sessions.csv"
        with open(sp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        zp = d / f"P{p}_export.zip"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("annotations/instances.json", json.dumps(coco))
        zp.write_bytes(buf.getvalue())
        sess_files.append(str(sp))
        exports.append(str(zp))
    return sess_files, exports


def run(*args):
    print("$", " ".join(map(str, args)))
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=HERE.parent)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        make_dataset(t / "raw")
        run(HERE / "prepare_minneapple.py", "--src", t / "raw", "--out", t / "mini", "--val", "3", "--test", "6")
        fake_predictions(t / "mini" / "test.json", t / "pred_test.json")
        fake_predictions(t / "mini" / "val.json", t / "pred_val.json")
        run(HERE / "threshold_sweep.py", "--gt", t / "mini" / "val.json", "--pred", t / "pred_val.json", "--out-dir", t / "sweep")
        run(HERE / "evaluate.py", "--gt", t / "mini" / "test.json", "--pred", t / "pred_test.json", "--threshold", "0.4",
            "--out-dir", t / "eval", "--gallery", "2")
        m = json.loads((t / "eval" / "metrics.json").read_text())
        assert 0.3 < m["at_threshold"]["recall"] <= 1.0, m
        assert list((t / "eval" / "failures").glob("*.png")), "gallery missing"
        sessions, exports = fake_study(t / "mini" / "test.json", t)
        run(HERE / "analyze_study.py", "--gt", t / "mini" / "test.json", "--sessions", *sessions, "--exports", *exports,
            "--out-dir", t / "study")
        s = json.loads((t / "study" / "study_summary.json").read_text())
        assert s["time_saving_per_object_%"] > 40, s
        run(HERE / "simulate_annotator.py", "--gt", t / "mini" / "test.json", "--pred", t / "pred_test.json", "--limit", "2",
            "--max-clicks", "3", "--sam2", "random-init-for-tests", "--out-dir", t / "sim")
        assert (t / "sim" / "summary.json").exists()
        # group split: frames of one video must never end up in two splits (leakage check)
        make_dataset(t / "rawv", n_train=30, n_test=2)
        imgs = sorted((t / "rawv" / "train" / "images").glob("*.png"))
        for i, p in enumerate(imgs):  # 6 "videos" x 5 frames: vid0_frame0 ... vid5_frame4
            new = f"vid{i // 5}_frame{i % 5}.png"
            p.rename(p.with_name(new))
            (t / "rawv" / "train" / "masks" / p.name).rename(t / "rawv" / "train" / "masks" / new)
        run(HERE / "prepare_minneapple.py", "--src", t / "rawv", "--out", t / "grp", "--val", "5", "--test", "5", "--split", "group")
        man = json.loads((t / "grp" / "split_manifest.json").read_text())
        seen = {}
        for split in ("train", "val", "test"):
            for im in json.loads((t / "grp" / f"{split}.json").read_text())["images"]:
                vid = Path(im["file_name"]).stem.split("_")[0]
                assert seen.setdefault(vid, split) == split, f"video {vid} in two splits"
        assert len(set(seen.values())) == 3, seen
        print("group split OK:", {g: v["split"] for g, v in man["videos"].items()})
    print("\nSELFTEST OK - evaluation scripts work on this machine.")


if __name__ == "__main__":
    main()
