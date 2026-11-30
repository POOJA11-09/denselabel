"""Select images for the user study or the exported dataset.

Study mode (--stratify, needs ground truth):
    python scripts/make_study_set.py --stratify --gt data/minneapple_grouped/test.json \
        --n 12 --practice 2 --out data/study_images
  * picks --n test images spread evenly over the range of apples per image (sorted by count,
    evenly spaced positions), so easy and hard images are both represented;
  * pairs neighbours by apple count and assigns one of each pair to set A and the other to set B
    (seeded coin flip) -> two sets with matched difficulty for the two conditions;
  * picks --practice further images close to the median count for training (never analysed);
  * writes set_A/, set_B/, practice/ and manifest.json (files, apple counts, seed).

Simple mode (no ground truth), e.g. images for the exported dataset:
    python scripts/make_study_set.py --list data/minneapple/unlabeled_test_images.txt --n 30 --out data/export_images
"""
import argparse
import json
import random
import shutil
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--gt", help="COCO json (uses its images)")
ap.add_argument("--list", help="text file with one image path per line")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--practice", type=int, default=2)
ap.add_argument("--stratify", action="store_true", help="matched set A / set B + practice images (needs --gt)")
ap.add_argument("--max-objects", type=int, default=None,
                help="only images with at most this many objects (keeps a manual block short enough for a study session)")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
out = Path(a.out)
rng = random.Random(a.seed)

if a.stratify:
    if not a.gt:
        raise SystemExit("--stratify needs --gt")
    if a.n % 2:
        raise SystemExit("--n must be even (pairs for set A / set B)")
    d = json.loads(Path(a.gt).read_text())
    root = Path(d.get("info", {}).get("image_root", Path(a.gt).parent))
    counts = {im["id"]: 0 for im in d["images"]}
    for ann in d["annotations"]:
        counts[ann["image_id"]] += 1
    ims = sorted(d["images"], key=lambda im: (counts[im["id"]], im["file_name"]))
    if a.max_objects is not None:
        ims = [im for im in ims if 0 < counts[im["id"]] <= a.max_objects]
        print(f"{len(ims)} images with 1-{a.max_objects} objects available")
    if len(ims) < a.n + a.practice:
        raise SystemExit(f"only {len(ims)} images available")
    # evenly spaced positions in the sorted list -> covers the whole difficulty range
    pos = sorted({round(i * (len(ims) - 1) / (a.n - 1)) for i in range(a.n)})
    study = [ims[p] for p in pos]
    rest = [im for i, im in enumerate(ims) if i not in set(pos)]
    median = counts[ims[len(ims) // 2]["id"]]
    practice = sorted(rest, key=lambda im: (abs(counts[im["id"]] - median), im["file_name"]))[: a.practice]
    set_a, set_b = [], []
    for i in range(0, len(study), 2):
        pair = [study[i], study[i + 1]]
        rng.shuffle(pair)
        set_a.append(pair[0])
        set_b.append(pair[1])
    manifest = {"seed": a.seed, "gt": a.gt, "max_objects": a.max_objects}
    for name, group in (("set_A", set_a), ("set_B", set_b), ("practice", practice)):
        (out / name).mkdir(parents=True, exist_ok=True)
        for im in group:
            shutil.copy2(root / im["file_name"], out / name / Path(im["file_name"]).name)
        manifest[name] = [{"file": Path(im["file_name"]).name, "objects": counts[im["id"]]} for im in group]
        n_obj = [counts[im["id"]] for im in group]
        manifest[f"{name}_objects_total"] = sum(n_obj)
        print(f"{name:8s}: {len(group)} images, apples per image {sorted(n_obj)} (total {sum(n_obj)})")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest written to {out / 'manifest.json'}")
else:
    if a.gt:
        d = json.loads(Path(a.gt).read_text())
        root = Path(d.get("info", {}).get("image_root", Path(a.gt).parent))
        paths = [root / im["file_name"] for im in d["images"]]
    else:
        paths = [Path(p) for p in Path(a.list).read_text().split() if p.strip()]
    paths = sorted(paths)
    rng.shuffle(paths)
    out.mkdir(parents=True, exist_ok=True)
    for p in paths[: a.n]:
        shutil.copy2(p, out / p.name)
    print(f"copied {min(a.n, len(paths))} images to {out}")
