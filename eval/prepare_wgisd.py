"""Convert the masked subset of Embrapa WGISD (grape clusters) to COCO for a zero-shot test.

WGISD stores, per image, `<name>.jpg` and for the masked subset `<name>.npz` whose array has shape
(H, W, N) - one binary mask per grape cluster. The lists `train_masked.txt` / `test_masked.txt`
name the images that have masks.

Usage:
    python eval/prepare_wgisd.py --src data/raw/wgisd --out data/wgisd
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import geo, save_json


def load_masks(npz_path: Path) -> list[np.ndarray]:
    arr = np.load(npz_path)
    a = arr[arr.files[0]]
    if a.ndim == 2:
        a = a[..., None]
    if a.shape[0] < a.shape[-1]:  # (N, H, W) -> (H, W, N)
        a = np.moveaxis(a, 0, -1)
    return [a[..., i] > 0 for i in range(a.shape[-1])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="cloned wgisd repository")
    ap.add_argument("--out", default="data/wgisd")
    args = ap.parse_args()
    src = Path(args.src).resolve()
    data_dir = src / "data" if (src / "data").is_dir() else src
    names: list[str] = []
    for lst in ("train_masked.txt", "test_masked.txt"):
        for p in (src / lst, data_dir / lst):
            if p.exists():
                names += [n.strip() for n in p.read_text().split() if n.strip()]
                break
    if not names:  # fall back to every image that has an .npz next to it
        names = sorted(p.stem for p in data_dir.glob("*.npz"))
    images, anns, ann_id = [], [], 1
    for img_id, name in enumerate(sorted(set(names)), start=1):
        img_path = next(iter(data_dir.glob(name + ".jp*g")), None)
        npz = data_dir / f"{name}.npz"
        if img_path is None or not npz.exists():
            continue
        w, h = Image.open(img_path).size
        images.append({"id": img_id, "file_name": str(img_path.relative_to(src)), "width": w, "height": h})
        for m in load_masks(npz):
            if m.shape != (h, w) or not m.any():
                continue
            anns.append({"id": ann_id, "image_id": img_id, "category_id": 1, "segmentation": geo.mask_to_rle(m),
                         "area": float(m.sum()), "bbox": geo.mask_bbox(m), "iscrowd": 0})
            ann_id += 1
    coco = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "grape cluster"}],
            "info": {"description": "Embrapa WGISD masked subset", "image_root": str(src)}}
    save_json(coco, Path(args.out) / "all_masked.json")
    print(f"WGISD: {len(images)} images, {len(anns)} grape clusters")


if __name__ == "__main__":
    main()
