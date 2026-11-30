"""Shared helpers for the evaluation scripts.

The scripts reuse the application's own model wrappers and metrics (backend/app/ml) so that what
is evaluated is exactly what runs inside the annotation tool.
Run them inside the backend container (see docs/RUNBOOK.md) or locally from the repo root.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for candidate in (HERE.parent / "backend", Path("/app")):
    if (candidate / "app").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

os.environ.setdefault("DATA_DIR", str(HERE.parent / "data" / "appdata"))
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app import geometry as geo  # noqa: E402
from app.ml.metrics import coco_evaluate, match_instances  # noqa: E402
from app.ml.metrics import masks_iou_matrix as masks_iou  # noqa: E402

SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def load_json(path) -> dict | list:
    with open(path) as f:
        return json.load(f)


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


class CocoGT:
    """Ground truth in COCO format with helpers to get boolean masks per image."""

    def __init__(self, path: str | Path, image_root: str | Path | None = None):
        self.path = Path(path)
        self.data = load_json(path)
        root = image_root or self.data.get("info", {}).get("image_root") or self.path.parent
        self.image_root = Path(root)
        self.images = {im["id"]: im for im in self.data["images"]}
        self.by_image: dict[int, list[dict]] = {i: [] for i in self.images}
        for a in self.data["annotations"]:
            self.by_image[a["image_id"]].append(a)
        self.categories = self.data["categories"]

    def image_path(self, image_id: int) -> Path:
        p = Path(self.images[image_id]["file_name"])
        return p if p.is_absolute() else self.image_root / p

    def masks(self, image_id: int) -> list[np.ndarray]:
        im = self.images[image_id]
        out = []
        for a in self.by_image[image_id]:
            seg = a["segmentation"]
            if isinstance(seg, dict):
                out.append(geo.rle_to_mask(seg))
            else:
                out.append(geo.polygons_to_mask(seg, im["height"], im["width"]))
        return out

    def rles(self, image_id: int) -> list[dict]:
        """Ground-truth masks as COCO RLE (compact; decoded only when needed)."""
        im = self.images[image_id]
        out = []
        for a in self.by_image[image_id]:
            seg = a["segmentation"]
            out.append(seg if isinstance(seg, dict) else geo.mask_to_rle(geo.polygons_to_mask(seg, im["height"], im["width"])))
        return out

    def ids(self) -> list[int]:
        return sorted(self.images)


def results_by_image(results: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in results:
        out.setdefault(r["image_id"], []).append(r)
    return out


def result_masks(rs: list[dict], min_score: float = 0.0) -> tuple[list[np.ndarray], list[float]]:
    keep = [r for r in rs if r["score"] >= min_score]
    keep.sort(key=lambda r: -r["score"])
    return [geo.rle_to_mask(r["segmentation"]) for r in keep], [r["score"] for r in keep]


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t) * 1000


def percentile(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def md_table(rows: list[dict], cols: list[str] | None = None, floatfmt: str = ".3f") -> str:
    if not rows:
        return "(no rows)"
    cols = cols or list(rows[0].keys())

    def fmt(v):
        if isinstance(v, float):
            return format(v, floatfmt)
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


__all__ = [
    "CocoGT", "Timer", "coco_evaluate", "geo", "masks_iou", "load_json", "match_instances", "md_table", "percentile",
    "result_masks", "results_by_image", "save_json", "seed_everything", "SEED",
]
