"""Evaluation metrics shared by the app (training validation) and the eval/ scripts.

- COCO AP via pycocotools (the standard for instance segmentation), with maxDets raised to 300
  because MinneApple images contain far more than 100 objects.
- One-to-one matching (Hungarian algorithm on mask IoU) to report precision, recall, F1 and the
  mean IoU of matched pairs at a fixed confidence threshold - numbers an annotator can relate to
  ("how many proposals will I have to reject / add?").
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np
from pycocotools import mask as mask_utils

MAX_DETS = [10, 100, 300]

STAT_NAMES = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


def coco_evaluate(gt: dict, results: list[dict], iou_type: str = "segm", image_ids: list[int] | None = None) -> dict:
    """Run COCOeval. gt is a COCO dict, results a list of COCO result dicts."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not results:
        return {k: 0.0 for k in STAT_NAMES}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(results)
        ev = COCOeval(coco_gt, coco_dt, iou_type)
        ev.params.maxDets = MAX_DETS
        if image_ids is not None:
            ev.params.imgIds = image_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {name: float(v) for name, v in zip(STAT_NAMES, ev.stats)}


def gt_coco_from_samples(samples, num_classes: int) -> dict:
    """Build a COCO GT dict from TrainSample objects (image ids are 1-based positions)."""
    from ..geometry import mask_to_rle, polygons_to_mask

    images, anns = [], []
    ann_id = 1
    for img_id, s in enumerate(samples, start=1):
        images.append({"id": img_id, "width": s.width, "height": s.height, "file_name": s.image_path})
        items = s.masks if s.masks is not None else [(polygons_to_mask(p, s.height, s.width), c) for p, c in s.instances]
        for m, c in items:
            rle = m if isinstance(m, dict) else mask_to_rle(m)
            rle_bytes = {**rle, "counts": rle["counts"].encode("ascii") if isinstance(rle["counts"], str) else rle["counts"]}
            area = float(mask_utils.area(rle_bytes))
            if area == 0:
                continue
            anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(c),
                    "segmentation": rle,
                    "area": area,
                    "bbox": [float(v) for v in mask_utils.toBbox(rle_bytes)],
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    cats = [{"id": i, "name": str(i)} for i in range(1, num_classes)]
    return {"images": images, "annotations": anns, "categories": cats}


def masks_iou_matrix(pred: list[np.ndarray], gt: list[np.ndarray]) -> np.ndarray:
    """IoU matrix (len(pred) x len(gt)) computed with RLE for speed."""
    if not pred or not gt:
        return np.zeros((len(pred), len(gt)))
    p = [mask_utils.encode(np.asfortranarray(m.astype(np.uint8))) for m in pred]
    g = [mask_utils.encode(np.asfortranarray(m.astype(np.uint8))) for m in gt]
    return np.asarray(mask_utils.iou(p, g, [0] * len(g)))


@dataclass
class MatchResult:
    tp: int
    fp: int
    fn: int
    matched_ious: list[float]
    pred_to_gt: dict[int, int]  # pred index -> gt index for matches
    iou: np.ndarray  # full IoU matrix

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_iou(self) -> float:
        return float(np.mean(self.matched_ious)) if self.matched_ious else 0.0


def match_instances(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray], iou_threshold: float = 0.5, iou: np.ndarray | None = None) -> MatchResult:
    """Optimal one-to-one matching of predictions to ground truth (Hungarian on IoU)."""
    from scipy.optimize import linear_sum_assignment

    if iou is None:
        iou = masks_iou_matrix(pred_masks, gt_masks)
    pred_to_gt: dict[int, int] = {}
    matched: list[float] = []
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        for r, c in zip(rows, cols):
            if iou[r, c] >= iou_threshold:
                pred_to_gt[int(r)] = int(c)
                matched.append(float(iou[r, c]))
    tp = len(pred_to_gt)
    return MatchResult(
        tp=tp,
        fp=len(pred_masks) - tp,
        fn=len(gt_masks) - tp,
        matched_ious=matched,
        pred_to_gt=pred_to_gt,
        iou=iou,
    )
