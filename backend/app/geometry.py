"""Geometry helpers: conversions between binary masks, polygons, boxes and COCO RLE.

All coordinates are absolute pixel coordinates. Polygons use the COCO convention:
a list of flat lists [x1, y1, x2, y2, ...], one list per connected part.
"""
from __future__ import annotations

import cv2
import numpy as np
from pycocotools import mask as mask_utils

MIN_POLYGON_POINTS = 3


def mask_to_polygons(mask: np.ndarray, epsilon: float = 0.5, min_area: float = 4.0, upscale: int = 4) -> list[list[float]]:
    """Convert a binary mask into simplified COCO polygons that follow the *pixel edges*.

    cv2.findContours traces pixel centres, so a polygon built directly from it cuts every
    boundary pixel in half - for a 10 px apple that loses ~14 % IoU. Tracing the contour on a
    4x nearest-neighbour upsampled crop and mapping back gives polygons whose rasterisation
    reproduces the mask (IoU > 0.99 in tests/test_geometry.py).
    epsilon is the Douglas-Peucker tolerance in original pixels.
    """
    m = np.asarray(mask) > 0
    if not m.any():
        return []
    ys, xs = np.nonzero(m)
    y0, y1 = max(int(ys.min()) - 1, 0), min(int(ys.max()) + 2, m.shape[0])
    x0, x1 = max(int(xs.min()) - 1, 0), min(int(xs.max()) + 2, m.shape[1])
    crop = m[y0:y1, x0:x1].astype(np.uint8)
    k = max(int(upscale), 1)
    up = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST) if k > 1 else crop
    contours, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polygons: list[list[float]] = []
    for c in contours:
        if cv2.contourArea(c) / (k * k) < min_area:
            continue
        approx = cv2.approxPolyDP(c, epsilon * k, True) if epsilon > 0 else c
        if len(approx) < MIN_POLYGON_POINTS:
            continue
        pts = (approx.reshape(-1, 2).astype(float) + 0.5) / k
        pts[:, 0] += x0
        pts[:, 1] += y0
        polygons.append([round(float(v), 2) for v in pts.flatten()])
    return polygons


def polygons_to_mask(polygons: list[list[float]], height: int, width: int) -> np.ndarray:
    """Rasterise COCO polygons into a boolean mask of shape (height, width)."""
    valid = [p for p in polygons if len(p) >= 2 * MIN_POLYGON_POINTS]
    if not valid:
        return np.zeros((height, width), dtype=bool)
    rles = mask_utils.frPyObjects(valid, height, width)
    return mask_utils.decode(mask_utils.merge(rles)).astype(bool)


def box_to_polygon(box_xywh: list[float]) -> list[list[float]]:
    x, y, w, h = box_xywh
    return [[x, y, x + w, y, x + w, y + h, x, y + h]]


def polygons_bbox(polygons: list[list[float]]) -> list[float]:
    pts = np.array([v for p in polygons for v in p], dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def polygons_area(polygons: list[list[float]], height: int, width: int) -> float:
    valid = [p for p in polygons if len(p) >= 2 * MIN_POLYGON_POINTS]
    if not valid:
        return 0.0
    rles = mask_utils.frPyObjects(valid, height, width)
    return float(mask_utils.area(mask_utils.merge(rles)))


def mask_to_rle(mask: np.ndarray) -> dict:
    """Encode a binary mask as COCO compressed RLE (JSON-serialisable)."""
    rle = mask_utils.encode(np.asfortranarray(np.asarray(mask, dtype=np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def rle_to_mask(rle: dict) -> np.ndarray:
    r = dict(rle)
    if isinstance(r["counts"], str):
        r["counts"] = r["counts"].encode("ascii")
    return mask_utils.decode(r).astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)


def mask_bbox(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def clip_polygons(polygons: list[list[float]], width: int, height: int) -> list[list[float]]:
    out = []
    for p in polygons:
        arr = np.array(p, dtype=float).reshape(-1, 2)
        arr[:, 0] = arr[:, 0].clip(0, width)
        arr[:, 1] = arr[:, 1].clip(0, height)
        if len(arr) >= MIN_POLYGON_POINTS:
            out.append([float(v) for v in arr.flatten()])
    return out
