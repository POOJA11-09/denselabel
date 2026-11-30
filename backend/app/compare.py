"""Compare the available AI models on the user's OWN annotated images ("which AI works best for
this project?"). Works for any labels and any image domain.

Reference = the accepted annotations of images marked "done" (human-reviewed). For every model:
predict at the model's configured threshold (THRESHOLD_* in .env), match predictions to the
reference per label (one-to-one, IoU >= 0.5) and report precision, recall, F1, mean IoU of the
matches and the median prediction time.

Fairness rules (reported with the result, never hidden):
  * images used to train or validate the active project model are excluded for ALL models,
    so the project model is never scored on its own training data;
  * if a project model was trained in the app before training images were recorded, it is
    skipped ("training images unknown");
  * reference annotations that were accepted unchanged from a model favour that model - the
    share per model is reported (provenance), with a warning above 30 %.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import geometry as geo
from .config import get_settings
from .ml.metrics import match_instances, masks_iou_matrix
from .ml.registry import get_registry
from .ml.types import ModelUnavailable
from .models import Image, ModelVersion, Project

CANDIDATES = ["sam3", "maskrcnn_project", "maskrcnn_coco"]
BIAS_WARNING = 0.30


def threshold_for(model: str) -> float:
    s = get_settings()
    return {"sam3": s.threshold_sam3, "maskrcnn_project": s.threshold_project, "maskrcnn_coco": s.threshold_coco}.get(model, s.default_threshold)


def project_model_training_images(db: Session, project: Project) -> tuple[set[int] | None, str]:
    """Image ids the active project model was trained/validated on. None = unknown."""
    mv = db.get(ModelVersion, project.active_model_version_id) if project.active_model_version_id else None
    if mv is None:
        return set(), "no project model"
    m = mv.metrics or {}
    if "train_image_ids" in m:
        return set(m.get("train_image_ids", [])) | set(m.get("val_image_ids", [])), f"v{mv.version} trained in the app"
    if (mv.params or {}).get("registered_from"):
        return set(), f"v{mv.version} trained outside this project (registered)"
    return None, f"v{mv.version}: training images were not recorded"


def reference_images(db: Session, project: Project, exclude: set[int], max_images: int) -> list[Image]:
    imgs = db.scalars(select(Image).where(Image.project_id == project.id, Image.status == "done").order_by(Image.id)).all()
    imgs = [im for im in imgs if im.id not in exclude and any(a.status == "accepted" for a in im.annotations)]
    return imgs[:max_images]


def evaluate_model(db: Session, project: Project, images: list[Image], model: str, progress=None) -> dict:
    from . import services

    labels = list(project.labels)
    thr = threshold_for(model)
    tp = fp = fn = 0
    ious: list[float] = []
    times: list[float] = []
    for k, img in enumerate(images):
        t0 = time.perf_counter()
        preds = services.predict_instances(db, project, img, labels, model, thr)  # may raise ModelUnavailable
        times.append((time.perf_counter() - t0) * 1000)
        ref = [a for a in img.annotations if a.status == "accepted"]
        for lab in labels:
            p = [pr.mask.astype(bool) for pr, plab in preds if plab.id == lab.id]
            g = [geo.polygons_to_mask(a.segmentation, img.height, img.width) for a in ref if a.label_id == lab.id]
            if not p and not g:
                continue
            m = match_instances(p, g, 0.5, iou=masks_iou_matrix(p, g) if p and g else np.zeros((len(p), len(g))))
            tp, fp, fn = tp + m.tp, fp + m.fp, fn + m.fn
            ious.extend(m.matched_ious)
        if progress:
            progress(k + 1, len(images))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "model": model, "status": "ok", "threshold": thr, "images": len(images), "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "mean_iou_matched": round(float(np.mean(ious)), 4) if ious else None,
        "median_ms_per_image": round(float(np.median(times)), 1) if times else None,
    }


def reference_sources(images: list[Image]) -> dict[str, float]:
    """Share of reference annotations accepted UNCHANGED from each model (they favour that model)."""
    c: Counter = Counter()
    n = 0
    for img in images:
        for a in img.annotations:
            if a.status != "accepted":
                continue
            n += 1
            if a.source != "manual" and not a.edited:
                c[a.source] += 1
    return {k: round(v / n, 4) for k, v in c.items()} if n else {}


def run_comparison(db: Session, project: Project, max_images: int = 20, progress=None) -> dict:
    reg = get_registry()
    train_ids, pm_note = project_model_training_images(db, project)
    images = reference_images(db, project, train_ids or set(), max_images)
    result = {"reference_images": len(images), "excluded_training_images": len(train_ids or set()),
              "project_model": pm_note, "models": [], "warnings": []}
    if not images:
        result["warnings"].append("No usable reference images: mark annotated images as Done first "
                                  "(images used to train the project model are excluded).")
        return result
    src = reference_sources(images)
    result["reference_from_model_unchanged"] = src
    for m, share in src.items():
        if share > BIAS_WARNING:
            result["warnings"].append(f"{share:.0%} of the reference annotations were accepted unchanged from {m}; "
                                      f"the comparison favours {m}. Annotate some images manually for a fairer test.")
    todo = []
    for m in CANDIDATES:
        if m == "sam3" and not reg.sam3_enabled():
            result["models"].append({"model": m, "status": "skipped", "reason": "SAM 3 is not enabled (needs a GPU or SAM3_MODE=on, and model access)"})
        elif m == "maskrcnn_project" and not project.active_model_version_id:
            result["models"].append({"model": m, "status": "skipped", "reason": "no trained project model yet"})
        elif m == "maskrcnn_project" and train_ids is None:
            result["models"].append({"model": m, "status": "skipped", "reason": f"cannot exclude its training images ({pm_note}); retrain to compare"})
        else:
            todo.append(m)
    for i, m in enumerate(todo):
        def prog(k, n, i=i, m=m):
            if progress:
                progress((i + k / n) / len(todo), f"{m}: {k}/{n} images")
        try:
            result["models"].append(evaluate_model(db, project, images, m, prog))
        except ModelUnavailable as exc:
            result["models"].append({"model": m, "status": "skipped", "reason": str(exc)})
    ok = [r for r in result["models"] if r["status"] == "ok"]
    if ok:
        result["best_f1"] = max(ok, key=lambda r: r["f1"])["model"]
    return result
