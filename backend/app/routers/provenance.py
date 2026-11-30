"""Provenance of AI annotations: what the AI proposed, what the human did with it.

For every annotation that came from a model (SAM 3, SAM 2.1 click, Mask R-CNN COCO / project) the
original proposal is stored when it is created and never changed. Comparing it with the final
annotation gives one outcome per proposal (definitions fixed before the user study):

    accepted_unchanged  accepted, mask IoU(original, final) >= 0.99 and label unchanged
    minor_correction    accepted, IoU >= MINOR_IOU (0.85), label unchanged
    major_correction    accepted, IoU < 0.85, or the label was changed
    rejected            rejected or deleted by the user
    hidden_rejected     below the confidence threshold: never shown, rejected automatically at Done
    not_reviewed        still pending (image not finished)
    unknown             created before provenance tracking existed (no stored original)

Works for any labels and any image domain; nothing here is dataset specific.
"""
from __future__ import annotations

import csv
import io
from collections import Counter, defaultdict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import geometry as geo
from ..db import get_db
from ..models import Annotation, Image, Label, Project

router = APIRouter(tags=["provenance"])

UNCHANGED_IOU = 0.99
MINOR_IOU = 0.85
OUTCOMES = ["accepted_unchanged", "minor_correction", "major_correction", "rejected", "hidden_rejected", "not_reviewed", "unknown"]


def _iou(a: list, b: list, h: int, w: int) -> float:
    """Mask IoU of two polygon sets, computed on the union of their bounding boxes (fast)."""
    ba, bb = geo.polygons_bbox(a), geo.polygons_bbox(b)
    if not ba or not bb:
        return 0.0
    x0 = int(max(0, min(ba[0], bb[0]) - 1))
    y0 = int(max(0, min(ba[1], bb[1]) - 1))
    x1 = int(min(w, max(ba[0] + ba[2], bb[0] + bb[2]) + 2))
    y1 = int(min(h, max(ba[1] + ba[3], bb[1] + bb[3]) + 2))
    shift = lambda polys: [[v - (x0 if i % 2 == 0 else y0) for i, v in enumerate(p)] for p in polys]  # noqa: E731
    ma = geo.polygons_to_mask(shift(a), y1 - y0, x1 - x0)
    mb = geo.polygons_to_mask(shift(b), y1 - y0, x1 - x0)
    return geo.mask_iou(ma, mb)


def outcome(ann: Annotation, image: Image) -> tuple[str, float | None]:
    if ann.status == "pending":
        return "not_reviewed", None
    if ann.status == "rejected":
        return ("hidden_rejected" if ann.rejected_reason == "below_threshold" else "rejected"), None
    if not ann.original_segmentation:
        return "unknown", None
    iou = _iou(ann.original_segmentation, ann.segmentation, image.height, image.width)
    if ann.original_label_id is not None and ann.label_id != ann.original_label_id:
        return "major_correction", iou
    if iou >= UNCHANGED_IOU:
        return "accepted_unchanged", iou
    return ("minor_correction" if iou >= MINOR_IOU else "major_correction"), iou


def _rows(db: Session, project_id: int) -> list[dict]:
    p = db.get(Project, project_id)
    if p is None:
        raise HTTPException(404, "Project not found")
    labels = {lab.id: lab.name for lab in db.scalars(select(Label).where(Label.project_id == project_id))}
    q = (select(Annotation, Image).join(Image, Annotation.image_id == Image.id)
         .where(Image.project_id == project_id, Annotation.source != "manual").order_by(Annotation.id))
    rows = []
    for ann, img in db.execute(q).all():
        out, iou = outcome(ann, img)
        rows.append({
            "annotation_id": ann.id, "image_id": img.id, "file_name": img.file_name,
            "source": ann.source, "model_version_id": ann.model_version_id, "score": ann.score,
            "original_label": labels.get(ann.original_label_id, ""), "final_label": labels.get(ann.label_id, ""),
            "status": ann.status, "rejected_reason": ann.rejected_reason or "", "corrections": ann.corrections or 0,
            "iou_original_final": None if iou is None else round(iou, 4), "outcome": out,
        })
    return rows


@router.get("/api/projects/{project_id}/provenance.csv")
def provenance_csv(project_id: int, db: Session = Depends(get_db)):
    rows = _rows(db, project_id)
    buf = io.StringIO()
    cols = ["annotation_id", "image_id", "file_name", "source", "model_version_id", "score", "original_label", "final_label",
            "status", "rejected_reason", "corrections", "iou_original_final", "outcome"]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=provenance_project{project_id}.csv"})


@router.get("/api/projects/{project_id}/provenance")
def provenance_summary(project_id: int, db: Session = Depends(get_db)):
    """Counts of outcomes per model source, e.g. how many SAM 3 proposals were accepted unchanged."""
    rows = _rows(db, project_id)
    per: dict[str, Counter] = defaultdict(Counter)
    corr: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        per[r["source"]][r["outcome"]] += 1
        if r["outcome"] in ("accepted_unchanged", "minor_correction", "major_correction"):
            corr[r["source"]].append(r["corrections"])
    return {
        "definitions": {"unchanged_iou": UNCHANGED_IOU, "minor_iou": MINOR_IOU},
        "sources": {s: {"total": sum(c.values()), **{o: c.get(o, 0) for o in OUTCOMES},
                        "mean_corrections_accepted": (sum(corr[s]) / len(corr[s])) if corr[s] else None}
                    for s, c in sorted(per.items())},
    }
