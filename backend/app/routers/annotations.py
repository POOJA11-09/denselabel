from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import geometry as geo
from .. import schemas, services
from ..db import get_db
from ..models import Annotation, Image, Label
from .images import get_image_or_404

router = APIRouter(tags=["annotations"])


def _get_ann(db: Session, ann_id: int) -> Annotation:
    a = db.get(Annotation, ann_id)
    if a is None:
        raise HTTPException(404, "Annotation not found")
    return a


def _check_label(db: Session, image: Image, label_id: int) -> None:
    lab = db.get(Label, label_id)
    if lab is None or lab.project_id != image.project_id:
        raise HTTPException(422, "Label does not belong to this project")


def _set_status(ann: Annotation, status: str, reason: str = "user") -> None:
    ann.status = status
    ann.rejected_reason = reason if status == "rejected" else None


def _geometry_from_input(segmentation: list[list[float]] | None, bbox: list[float] | None, kind: str) -> list[list[float]]:
    if segmentation:
        bad = [p for p in segmentation if len(p) < 6 or len(p) % 2]
        if bad:
            raise HTTPException(422, "Each polygon needs at least 3 points (x, y pairs)")
        return segmentation
    if kind == "box" and bbox and len(bbox) == 4 and bbox[2] > 0 and bbox[3] > 0:
        return geo.box_to_polygon(bbox)
    raise HTTPException(422, "Provide a polygon segmentation or a positive box")


@router.get("/api/images/{image_id}/annotations", response_model=list[schemas.AnnotationOut])
def list_annotations(image_id: int, include_rejected: bool = False, db: Session = Depends(get_db)):
    get_image_or_404(db, image_id)
    q = select(Annotation).where(Annotation.image_id == image_id)
    if not include_rejected:
        q = q.where(Annotation.status != "rejected")
    return db.scalars(q.order_by(Annotation.id)).all()


@router.post("/api/images/{image_id}/annotations", response_model=schemas.AnnotationOut, status_code=201)
def create_annotation(image_id: int, body: schemas.AnnotationIn, db: Session = Depends(get_db)):
    img = get_image_or_404(db, image_id)
    _check_label(db, img, body.label_id)
    seg = _geometry_from_input(body.segmentation, body.bbox, body.kind)
    ann = Annotation(
        image_id=img.id, label_id=body.label_id, kind=body.kind, source=body.source,
        score=body.score, status=body.status, edited=body.edited,
    )
    services.apply_geometry(ann, seg, img)
    if ann.area <= 0:
        raise HTTPException(422, "Annotation has zero area")
    db.add(ann)
    services.touch_image(img)
    db.commit()
    db.refresh(ann)
    return ann


@router.patch("/api/annotations/{ann_id}", response_model=schemas.AnnotationOut)
def update_annotation(ann_id: int, body: schemas.AnnotationUpdate, db: Session = Depends(get_db)):
    ann = _get_ann(db, ann_id)
    img = ann.image
    data = body.model_dump(exclude_unset=True)
    changed = False
    if "label_id" in data and data["label_id"] != ann.label_id:
        _check_label(db, img, data["label_id"])
        ann.label_id = data["label_id"]
        changed = True
    if data.get("segmentation") is not None or data.get("bbox") is not None:
        seg = _geometry_from_input(data.get("segmentation"), data.get("bbox"), ann.kind)
        services.apply_geometry(ann, seg, img)
        changed = True
    if changed:
        services.record_correction(ann)  # a human changed an AI proposal (no-op for manual annotations)
    if "status" in data:
        _set_status(ann, data["status"])
    if "edited" in data:
        ann.edited = data["edited"]
    services.touch_image(img)
    db.commit()
    db.refresh(ann)
    return ann


@router.delete("/api/annotations/{ann_id}", status_code=204)
def delete_annotation(ann_id: int, db: Session = Depends(get_db)):
    """Manual annotations are deleted. AI annotations are kept as 'rejected' for the statistics."""
    ann = _get_ann(db, ann_id)
    if ann.source == "manual":
        db.delete(ann)
    else:
        _set_status(ann, "rejected", "user")
    db.commit()
    return Response(status_code=204)


@router.post("/api/annotations/{ann_id}/restore", response_model=schemas.AnnotationOut)
def restore_annotation(ann_id: int, status: str = "accepted", db: Session = Depends(get_db)):
    """Undo support for AI annotations that were rejected."""
    ann = _get_ann(db, ann_id)
    if status not in ("accepted", "pending"):
        raise HTTPException(422, "status must be accepted or pending")
    _set_status(ann, status)
    db.commit()
    db.refresh(ann)
    return ann


@router.post("/api/annotations/bulk-status", response_model=list[schemas.AnnotationOut])
def bulk_status(body: schemas.BulkStatusIn, db: Session = Depends(get_db)):
    anns = db.scalars(select(Annotation).where(Annotation.id.in_(body.annotation_ids))).all()
    for a in anns:
        _set_status(a, body.status, body.reason)
    db.commit()
    return anns


@router.post("/api/images/{image_id}/mask", response_model=schemas.AnnotationOut)
def save_painted_mask(image_id: int, body: schemas.MaskIn, label_id: int, annotation_id: int | None = None, db: Session = Depends(get_db)):
    """Brush tool: the browser paints a binary mask; we convert it to polygons.
    Creates a new annotation, or replaces the geometry of `annotation_id`."""
    img = get_image_or_404(db, image_id)
    _check_label(db, img, label_id)
    try:
        mask = services.decode_png_mask(body.png_base64, img.width, img.height)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Invalid mask image: {exc}") from exc
    polys = services.geo.mask_to_polygons(mask, epsilon=services.POLYGON_EPSILON)
    if annotation_id is not None:
        ann = _get_ann(db, annotation_id)
        if ann.image_id != img.id:
            raise HTTPException(422, "Annotation belongs to another image")
        if not polys:  # everything erased
            if ann.source == "manual":
                db.delete(ann)
            else:
                _set_status(ann, "rejected", "user")
            db.commit()
            raise HTTPException(410, "Mask is empty; annotation removed")
        services.apply_geometry(ann, polys, img)
        services.record_correction(ann)
    else:
        if not polys:
            raise HTTPException(422, "Mask is empty")
        ann = Annotation(image_id=img.id, label_id=label_id, kind="polygon", source="manual", status="accepted")
        services.apply_geometry(ann, polys, img)
        db.add(ann)
    services.touch_image(img)
    db.commit()
    db.refresh(ann)
    return ann
