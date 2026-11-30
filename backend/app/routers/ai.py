from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import schemas, services
from ..db import get_db
from ..jobs import QUEUE_DEFAULT, QUEUE_TRAINING, enqueue, job_compare_models, job_score_uncertainty, job_suggest_all, job_train
from ..ml.registry import get_registry
from ..ml.types import ModelUnavailable
from ..models import Annotation, Job, Label, ModelVersion
from .images import get_image_or_404
from .projects import get_project_or_404

router = APIRouter(tags=["ai"])


@router.get("/api/ai/status")
def ai_status():
    return get_registry().status()


@router.post("/api/ai/warmup")
def ai_warmup():
    return get_registry().warmup()


@router.post("/api/images/{image_id}/suggest", response_model=schemas.SuggestOut)
def suggest(image_id: int, body: schemas.SuggestIn, db: Session = Depends(get_db)):
    img = get_image_or_404(db, image_id)
    project = img.project
    try:
        used, created, latency = services.suggest_for_image(
            db, project, img, body.label_ids, body.model, body.threshold, body.replace_pending
        )
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return schemas.SuggestOut(model=used, created=created, latency_ms=round(latency, 1))


@router.post("/api/images/{image_id}/prepare")
def prepare(image_id: int, db: Session = Depends(get_db)):
    img = get_image_or_404(db, image_id)
    try:
        ms = services.prepare_image(img)
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"latency_ms": round(ms, 1)}


@router.post("/api/images/{image_id}/segment", response_model=schemas.SegmentOut)
def segment(image_id: int, body: schemas.SegmentIn, db: Session = Depends(get_db)):
    """Interactive SAM: positive/negative clicks and/or a box -> one mask.

    preview=True returns the geometry only (used while the user is still clicking);
    otherwise a new annotation is created, or `annotation_id` is refined in place.
    """
    img = get_image_or_404(db, image_id)
    lab = db.get(Label, body.label_id)
    if lab is None or lab.project_id != img.project_id:
        raise HTTPException(422, "Label does not belong to this project")
    if not body.points and body.box is None:
        raise HTTPException(422, "Give at least one click or a box")
    points = [(p.x, p.y, p.positive) for p in body.points]
    try:
        polys, score, latency = services.segment_interactive(img, points, body.box)
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    if not polys:
        raise HTTPException(422, "The model returned an empty mask; try another click")
    bbox = services.geo.polygons_bbox(polys)
    if body.preview:
        return schemas.SegmentOut(segmentation=polys, bbox=bbox, score=score, latency_ms=round(latency, 1))
    if body.annotation_id is not None:
        ann = db.get(Annotation, body.annotation_id)
        if ann is None or ann.image_id != img.id:
            raise HTTPException(404, "Annotation not found on this image")
        services.apply_geometry(ann, polys, img)
        ann.label_id = lab.id
        services.record_correction(ann)
    else:
        ann = Annotation(image_id=img.id, label_id=lab.id, kind="polygon", source="sam2", score=round(score, 4), status="accepted")
        services.apply_geometry(ann, polys, img)
        services.remember_original(ann)
        db.add(ann)
    services.touch_image(img)
    db.commit()
    db.refresh(ann)
    return schemas.SegmentOut(segmentation=ann.segmentation, bbox=ann.bbox, score=score, latency_ms=round(latency, 1), annotation=ann)


# ---- background jobs ------------------------------------------------------------------------------
@router.post("/api/projects/{project_id}/jobs/suggest-all", response_model=schemas.JobOut)
def suggest_all(project_id: int, model: str | None = None, threshold: float = 0.3, db: Session = Depends(get_db)):
    get_project_or_404(db, project_id)
    from ..config import get_settings

    if get_settings().study_mode:
        raise HTTPException(409, "Pre-labelling is disabled in study mode (AI time must be inside the timed session)")
    return enqueue(db, project_id, "suggest_all", job_suggest_all, QUEUE_DEFAULT, model=model, threshold=threshold)


@router.post("/api/projects/{project_id}/jobs/score", response_model=schemas.JobOut)
def score_images(project_id: int, model: str | None = None, db: Session = Depends(get_db)):
    get_project_or_404(db, project_id)
    return enqueue(db, project_id, "score_uncertainty", job_score_uncertainty, QUEUE_DEFAULT, model=model)


@router.post("/api/projects/{project_id}/jobs/compare-models", response_model=schemas.JobOut)
def compare_models(project_id: int, max_images: int = 20, db: Session = Depends(get_db)):
    """Which AI works best on THIS project's reviewed images? Runs as a background job."""
    get_project_or_404(db, project_id)
    if not 1 <= max_images <= 200:
        raise HTTPException(422, "max_images must be between 1 and 200")
    return enqueue(db, project_id, "compare_models", job_compare_models, QUEUE_DEFAULT, max_images=max_images)


@router.get("/api/projects/{project_id}/jobs", response_model=list[schemas.JobOut])
def list_jobs(project_id: int, db: Session = Depends(get_db)):
    return db.scalars(select(Job).where(Job.project_id == project_id).order_by(Job.id.desc()).limit(20)).all()


@router.get("/api/jobs/{job_id}", response_model=schemas.JobOut)
def get_job(job_id: int, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


# ---- training -------------------------------------------------------------------------------------
@router.post("/api/projects/{project_id}/train", response_model=schemas.JobOut)
def train(project_id: int, body: schemas.TrainIn, db: Session = Depends(get_db)):
    project = get_project_or_404(db, project_id)
    samples, _ = services.training_samples(db, project)
    if len(samples) < 2:
        raise HTTPException(422, "Mark at least 2 images as done before training (5+ recommended)")
    last = db.scalar(select(func.max(ModelVersion.version)).where(ModelVersion.project_id == project_id)) or 0
    mv = ModelVersion(project_id=project_id, version=last + 1, status="queued", params=body.model_dump())
    db.add(mv)
    db.commit()
    db.refresh(mv)
    return enqueue(
        db, project_id, "train", job_train, QUEUE_TRAINING,
        model_version_id=mv.id, epochs=body.epochs, lr=body.lr, batch_size=body.batch_size, val_fraction=body.val_fraction,
    )


@router.get("/api/projects/{project_id}/models", response_model=list[schemas.ModelVersionOut])
def list_models(project_id: int, db: Session = Depends(get_db)):
    return db.scalars(select(ModelVersion).where(ModelVersion.project_id == project_id).order_by(ModelVersion.version.desc())).all()
