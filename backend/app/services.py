"""Business logic shared by API routes and background jobs."""
from __future__ import annotations

import base64
import io
import logging
import math
import time

import numpy as np
from PIL import Image as PILImage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import geometry as geo
from . import storage
from .ml.registry import get_registry
from .ml.types import InstancePrediction, ModelUnavailable
from .models import Annotation, Image, Label, ModelVersion, Project

log = logging.getLogger(__name__)

# Proposals that overlap an already accepted annotation this much are dropped, so that
# re-running "AI Suggest" on a half-finished image does not create duplicates.
DUPLICATE_IOU = 0.5
POLYGON_EPSILON = 0.5


# ---- annotation geometry -------------------------------------------------------------------------
def apply_geometry(ann: Annotation, segmentation: list[list[float]], image: Image) -> None:
    seg = geo.clip_polygons(segmentation, image.width, image.height)
    ann.segmentation = seg
    ann.bbox = geo.polygons_bbox(seg)
    ann.area = geo.polygons_area(seg, image.height, image.width)


def remember_original(ann: Annotation, model_version_id: int | None = None) -> None:
    """Store the AI proposal as it was generated (called once, when an AI annotation is created)."""
    ann.original_segmentation = [list(p) for p in ann.segmentation]
    ann.original_label_id = ann.label_id
    ann.model_version_id = model_version_id


def record_correction(ann: Annotation) -> None:
    """A human changed the geometry or label of an AI annotation."""
    if ann.source != "manual":
        ann.edited = True
        ann.corrections = (ann.corrections or 0) + 1


def annotation_mask(ann: Annotation, image: Image) -> np.ndarray:
    return geo.polygons_to_mask(ann.segmentation, image.height, image.width)


def decode_png_mask(data_url: str, width: int, height: int) -> np.ndarray:
    raw = data_url.split(",", 1)[1] if "," in data_url else data_url
    img = PILImage.open(io.BytesIO(base64.b64decode(raw)))
    if img.size != (width, height):
        img = img.resize((width, height), PILImage.NEAREST)
    arr = np.asarray(img.convert("RGBA"))
    # painted pixels: any non-transparent pixel
    return arr[..., 3] > 127


# ---- image status --------------------------------------------------------------------------------
def touch_image(image: Image) -> None:
    if image.status == "unlabeled":
        image.status = "in_progress"


# ---- suggestion (concept / detector models) ------------------------------------------------------
def resolve_suggest_model(project: Project, requested: str | None) -> str:
    reg = get_registry()
    choice = requested or project.suggest_model or "auto"
    if choice != "auto":
        return choice
    if reg.sam3_enabled():
        return "sam3"
    if project.active_model_version_id:
        return "maskrcnn_project"
    return "maskrcnn_coco"


def predict_instances(
    db: Session, project: Project, image: Image, labels: list[Label], model_name: str, threshold: float
) -> list[tuple[InstancePrediction, Label]]:
    reg = get_registry()
    pil = storage.load_rgb(image.storage_path)
    cache_key = ("img", image.id)
    if model_name == "sam3":
        prompts = [(lab.prompt or lab.name).strip() for lab in labels]
        preds = reg.get_sam3().predict(cache_key, pil, prompts, threshold=threshold)
        return [(p, labels[p.class_index]) for p in preds]
    if model_name == "maskrcnn_coco":
        from .ml.maskrcnn import coco_class_map

        names = [(lab.prompt or lab.name) for lab in labels]
        cmap = coco_class_map(names)
        if not cmap:
            raise ModelUnavailable(
                "None of the labels is a COCO category, so the zero-shot Mask R-CNN cannot help. "
                "Use SAM 3 or train a project model."
            )
        preds = reg.get_coco().predict(pil, cmap, threshold=threshold)
        return [(p, labels[p.class_index]) for p in preds]
    if model_name == "maskrcnn_project":
        mv = db.get(ModelVersion, project.active_model_version_id) if project.active_model_version_id else None
        if mv is None or mv.status != "done" or not mv.weights_path:
            raise ModelUnavailable("No trained project model is active. Train one on the Models page.")
        # model class i+1 was trained for label mv.label_ids[i]; map it to the position in `labels`
        cmap = {i + 1: idx for i, lid in enumerate(mv.label_ids) for idx, lab in enumerate(labels) if lab.id == lid}
        model = reg.get_project_model(mv.id, mv.weights_path, num_classes=len(mv.label_ids) + 1)
        preds = model.predict(pil, cmap, threshold=threshold)
        return [(p, labels[p.class_index]) for p in preds]
    raise ValueError(f"Unknown model '{model_name}'")


def suggest_for_image(
    db: Session,
    project: Project,
    image: Image,
    label_ids: list[int] | None,
    model_name: str | None,
    threshold: float,
    replace_pending: bool,
) -> tuple[str, list[Annotation], float]:
    labels = [lab for lab in project.labels if label_ids is None or lab.id in label_ids]
    if not labels:
        raise ValueError("Project has no labels")
    used = resolve_suggest_model(project, model_name)
    t0 = time.perf_counter()
    preds = predict_instances(db, project, image, labels, used, threshold)
    latency = (time.perf_counter() - t0) * 1000

    if replace_pending:
        for a in list(image.annotations):
            if a.status == "pending":
                db.delete(a)
        db.flush()
    accepted = [a for a in image.annotations if a.status == "accepted"]
    accepted_masks = [(a.label_id, annotation_mask(a, image)) for a in accepted]

    created: list[Annotation] = []
    for pred, label in sorted(preds, key=lambda x: -x[0].score):
        if any(lid == label.id and geo.mask_iou(m, pred.mask) >= DUPLICATE_IOU for lid, m in accepted_masks):
            continue
        polys = geo.mask_to_polygons(pred.mask, epsilon=POLYGON_EPSILON)
        if not polys:
            continue
        ann = Annotation(
            image_id=image.id,
            label_id=label.id,
            kind="polygon",
            source=used,
            score=round(pred.score, 4),
            status="pending",
        )
        apply_geometry(ann, polys, image)
        remember_original(ann, project.active_model_version_id if used == "maskrcnn_project" else None)
        db.add(ann)
        created.append(ann)
    touch_image(image)
    db.commit()
    for a in created:
        db.refresh(a)
    return used, created, latency


# ---- interactive segmentation (SAM 2.1) ----------------------------------------------------------
def segment_interactive(
    image: Image, points: list[tuple[float, float, bool]], box: list[float] | None
) -> tuple[list[list[float]], float, float]:
    reg = get_registry()
    pil = storage.load_rgb(image.storage_path)
    t0 = time.perf_counter()
    mask, score = reg.get_sam2().segment(("img", image.id), pil, points=points, box=box)
    latency = (time.perf_counter() - t0) * 1000
    polys = geo.mask_to_polygons(mask, epsilon=POLYGON_EPSILON)
    if len(polys) > 1:
        # keep the parts that contain a positive click, or the largest part
        polys = _select_parts(polys, points, image)
    return polys, score, latency


def _select_parts(polys: list[list[float]], points, image: Image) -> list[list[float]]:
    pos = [(x, y) for x, y, p in points if p]
    keep = []
    for poly in polys:
        m = geo.polygons_to_mask([poly], image.height, image.width)
        if any(0 <= int(y) < image.height and 0 <= int(x) < image.width and m[int(y), int(x)] for x, y in pos):
            keep.append(poly)
    if keep:
        return keep
    areas = [geo.polygons_area([p], image.height, image.width) for p in polys]
    largest = polys[int(np.argmax(areas))]
    # also keep parts that are at least 20% of the largest (e.g. an apple split by a twig)
    return [p for p, a in zip(polys, areas) if a >= 0.2 * max(areas)] or [largest]


def prepare_image(image: Image) -> float:
    """Pre-compute the SAM 2.1 embedding when the editor opens an image (first click is fast)."""
    reg = get_registry()
    pil = storage.load_rgb(image.storage_path)
    t0 = time.perf_counter()
    sam2 = reg.get_sam2()
    sam2.load()
    from .ml.runtime import inference_lock

    with inference_lock():
        sam2._embeddings(("img", image.id), pil)  # noqa: SLF001 - intentional cache warm-up
    return (time.perf_counter() - t0) * 1000


# ---- active learning -----------------------------------------------------------------------------
def binary_entropy(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def image_uncertainty(scores: list[float]) -> float:
    """Total binary entropy of detection scores.

    Detections with scores near 0.5 are the ones the model is unsure about; summing (instead of
    averaging) favours images with many ambiguous objects, which is where a human label teaches
    the model the most in dense scenes.
    """
    return float(sum(binary_entropy(s) for s in scores))


# ---- training data ---------------------------------------------------------------------------------
def training_samples(db: Session, project: Project) -> tuple[list, list[int]]:
    """Samples = images marked 'done' with their accepted annotations."""
    from .ml.maskrcnn import TrainSample

    label_ids = [lab.id for lab in project.labels]
    index = {lid: i + 1 for i, lid in enumerate(label_ids)}
    images = db.scalars(select(Image).where(Image.project_id == project.id, Image.status == "done")).all()
    samples = []
    for img in images:
        inst = [
            (a.segmentation, index[a.label_id])
            for a in img.annotations
            if a.status == "accepted" and a.label_id in index and a.segmentation
        ]
        samples.append(
            TrainSample(
                image_path=str(storage.image_abspath(img.storage_path)),
                height=img.height,
                width=img.width,
                instances=inst,
                image_id=img.id,
            )
        )
    return samples, label_ids


def project_counts(db: Session, project_id: int) -> dict:
    image_count = db.scalar(select(func.count(Image.id)).where(Image.project_id == project_id)) or 0
    done = db.scalar(select(func.count(Image.id)).where(Image.project_id == project_id, Image.status == "done")) or 0
    anns = (
        db.scalar(
            select(func.count(Annotation.id))
            .join(Image, Annotation.image_id == Image.id)
            .where(Image.project_id == project_id, Annotation.status == "accepted")
        )
        or 0
    )
    return {"image_count": image_count, "done_count": done, "annotation_count": anns}
