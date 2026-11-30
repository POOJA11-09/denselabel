"""SQLAlchemy ORM models.

Design notes
- Annotations are never hard-deleted when they come from a model: rejected AI proposals are kept
  with status="rejected" so the acceptance rate of the assistant can be analysed later.
- `source` records who created the geometry (manual / sam3 / sam2 / maskrcnn ...) and `edited`
  records whether a human changed an AI proposal before accepting it.
- Every annotation session (one person working on one image) is stored with its mode
  (manual or assisted) and interaction counters: this is the raw data for the effort study.
"""
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Which model the "AI Suggest" button uses: "sam3", "maskrcnn_coco" or "maskrcnn_project".
    suggest_model: Mapped[str] = mapped_column(String(50), default="auto")
    active_model_version_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    labels: Mapped[list["Label"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="Label.id"
    )
    images: Mapped[list["Image"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="Image.id"
    )


class Label(Base):
    __tablename__ = "labels"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    color: Mapped[str] = mapped_column(String(16), default="#e6194b")
    # Text prompt sent to the open-vocabulary model. Defaults to the label name.
    prompt: Mapped[str] = mapped_column(String(200), default="")

    project: Mapped[Project] = relationship(back_populates="labels")


class Image(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    file_name: Mapped[str] = mapped_column(String(300))  # original name, used in exports
    storage_path: Mapped[str] = mapped_column(String(500))  # relative to data_dir
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    # unlabeled -> in_progress -> done
    status: Mapped[str] = mapped_column(String(20), default="unlabeled", index=True)
    # Uncertainty score from the active-learning job (higher = more informative to label next).
    uncertainty: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    project: Mapped[Project] = relationship(back_populates="images")
    annotations: Mapped[list["Annotation"]] = relationship(
        back_populates="image", cascade="all, delete-orphan", order_by="Annotation.id"
    )


class Annotation(Base):
    __tablename__ = "annotations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    label_id: Mapped[int] = mapped_column(ForeignKey("labels.id", ondelete="CASCADE"), index=True)
    # COCO-style polygons: list of flat [x1, y1, x2, y2, ...] lists (absolute pixel coordinates).
    segmentation: Mapped[list] = mapped_column(JSON, default=list)
    bbox: Mapped[list] = mapped_column(JSON, default=list)  # [x, y, w, h]
    area: Mapped[float] = mapped_column(Float, default=0.0)
    kind: Mapped[str] = mapped_column(String(20), default="polygon")  # polygon | box
    source: Mapped[str] = mapped_column(String(30), default="manual")
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # accepted | pending (AI proposal not reviewed yet) | rejected
    status: Mapped[str] = mapped_column(String(20), default="accepted", index=True)
    edited: Mapped[bool] = mapped_column(Boolean, default=False)
    # ---- provenance of AI annotations (docs/PROVENANCE.md) ----------------------------------------
    # The geometry and label exactly as the AI proposed them. Never changed afterwards, so the
    # human correction can be measured (IoU original vs final). NULL for manual annotations.
    original_segmentation: Mapped[list | None] = mapped_column(JSON, nullable=True)
    original_label_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # project model version that produced the proposal (maskrcnn_project), else NULL
    model_version_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # number of human edits of geometry or label (refine, vertex edit, brush, label change)
    corrections: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    # why an AI annotation is rejected: "user" (deleted/rejected) | "below_threshold" (hidden, never shown)
    rejected_reason: Mapped[str | None] = mapped_column(String(30), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    image: Mapped[Image] = relationship(back_populates="annotations")


class AnnotationSession(Base):
    """One person annotating one image in one mode. Raw data for the manual-vs-assisted study."""

    __tablename__ = "annotation_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    participant: Mapped[str] = mapped_column(String(100), default="")
    mode: Mapped[str] = mapped_column(String(20), default="assisted")  # manual | assisted
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    active_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    wall_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    counters: Mapped[dict] = mapped_column(JSON, default=dict)


class Event(Base):
    """Fine-grained interaction log (every click, accept, reject, refinement...)."""

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("annotation_sessions.id", ondelete="CASCADE"), index=True
    )
    t_ms: Mapped[int] = mapped_column(Integer)  # milliseconds since session start
    type: Mapped[str] = mapped_column(String(40))
    payload: Mapped[dict] = mapped_column(JSON, default=dict)


class ModelVersion(Base):
    """A Mask R-CNN fine-tuned on the accepted annotations of a project."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued|running|done|failed
    weights_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    label_ids: Mapped[list] = mapped_column(JSON, default=list)  # class index i+1 -> label id
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    log: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Job(Base):
    """Status of a background job (batch pre-annotation, training, uncertainty scoring)."""

    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    type: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
