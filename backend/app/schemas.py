"""Pydantic request/response schemas."""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---- labels / projects -----------------------------------------------------------------------
class LabelIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    color: str = "#e6194b"
    prompt: str = ""


class LabelOut(ORM):
    id: int
    name: str
    color: str
    prompt: str


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    labels: list[LabelIn] = []


class ProjectUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    suggest_model: str | None = None
    active_model_version_id: int | None = None


class ProjectOut(ORM):
    id: int
    name: str
    description: str
    created_at: datetime
    suggest_model: str
    active_model_version_id: int | None
    labels: list[LabelOut]


class ProjectSummary(ProjectOut):
    image_count: int = 0
    done_count: int = 0
    annotation_count: int = 0


# ---- images ----------------------------------------------------------------------------------
class ImageOut(ORM):
    id: int
    project_id: int
    file_name: str
    width: int
    height: int
    status: str
    uncertainty: float | None
    annotation_count: int = 0
    pending_count: int = 0


class ImageUpdate(BaseModel):
    status: str | None = Field(default=None, pattern="^(unlabeled|in_progress|done)$")


# ---- annotations -----------------------------------------------------------------------------
class AnnotationIn(BaseModel):
    label_id: int
    segmentation: list[list[float]] = []
    bbox: list[float] | None = None  # used when kind == "box" and no polygon is given
    kind: str = Field(default="polygon", pattern="^(polygon|box)$")
    source: str = "manual"
    score: float | None = None
    status: str = Field(default="accepted", pattern="^(accepted|pending|rejected)$")
    edited: bool = False


class AnnotationUpdate(BaseModel):
    label_id: int | None = None
    segmentation: list[list[float]] | None = None
    bbox: list[float] | None = None
    status: str | None = Field(default=None, pattern="^(accepted|pending|rejected)$")
    edited: bool | None = None


class AnnotationOut(ORM):
    id: int
    image_id: int
    label_id: int
    segmentation: list[list[float]]
    bbox: list[float]
    area: float
    kind: str
    source: str
    score: float | None
    status: str
    edited: bool


class BulkStatusIn(BaseModel):
    annotation_ids: list[int]
    status: str = Field(pattern="^(accepted|pending|rejected)$")
    # why: "user" (person rejected them) or "below_threshold" (hidden proposals rejected at Done)
    reason: str = Field(default="user", pattern="^(user|below_threshold)$")


class MaskIn(BaseModel):
    """A binary mask painted in the browser (brush tool), PNG encoded as base64 data URL."""

    png_base64: str


# ---- AI ----------------------------------------------------------------------------------------
class SuggestIn(BaseModel):
    label_ids: list[int] | None = None  # default: all labels of the project
    model: str | None = None  # override project default
    threshold: float = 0.3
    replace_pending: bool = True


class SuggestOut(BaseModel):
    model: str
    created: list[AnnotationOut]
    latency_ms: float


class Point(BaseModel):
    x: float
    y: float
    positive: bool = True


class SegmentIn(BaseModel):
    """Interactive prompt for SAM: clicks and/or a box. Optionally refine an existing annotation."""

    label_id: int
    points: list[Point] = []
    box: list[float] | None = None  # [x0, y0, x1, y1]
    annotation_id: int | None = None  # if set, replace this annotation's geometry
    preview: bool = False  # if True, return geometry without saving


class SegmentOut(BaseModel):
    segmentation: list[list[float]]
    bbox: list[float]
    score: float
    latency_ms: float
    annotation: AnnotationOut | None = None


class ModelStatus(BaseModel):
    device: str
    models: dict[str, dict]


# ---- telemetry -------------------------------------------------------------------------------
class SessionStartIn(BaseModel):
    image_id: int
    participant: str = ""
    mode: str = Field(default="assisted", pattern="^(manual|assisted)$")


class SessionOut(ORM):
    id: int
    image_id: int
    participant: str
    mode: str
    started_at: datetime
    ended_at: datetime | None
    active_seconds: float
    wall_seconds: float
    counters: dict


class EventIn(BaseModel):
    t_ms: int
    type: str
    payload: dict = {}


class EventsIn(BaseModel):
    events: list[EventIn]


class SessionEndIn(BaseModel):
    active_seconds: float
    wall_seconds: float
    final_annotations: int = 0
    participant: str | None = None
    telemetry_errors: int = 0  # event batches that could not be saved (session is then excluded)


# ---- jobs / training -------------------------------------------------------------------------
class JobOut(ORM):
    id: int
    project_id: int
    type: str
    status: str
    progress: float
    message: str
    result: dict
    created_at: datetime
    finished_at: datetime | None


class TrainIn(BaseModel):
    epochs: int = Field(default=12, ge=1, le=200)
    lr: float = 0.005
    batch_size: int = Field(default=2, ge=1, le=16)
    val_fraction: float = Field(default=0.15, ge=0.0, le=0.5)


class ModelVersionOut(ORM):
    id: int
    project_id: int
    version: int
    status: str
    label_ids: list
    params: dict
    metrics: dict
    log: str
    created_at: datetime
    finished_at: datetime | None
