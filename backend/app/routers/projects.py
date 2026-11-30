import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import schemas, services, storage
from ..db import get_db
from ..export import export_zip
from ..models import Annotation, Image, Label, Project

router = APIRouter(prefix="/api/projects", tags=["projects"])

PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080"]


def get_project_or_404(db: Session, project_id: int) -> Project:
    p = db.get(Project, project_id)
    if p is None:
        raise HTTPException(404, "Project not found")
    return p


def _summary(db: Session, p: Project) -> schemas.ProjectSummary:
    return schemas.ProjectSummary(**schemas.ProjectOut.model_validate(p).model_dump(), **services.project_counts(db, p.id))


@router.get("", response_model=list[schemas.ProjectSummary])
def list_projects(db: Session = Depends(get_db)):
    return [_summary(db, p) for p in db.scalars(select(Project).order_by(Project.id.desc())).all()]


@router.post("", response_model=schemas.ProjectOut, status_code=201)
def create_project(body: schemas.ProjectIn, db: Session = Depends(get_db)):
    p = Project(name=body.name.strip(), description=body.description)
    for i, lab in enumerate(body.labels):
        p.labels.append(Label(name=lab.name.strip(), color=lab.color or PALETTE[i % len(PALETTE)], prompt=lab.prompt.strip()))
    db.add(p)
    db.commit()
    db.refresh(p)
    return p


@router.get("/{project_id}", response_model=schemas.ProjectSummary)
def get_project(project_id: int, db: Session = Depends(get_db)):
    return _summary(db, get_project_or_404(db, project_id))


@router.patch("/{project_id}", response_model=schemas.ProjectOut)
def update_project(project_id: int, body: schemas.ProjectUpdate, db: Session = Depends(get_db)):
    p = get_project_or_404(db, project_id)
    data = body.model_dump(exclude_unset=True)
    if "suggest_model" in data and data["suggest_model"] not in ("auto", "sam3", "maskrcnn_project", "maskrcnn_coco"):
        raise HTTPException(422, "Unknown model")
    for k, v in data.items():
        setattr(p, k, v)
    db.commit()
    db.refresh(p)
    return p


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: int, db: Session = Depends(get_db)):
    p = get_project_or_404(db, project_id)
    paths = [img.storage_path for img in p.images]
    db.delete(p)
    db.commit()
    for path in paths:
        storage.delete_image_files(path)
    return Response(status_code=204)


@router.post("/{project_id}/clone", response_model=schemas.ProjectOut, status_code=201)
def clone_project(project_id: int, name: str = Query(..., min_length=1), db: Session = Depends(get_db)):
    """Copy labels and images (without annotations). Used to give every study participant
    an identical, empty project."""
    src = get_project_or_404(db, project_id)
    dst = Project(name=name, description=src.description, suggest_model=src.suggest_model)
    for lab in src.labels:
        dst.labels.append(Label(name=lab.name, color=lab.color, prompt=lab.prompt))
    db.add(dst)
    db.flush()
    settings_dir = storage.image_abspath("")
    (settings_dir / str(dst.id)).mkdir(parents=True, exist_ok=True)
    for img in src.images:
        stem = uuid.uuid4().hex
        suffix = Path(img.storage_path).suffix
        rel = f"{dst.id}/{stem}{suffix}"
        shutil.copy2(storage.image_abspath(img.storage_path), storage.image_abspath(rel))
        shutil.copy2(storage.thumb_abspath(img.storage_path), storage.thumb_abspath(rel))
        dst.images.append(Image(file_name=img.file_name, storage_path=rel, width=img.width, height=img.height))
    db.commit()
    db.refresh(dst)
    return dst


# ---- labels ----------------------------------------------------------------------------------------
@router.post("/{project_id}/labels", response_model=schemas.LabelOut, status_code=201)
def add_label(project_id: int, body: schemas.LabelIn, db: Session = Depends(get_db)):
    p = get_project_or_404(db, project_id)
    if any(lab.name.lower() == body.name.strip().lower() for lab in p.labels):
        raise HTTPException(409, "Label already exists")
    lab = Label(project_id=p.id, name=body.name.strip(), color=body.color or PALETTE[len(p.labels) % len(PALETTE)], prompt=body.prompt.strip())
    db.add(lab)
    db.commit()
    db.refresh(lab)
    return lab


@router.patch("/{project_id}/labels/{label_id}", response_model=schemas.LabelOut)
def update_label(project_id: int, label_id: int, body: schemas.LabelIn, db: Session = Depends(get_db)):
    lab = db.get(Label, label_id)
    if lab is None or lab.project_id != project_id:
        raise HTTPException(404, "Label not found")
    lab.name, lab.color, lab.prompt = body.name.strip(), body.color, body.prompt.strip()
    db.commit()
    db.refresh(lab)
    return lab


@router.delete("/{project_id}/labels/{label_id}", status_code=204)
def delete_label(project_id: int, label_id: int, db: Session = Depends(get_db)):
    lab = db.get(Label, label_id)
    if lab is None or lab.project_id != project_id:
        raise HTTPException(404, "Label not found")
    used = db.scalar(select(Annotation.id).where(Annotation.label_id == label_id).limit(1))
    if used is not None:
        raise HTTPException(409, "Label is used by annotations; delete them first")
    db.delete(lab)
    db.commit()
    return Response(status_code=204)


# ---- export ----------------------------------------------------------------------------------------
@router.get("/{project_id}/export")
def export_project(
    project_id: int,
    only_done: bool = True,
    rle: bool = False,
    db: Session = Depends(get_db),
):
    p = get_project_or_404(db, project_id)
    data = export_zip(db, p, only_done=only_done, use_rle=rle)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in p.name) or "dataset"
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe}_coco_yolo.zip"'},
    )


@router.get("/{project_id}/export/coco.json")
def export_coco_json(project_id: int, only_done: bool = True, db: Session = Depends(get_db)):
    from ..export import build_coco

    coco, _, _ = build_coco(db, get_project_or_404(db, project_id), only_done=only_done)
    return coco
