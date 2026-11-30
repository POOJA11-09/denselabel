from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import schemas, storage
from ..db import get_db
from ..models import Annotation, Image
from .projects import get_project_or_404

router = APIRouter(tags=["images"])


def get_image_or_404(db: Session, image_id: int) -> Image:
    img = db.get(Image, image_id)
    if img is None:
        raise HTTPException(404, "Image not found")
    return img


def _image_out(img: Image, counts: dict[int, tuple[int, int]]) -> schemas.ImageOut:
    acc, pend = counts.get(img.id, (0, 0))
    return schemas.ImageOut(
        id=img.id, project_id=img.project_id, file_name=img.file_name, width=img.width, height=img.height,
        status=img.status, uncertainty=img.uncertainty, annotation_count=acc, pending_count=pend,
    )


def _counts(db: Session, project_id: int) -> dict[int, tuple[int, int]]:
    rows = db.execute(
        select(Annotation.image_id, Annotation.status, func.count(Annotation.id))
        .join(Image, Annotation.image_id == Image.id)
        .where(Image.project_id == project_id)
        .group_by(Annotation.image_id, Annotation.status)
    ).all()
    out: dict[int, list[int]] = {}
    for image_id, status, n in rows:
        entry = out.setdefault(image_id, [0, 0])
        if status == "accepted":
            entry[0] = n
        elif status == "pending":
            entry[1] = n
    return {k: (v[0], v[1]) for k, v in out.items()}


def _ordered(db: Session, project_id: int, order: str) -> list[Image]:
    q = select(Image).where(Image.project_id == project_id)
    if order == "uncertainty":
        # most informative first; images never scored go last
        q = q.order_by(Image.uncertainty.is_(None), Image.uncertainty.desc(), Image.id)
    else:
        q = q.order_by(Image.id)
    return list(db.scalars(q).all())


@router.get("/api/projects/{project_id}/images", response_model=list[schemas.ImageOut])
def list_images(project_id: int, order: str = Query("id", pattern="^(id|uncertainty)$"), db: Session = Depends(get_db)):
    get_project_or_404(db, project_id)
    counts = _counts(db, project_id)
    return [_image_out(img, counts) for img in _ordered(db, project_id, order)]


@router.post("/api/projects/{project_id}/images", response_model=list[schemas.ImageOut], status_code=201)
async def upload_images(project_id: int, files: list[UploadFile] = File(...), db: Session = Depends(get_db)):
    get_project_or_404(db, project_id)
    created, errors = [], []
    for f in files:
        data = await f.read()
        try:
            rel, w, h = storage.save_image(project_id, f.filename or "image.jpg", data)
        except storage.InvalidImage as exc:
            errors.append(f"{f.filename}: {exc}")
            continue
        img = Image(project_id=project_id, file_name=f.filename or rel, storage_path=rel, width=w, height=h)
        db.add(img)
        created.append(img)
    if not created and errors:
        raise HTTPException(422, "; ".join(errors))
    db.commit()
    return [_image_out(img, {}) for img in created]


@router.get("/api/images/{image_id}", response_model=schemas.ImageOut)
def get_image(image_id: int, db: Session = Depends(get_db)):
    img = get_image_or_404(db, image_id)
    return _image_out(img, _counts(db, img.project_id))


@router.get("/api/images/{image_id}/file")
def image_file(image_id: int, db: Session = Depends(get_db)):
    img = get_image_or_404(db, image_id)
    return FileResponse(storage.image_abspath(img.storage_path), headers={"Cache-Control": "max-age=86400"})


@router.get("/api/images/{image_id}/thumb")
def image_thumb(image_id: int, db: Session = Depends(get_db)):
    img = get_image_or_404(db, image_id)
    return FileResponse(storage.thumb_abspath(img.storage_path), headers={"Cache-Control": "max-age=86400"})


@router.patch("/api/images/{image_id}", response_model=schemas.ImageOut)
def update_image(image_id: int, body: schemas.ImageUpdate, db: Session = Depends(get_db)):
    img = get_image_or_404(db, image_id)
    if body.status is not None:
        if body.status == "done" and any(a.status == "pending" for a in img.annotations):
            raise HTTPException(409, "Review all AI proposals (accept or reject) before marking the image as done")
        img.status = body.status
    db.commit()
    return _image_out(img, _counts(db, img.project_id))


@router.delete("/api/images/{image_id}", status_code=204)
def delete_image(image_id: int, db: Session = Depends(get_db)):
    img = get_image_or_404(db, image_id)
    path = img.storage_path
    db.delete(img)
    db.commit()
    storage.delete_image_files(path)
    return Response(status_code=204)


@router.get("/api/images/{image_id}/neighbors")
def neighbors(image_id: int, order: str = Query("id", pattern="^(id|uncertainty)$"), db: Session = Depends(get_db)):
    """Previous/next image ids in the chosen order, plus the next image that is not done."""
    img = get_image_or_404(db, image_id)
    ids = [i.id for i in _ordered(db, img.project_id, order)]
    statuses = {i.id: i.status for i in _ordered(db, img.project_id, order)}
    pos = ids.index(image_id)
    next_todo = next((i for i in ids[pos + 1:] + ids[:pos] if statuses[i] != "done"), None)
    return {
        "prev": ids[pos - 1] if pos > 0 else None,
        "next": ids[pos + 1] if pos + 1 < len(ids) else None,
        "next_todo": next_todo,
        "position": pos + 1,
        "total": len(ids),
    }
