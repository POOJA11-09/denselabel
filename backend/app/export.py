"""Dataset export: COCO instance segmentation and YOLO segmentation, bundled with the images.

The ZIP layout is:
    images/<file_name>              original images (names de-duplicated)
    annotations/instances.json      COCO (polygons; RLE variant optional)
    labels/<stem>.txt               YOLO-seg: class x1 y1 x2 y2 ... (normalised)
    data.yaml                       YOLO dataset config (images/ and labels/ are siblings)
    README.md                       dataset card (counts, label sources, provenance)
"""
from __future__ import annotations

import io
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import geometry as geo
from . import storage
from .models import Image, Project


def _unique_names(images: list[Image]) -> dict[int, str]:
    seen: Counter = Counter()
    out = {}
    for img in images:
        name = Path(img.file_name).name or f"image_{img.id}.jpg"
        stem, suffix = Path(name).stem, Path(storage.image_abspath(img.storage_path)).suffix
        candidate = f"{stem}{suffix}"
        seen[candidate] += 1
        if seen[candidate] > 1:
            candidate = f"{stem}_{seen[candidate]}{suffix}"
        out[img.id] = candidate
    return out


def build_coco(db: Session, project: Project, only_done: bool = True, use_rle: bool = False) -> tuple[dict, list[Image], dict[int, str]]:
    q = select(Image).where(Image.project_id == project.id)
    if only_done:
        q = q.where(Image.status == "done")
    images = db.scalars(q.order_by(Image.id)).all()
    names = _unique_names(images)
    cat_ids = {lab.id: i + 1 for i, lab in enumerate(project.labels)}
    coco = {
        "info": {
            "description": f"{project.name} - exported from DenseLabel",
            "date_created": datetime.now(timezone.utc).isoformat(),
            "version": "1.0",
        },
        "licenses": [],
        "categories": [{"id": cat_ids[lab.id], "name": lab.name, "supercategory": "object"} for lab in project.labels],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    for img_idx, img in enumerate(images, start=1):
        coco["images"].append({"id": img_idx, "file_name": names[img.id], "width": img.width, "height": img.height})
        for a in img.annotations:
            if a.status != "accepted" or not a.segmentation or a.label_id not in cat_ids:
                continue
            if use_rle:
                seg = geo.mask_to_rle(geo.polygons_to_mask(a.segmentation, img.height, img.width))
            else:
                seg = a.segmentation
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": cat_ids[a.label_id],
                    "segmentation": seg,
                    "area": round(float(a.area), 2),
                    "bbox": [round(v, 2) for v in a.bbox],
                    "iscrowd": 0,
                    # provenance - not part of the COCO standard but ignored by COCO readers
                    "attributes": {"source": a.source, "edited": a.edited, "kind": a.kind},
                }
            )
            ann_id += 1
    return coco, images, names


def yolo_lines(coco: dict) -> dict[int, list[str]]:
    sizes = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    out: dict[int, list[str]] = {im["id"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        w, h = sizes[a["image_id"]]
        seg = a["segmentation"]
        if isinstance(seg, dict):  # RLE -> polygon
            seg = geo.mask_to_polygons(geo.rle_to_mask(seg))
        if not seg:
            continue
        poly = max(seg, key=len)  # YOLO-seg supports one polygon per object: keep the largest part
        coords = " ".join(f"{(v / w if i % 2 == 0 else v / h):.6f}" for i, v in enumerate(poly))
        out[a["image_id"]].append(f"{a['category_id'] - 1} {coords}")
    return out


def dataset_card(project: Project, coco: dict) -> str:
    sources = Counter(a["attributes"]["source"] for a in coco["annotations"])
    edited = sum(1 for a in coco["annotations"] if a["attributes"]["edited"])
    per_cat = Counter(a["category_id"] for a in coco["annotations"])
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    lines = [
        f"# {project.name}",
        "",
        "Annotated with **DenseLabel** (AI-assisted, human-reviewed). Every annotation in this export",
        "was created or accepted by a human annotator in the DenseLabel editor.",
        "",
        f"- Images: {len(coco['images'])}",
        f"- Instances: {len(coco['annotations'])}",
        f"- Exported: {coco['info']['date_created']}",
        "",
        "## Instances per class",
        *[f"- {cats[k]}: {v}" for k, v in sorted(per_cat.items())],
        "",
        "## How the annotations were created",
        *[f"- source `{k}`: {v}" for k, v in sorted(sources.items())],
        f"- AI proposals edited by the annotator before acceptance: {edited}",
        "",
        "`manual` = drawn by hand; `sam3`/`maskrcnn_*` = AI proposal accepted (possibly edited);",
        "`sam2` = created interactively with clicks.",
        "",
        "## Formats",
        "- `annotations/instances.json`: COCO instance segmentation (polygons, absolute pixels).",
        "- `labels/` + `data.yaml`: YOLO segmentation format (one polygon per instance, normalised).",
        "",
        f"## Description\n{project.description or '-'}",
        "",
    ]
    return "\n".join(lines)


def export_zip(db: Session, project: Project, only_done: bool = True, use_rle: bool = False) -> bytes:
    coco, images, names = build_coco(db, project, only_done=only_done, use_rle=use_rle)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for img in images:
            zf.write(storage.image_abspath(img.storage_path), f"images/{names[img.id]}")
        zf.writestr("annotations/instances.json", json.dumps(coco))
        lines = yolo_lines(coco)
        for im in coco["images"]:
            zf.writestr(f"labels/{Path(im['file_name']).stem}.txt", "\n".join(lines[im["id"]]) + ("\n" if lines[im["id"]] else ""))
        names_yaml = "\n".join(f"  {c['id'] - 1}: {c['name']}" for c in coco["categories"])
        zf.writestr("data.yaml", f"path: .\ntrain: images\nval: images\nnames:\n{names_yaml}\n")
        zf.writestr("README.md", dataset_card(project, coco))
    return buf.getvalue()
