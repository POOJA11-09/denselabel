"""Interaction logging and project statistics.

The editor opens a session when an image is opened, streams events in small batches and closes
the session with active time (idle gaps > 30 s excluded) and wall-clock time. Counters are
derived server-side from the events so that the numbers in the report can be recomputed.
"""
import csv
import io
import statistics
from collections import Counter
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import schemas
from ..db import get_db
from ..models import Annotation, AnnotationSession, Event, Image
from .images import get_image_or_404
from .projects import get_project_or_404

router = APIRouter(tags=["telemetry"])

# Counted interactions = deliberate user actions. Every action is logged exactly once by the editor:
#   canvas_action  annotation gestures on the image (polygon point, box/SAM drag, SAM click, brush
#                  stroke, selecting an object, moving/inserting/deleting a vertex)
#   ui_action      buttons/controls in the toolbar and review panel (AI Suggest, Accept, Reject, ...)
#   key_action     keyboard shortcuts
# NOT counted: nav (previous/next image), view (zoom, pan, fit) and semantic detail events
# (ai_suggest, accept, reject, ...) which only describe WHAT an action did.
# "click"/"key" are the event names of the first version (canvas mouse-downs incl. pans) and are
# still counted for old sessions.
CANVAS_EVENTS = {"canvas_action", "click"}
UI_EVENTS = {"ui_action"}
KEY_EVENTS = {"key_action", "key"}
AI_WAIT_EVENTS = {"ai_suggest", "sam_click", "sam_commit"}


@router.post("/api/sessions", response_model=schemas.SessionOut, status_code=201)
def start_session(body: schemas.SessionStartIn, db: Session = Depends(get_db)):
    get_image_or_404(db, body.image_id)
    s = AnnotationSession(image_id=body.image_id, participant=body.participant.strip(), mode=body.mode)
    db.add(s)
    db.commit()
    db.refresh(s)
    return s


@router.post("/api/sessions/{session_id}/events", status_code=204)
def add_events(session_id: int, body: schemas.EventsIn, db: Session = Depends(get_db)):
    s = db.get(AnnotationSession, session_id)
    if s is None:
        raise HTTPException(404, "Session not found")
    for e in body.events[:1000]:
        db.add(Event(session_id=s.id, t_ms=e.t_ms, type=e.type[:40], payload=e.payload))
    db.commit()


def compute_counters(events: list[Event]) -> dict:
    types = Counter(e.type for e in events)
    vertices = sum(int(e.payload.get("vertices", 0)) for e in events if e.type == "polygon_complete")
    latencies = [float(e.payload["latency_ms"]) for e in events if "latency_ms" in (e.payload or {})]
    ai_wait_ms = sum(float(e.payload.get("latency_ms", 0)) for e in events if e.type in AI_WAIT_EVENTS)
    configs = [e for e in sorted(events, key=lambda e: e.t_ms) if e.type == "config"]
    cfg = dict(configs[0].payload) if configs else {}
    counters = {
        "canvas_actions": sum(types[t] for t in CANVAS_EVENTS),
        "ui_actions": sum(types[t] for t in UI_EVENTS),
        "key_actions": sum(types[t] for t in KEY_EVENTS),
        "nav_actions": types["nav"],
        "view_actions": types["view"],
        "vertices": vertices,
        "ai_wait_seconds": round(ai_wait_ms / 1000, 3),
        "config": cfg,
        "config_changes": types["config_change"],
        "events": dict(types),
    }
    counters["interactions"] = counters["canvas_actions"] + counters["ui_actions"] + counters["key_actions"]
    # kept for backwards compatibility with the first CSV format
    counters["clicks"] = counters["canvas_actions"] + counters["ui_actions"]
    counters["keys"] = counters["key_actions"]
    if latencies:
        counters["ai_latency_ms_median"] = statistics.median(latencies)
    return counters


@router.post("/api/sessions/{session_id}/end", response_model=schemas.SessionOut)
def end_session(session_id: int, body: schemas.SessionEndIn, db: Session = Depends(get_db)):
    s = db.get(AnnotationSession, session_id)
    if s is None:
        raise HTTPException(404, "Session not found")
    events = db.scalars(select(Event).where(Event.session_id == s.id)).all()
    s.counters = {**compute_counters(events), "final_annotations": body.final_annotations,
                  "telemetry_errors": body.telemetry_errors}
    s.active_seconds = round(body.active_seconds, 2)
    s.wall_seconds = round(body.wall_seconds, 2)
    if body.participant is not None:
        s.participant = body.participant.strip()
    s.ended_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(s)
    return s


def _project_sessions(db: Session, project_id: int) -> list[tuple[AnnotationSession, Image]]:
    return db.execute(
        select(AnnotationSession, Image)
        .join(Image, AnnotationSession.image_id == Image.id)
        .where(Image.project_id == project_id, AnnotationSession.ended_at.is_not(None))
        .order_by(AnnotationSession.id)
    ).all()


@router.get("/api/projects/{project_id}/sessions.csv")
def sessions_csv(project_id: int, db: Session = Depends(get_db)):
    get_project_or_404(db, project_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([
        "session_id", "image_id", "file_name", "participant", "mode", "started_at", "active_seconds",
        "wall_seconds", "interactions", "clicks", "keys", "vertices", "final_annotations",
        "ai_suggest", "accept", "reject", "sam_click", "refine", "edit_vertex", "brush", "undo",
        "canvas_actions", "ui_actions", "key_actions", "nav_actions", "ai_wait_seconds",
        "cfg_model", "cfg_threshold", "cfg_one_click", "config_changes", "telemetry_errors",
    ])
    for s, img in _project_sessions(db, project_id):
        c = s.counters or {}
        ev = c.get("events", {})
        cfg = c.get("config", {})
        w.writerow([
            s.id, img.id, img.file_name, s.participant, s.mode, s.started_at.isoformat(), s.active_seconds,
            s.wall_seconds, c.get("interactions", 0), c.get("clicks", 0), c.get("keys", 0), c.get("vertices", 0),
            c.get("final_annotations", 0), ev.get("ai_suggest", 0), ev.get("accept", 0) + ev.get("accept_all", 0),
            ev.get("reject", 0), ev.get("sam_click", 0) + ev.get("sam_commit", 0), ev.get("sam_refine", 0), ev.get("edit_vertex", 0),
            ev.get("brush_stroke", 0), ev.get("undo", 0),
            c.get("canvas_actions", 0), c.get("ui_actions", 0), c.get("key_actions", 0), c.get("nav_actions", 0),
            c.get("ai_wait_seconds", 0), cfg.get("model", ""), cfg.get("threshold", ""), cfg.get("one_click", ""),
            c.get("config_changes", 0), c.get("telemetry_errors", 0),
        ])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="sessions_project{project_id}.csv"'})


@router.get("/api/projects/{project_id}/events.csv")
def events_csv(project_id: int, db: Session = Depends(get_db)):
    get_project_or_404(db, project_id)
    rows = db.execute(
        select(Event, AnnotationSession)
        .join(AnnotationSession, Event.session_id == AnnotationSession.id)
        .join(Image, AnnotationSession.image_id == Image.id)
        .where(Image.project_id == project_id)
        .order_by(Event.session_id, Event.t_ms)
    ).all()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["session_id", "image_id", "participant", "mode", "t_ms", "type", "payload"])
    import json

    for e, s in rows:
        w.writerow([s.id, s.image_id, s.participant, s.mode, e.t_ms, e.type, json.dumps(e.payload)])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="events_project{project_id}.csv"'})


@router.get("/api/projects/{project_id}/stats")
def project_stats(project_id: int, db: Session = Depends(get_db)):
    """Live numbers for the Stats page: how useful were the AI proposals, and how long did
    images take with and without assistance."""
    get_project_or_404(db, project_id)
    anns = db.scalars(
        select(Annotation).join(Image, Annotation.image_id == Image.id).where(Image.project_id == project_id)
    ).all()
    ai = [a for a in anns if a.source in ("sam3", "maskrcnn_coco", "maskrcnn_project")]
    reviewed = [a for a in ai if a.status != "pending"]
    acc_unedited = sum(1 for a in reviewed if a.status == "accepted" and not a.edited)
    acc_edited = sum(1 for a in reviewed if a.status == "accepted" and a.edited)
    rejected = sum(1 for a in reviewed if a.status == "rejected")
    final = [a for a in anns if a.status == "accepted"]
    by_source = Counter(a.source for a in final)

    sessions = _project_sessions(db, project_id)
    modes: dict[str, dict] = {}
    for mode in ("manual", "assisted"):
        ss = [s for s, _ in sessions if s.mode == mode and s.active_seconds > 0]
        if not ss:
            continue
        per_obj = [s.active_seconds / s.counters.get("final_annotations") for s in ss if s.counters.get("final_annotations")]
        modes[mode] = {
            "sessions": len(ss),
            "median_active_seconds": round(statistics.median(s.active_seconds for s in ss), 1),
            "median_interactions": statistics.median(s.counters.get("interactions", 0) for s in ss),
            "median_seconds_per_object": round(statistics.median(per_obj), 2) if per_obj else None,
        }
    saving = None
    if "manual" in modes and "assisted" in modes and modes["manual"]["median_seconds_per_object"] and modes["assisted"]["median_seconds_per_object"]:
        m, a = modes["manual"]["median_seconds_per_object"], modes["assisted"]["median_seconds_per_object"]
        saving = round((m - a) / m * 100, 1)
    return {
        "ai_proposals": {
            "total": len(ai),
            "pending": len(ai) - len(reviewed),
            "accepted_unedited": acc_unedited,
            "accepted_edited": acc_edited,
            "rejected": rejected,
            "acceptance_rate": round((acc_unedited + acc_edited) / len(reviewed), 3) if reviewed else None,
            "unedited_rate": round(acc_unedited / len(reviewed), 3) if reviewed else None,
        },
        "final_annotations_by_source": dict(by_source),
        "sessions": modes,
        "time_saved_per_object_percent": saving,
    }
