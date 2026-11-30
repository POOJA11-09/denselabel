"""Background jobs (Redis + RQ): batch pre-annotation, model training, active-learning scoring.

Long-running work must not block the web server, and its progress must survive page reloads,
so each job has a row in the `jobs` table that the frontend polls.
"""
from __future__ import annotations

import logging
import traceback
from datetime import datetime, timezone

from sqlalchemy import select

from .config import get_settings
from .db import SessionLocal
from .models import Image, Job, ModelVersion, Project

log = logging.getLogger(__name__)

QUEUE_DEFAULT = "default"
QUEUE_TRAINING = "training"


def _now():
    return datetime.now(timezone.utc)


def enqueue(db, project_id: int, job_type: str, func, queue: str = QUEUE_DEFAULT, **kwargs) -> Job:
    job = Job(project_id=project_id, type=job_type, status="queued")
    db.add(job)
    db.commit()
    db.refresh(job)
    settings = get_settings()
    mode = "inline" if settings.jobs_inline else settings.jobs_mode
    if mode == "inline":
        func(job.id, **kwargs)
        db.refresh(job)
        return job
    if mode == "thread":
        import threading

        threading.Thread(target=func, args=(job.id,), kwargs=kwargs, daemon=True).start()
        return job
    from redis import Redis
    from rq import Queue

    q = Queue(queue, connection=Redis.from_url(settings.redis_url))
    q.enqueue(func, job.id, job_timeout=6 * 3600, **kwargs)
    return job


class _JobContext:
    def __init__(self, job_id: int):
        self.job_id = job_id
        self.db = SessionLocal()
        self.job = self.db.get(Job, job_id)

    def progress(self, value: float, message: str = "") -> None:
        self.job.progress = float(min(max(value, 0.0), 1.0))
        if message:
            self.job.message = message
        self.db.commit()

    def __enter__(self):
        self.job.status = "running"
        self.db.commit()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None:
            self.db.rollback()
            self.job = self.db.get(Job, self.job_id)
            self.job.status = "failed"
            self.job.message = f"{exc_type.__name__}: {exc}"
            self.job.result = {"traceback": "".join(traceback.format_exception(exc_type, exc, tb))[-4000:]}
            log.exception("Job %s failed", self.job_id)
        else:
            self.job.status = "done"
            self.job.progress = 1.0
        self.job.finished_at = _now()
        self.db.commit()
        self.db.close()
        return True  # exception is recorded in the job row, do not crash the worker


# ---- job functions (executed in the worker) --------------------------------------------------------
def job_suggest_all(job_id: int, model: str | None = None, threshold: float = 0.3, only_unlabeled: bool = True) -> None:
    from . import services

    with _JobContext(job_id) as ctx:
        project = ctx.db.get(Project, ctx.job.project_id)
        q = select(Image).where(Image.project_id == project.id)
        if only_unlabeled:
            q = q.where(Image.status == "unlabeled")
        images = ctx.db.scalars(q.order_by(Image.id)).all()
        total, created, used = len(images), 0, None
        for i, img in enumerate(images):
            used, anns, _ = services.suggest_for_image(ctx.db, project, img, None, model, threshold, replace_pending=True)
            created += len(anns)
            ctx.progress((i + 1) / max(total, 1), f"{i + 1}/{total} images, {created} proposals")
        ctx.job.result = {"images": total, "proposals": created, "model": used}


def job_score_uncertainty(job_id: int, model: str | None = None) -> None:
    """Active learning: score not-yet-done images by model uncertainty (higher = label first)."""
    from . import services

    with _JobContext(job_id) as ctx:
        project = ctx.db.get(Project, ctx.job.project_id)
        used = services.resolve_suggest_model(project, model)
        images = ctx.db.scalars(
            select(Image).where(Image.project_id == project.id, Image.status != "done").order_by(Image.id)
        ).all()
        labels = list(project.labels)
        for i, img in enumerate(images):
            preds = services.predict_instances(ctx.db, project, img, labels, used, threshold=0.05)
            img.uncertainty = services.image_uncertainty([p.score for p, _ in preds])
            ctx.progress((i + 1) / max(len(images), 1), f"scored {i + 1}/{len(images)} images with {used}")
        ctx.job.result = {"images": len(images), "model": used}


def job_compare_models(job_id: int, max_images: int = 20) -> None:
    """Run every available model on the project's own reviewed images (see app/compare.py)."""
    from .compare import run_comparison

    with _JobContext(job_id) as ctx:
        project = ctx.db.get(Project, ctx.job.project_id)
        ctx.job.result = run_comparison(ctx.db, project, max_images=max_images, progress=ctx.progress)


def job_train(job_id: int, model_version_id: int, epochs: int, lr: float, batch_size: int, val_fraction: float) -> None:
    import random

    import torch

    from . import services
    from .ml.maskrcnn import train_maskrcnn

    with _JobContext(job_id) as ctx:
        mv = ctx.db.get(ModelVersion, model_version_id)
        mv.status = "running"
        ctx.db.commit()
        project = ctx.db.get(Project, ctx.job.project_id)
        samples, label_ids = services.training_samples(ctx.db, project)
        if len(samples) < 2:
            mv.status = "failed"
            mv.log = "Need at least 2 images marked as done."
            ctx.db.commit()
            raise ValueError(mv.log)
        rng = random.Random(42)
        rng.shuffle(samples)
        n_val = int(round(len(samples) * val_fraction)) if len(samples) >= 5 else 0
        val, train = samples[:n_val], samples[n_val:]
        lines: list[str] = []

        def progress(p: float, msg: str) -> None:
            ctx.progress(p, msg)

        try:
            state, history = train_maskrcnn(
                train, num_classes=len(label_ids) + 1, epochs=epochs, lr=lr, batch_size=batch_size,
                val_samples=val or None, progress=progress,
                # worker processes are not safe inside the API process (thread mode)
                num_workers=0 if get_settings().jobs_mode != "rq" else 2,
            )
        except Exception:
            mv.status = "failed"
            ctx.db.commit()
            raise
        out_dir = get_settings().models_dir / str(project.id)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"maskrcnn_v{mv.version}.pt"
        torch.save(state, path)
        lines = [str(h) for h in history]
        best = max(history, key=lambda h: h.get("val_segm_AP", -1)) if val else history[-1]
        mv.weights_path = str(path)
        mv.label_ids = label_ids
        mv.metrics = {
            "train_images": len(train),
            "val_images": len(val),
            "best_epoch": best.get("epoch"),
            **{k: v for k, v in best.items() if k.startswith("val_")},
            "history": history,
            # recorded so "compare models" never scores the model on its own training/validation images
            "train_image_ids": [s.image_id for s in train],
            "val_image_ids": [s.image_id for s in val],
        }
        mv.log = "\n".join(lines)
        mv.status = "done"
        mv.finished_at = _now()
        project.active_model_version_id = mv.id
        ctx.job.result = {"model_version_id": mv.id, "version": mv.version, **{k: v for k, v in best.items() if k.startswith("val_")}}
