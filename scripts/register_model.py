"""Register a Mask R-CNN checkpoint trained with eval/train.py as the active model of a project.

The app's "Train model" button only knows models trained inside the app. This script adds a
model trained outside the app (same architecture and training code) to a project, so
"AI Suggest" can use it.

    source scripts/lab_env.sh
    python scripts/register_model.py --project "MinneApple – DenseLabel annotations" \
        --weights data/results/maskrcnn_full.pt --label apple

Run it once per project (e.g. also for every user-study project). No restart needed.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from sqlalchemy import func, select  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.models import ModelVersion, Project  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--project", required=True, help="project name or id")
ap.add_argument("--weights", required=True)
ap.add_argument("--label", default="apple", help="project label the model's class corresponds to")
ap.add_argument("--keep-suggest-model", action="store_true", help="do not switch AI Suggest to this model")
a = ap.parse_args()

weights = Path(a.weights).resolve()
if not weights.exists():
    sys.exit(f"weights not found: {weights}")
db = SessionLocal()
q = select(Project).where(Project.id == int(a.project)) if a.project.isdigit() else select(Project).where(Project.name == a.project)
projects = db.scalars(q).all()
if len(projects) != 1:
    names = [p.name for p in db.scalars(select(Project)).all()]
    sys.exit(f"project '{a.project}' not found (or ambiguous). Existing projects: {names}")
p = projects[0]
label = next((lab for lab in p.labels if lab.name.lower() == a.label.lower()), None)
if label is None:
    sys.exit(f"label '{a.label}' not in project; labels: {[lab.name for lab in p.labels]}")
hist_path = weights.with_suffix(".history.json")
metrics = {}
if hist_path.exists():
    h = json.loads(hist_path.read_text())
    metrics = {"source": "eval/train.py", "train_images": h.get("train_images"),
               **{k: v for k, v in h.get("best", {}).items() if k.startswith("val_") or k == "epoch"}}
last = db.scalar(select(func.max(ModelVersion.version)).where(ModelVersion.project_id == p.id)) or 0
mv = ModelVersion(project_id=p.id, version=last + 1, status="done", weights_path=str(weights), label_ids=[label.id],
                  params={"registered_from": str(weights)}, metrics=metrics, log="registered with scripts/register_model.py",
                  finished_at=datetime.now(timezone.utc))
db.add(mv)
db.flush()
p.active_model_version_id = mv.id
if not a.keep_suggest_model:
    p.suggest_model = "maskrcnn_project"
db.commit()
print(f"Project '{p.name}': model v{mv.version} registered and active (AI Suggest = {p.suggest_model}). Metrics: {metrics}")
