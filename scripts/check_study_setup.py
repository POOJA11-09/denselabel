"""Check a participant project BEFORE a timed study session. Prints OK / WARN / FAIL per check and
exits with code 1 if anything is FAIL.

    source scripts/lab_env.sh
    python scripts/check_study_setup.py --project "Study P1" --manifest data/study_images/manifest.json

Checks: project and label exist; the AI model for the assisted condition is fixed and loadable
(registered fine-tuned model with its weights file, or SAM 3); the thresholds that will be shown;
STUDY_MODE=true (hard requirement) and the locked click mode; NO annotations and NO earlier sessions in the project
(fresh start, no pre-labelled proposals); the project's images are exactly set A + set B of the
manifest (practice images separate); the database accepts writes.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from sqlalchemy import func, inspect, select, text  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.models import Annotation, AnnotationSession, Image, ModelVersion, Project  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--project", required=True)
ap.add_argument("--label", default="apple")
ap.add_argument("--expect-model", default="maskrcnn_project", choices=["maskrcnn_project", "sam3", "maskrcnn_coco"])
ap.add_argument("--manifest", default=None)
ap.add_argument("--expect-one-click", choices=["true", "false"], default="true",
                help="registered click mode of the assisted condition (protocol: true)")
ap.add_argument("--expect-threshold", type=float, default=None,
                help="registered threshold; FAIL if the configured value differs")
a = ap.parse_args()

results: list[tuple[str, str]] = []


def check(ok: bool, msg: str, warn: bool = False) -> None:
    results.append(("OK" if ok else ("WARN" if warn else "FAIL"), msg))


s = get_settings()
db = SessionLocal()
cols = {c["name"] for c in inspect(db.get_bind()).get_columns("annotations")}
check({"original_segmentation", "corrections", "rejected_reason"} <= cols,
      "database schema up to date (provenance columns present - run 'alembic upgrade head' if not)")
p = db.scalars(select(Project).where(Project.name == a.project)).first()
if p is None:
    print(f"FAIL  project '{a.project}' not found")
    sys.exit(1)
check(any(lab.name.lower() == a.label for lab in p.labels), f"label '{a.label}' exists")
check(p.suggest_model == a.expect_model, f"AI Suggest model fixed to '{p.suggest_model}' (expected '{a.expect_model}')")
if a.expect_model == "maskrcnn_project":
    mv = db.get(ModelVersion, p.active_model_version_id) if p.active_model_version_id else None
    check(mv is not None and mv.status == "done", f"registered model version: {'v%d' % mv.version if mv else 'none'}")
    check(bool(mv and mv.weights_path and Path(mv.weights_path).exists()), f"weights file exists: {mv.weights_path if mv else '-'}")
thr = {"maskrcnn_project": s.threshold_project, "sam3": s.threshold_sam3, "maskrcnn_coco": s.threshold_coco}[a.expect_model]
if a.expect_threshold is None:
    check(True, f"threshold shown to participants for {a.expect_model}: {thr} (THRESHOLD_* in .env; pass --expect-threshold to verify)")
else:
    check(abs(thr - a.expect_threshold) < 1e-9, f"threshold for {a.expect_model}: {thr} (registered {a.expect_threshold})")
check(s.study_mode, f"study mode on (STUDY_MODE={'true' if s.study_mode else 'false'}; must be true: blocks pre-labelling and locks the click mode)")
want_one = a.expect_one_click == "true"
check(s.study_one_click == want_one,
      f"click mode locked to {'1-click' if s.study_one_click else 'click+Enter'} (STUDY_ONE_CLICK={str(s.study_one_click).lower()}, registered {a.expect_one_click})")
n_ann = db.scalar(select(func.count(Annotation.id)).join(Image).where(Image.project_id == p.id)) or 0
n_pending = db.scalar(select(func.count(Annotation.id)).join(Image).where(Image.project_id == p.id, Annotation.status == "pending")) or 0
check(n_pending == 0, f"no pre-labelled AI proposals ({n_pending} pending)")
check(n_ann == 0, f"project is empty - no annotations yet ({n_ann})")
n_sess = db.scalar(select(func.count(AnnotationSession.id)).join(Image).where(Image.project_id == p.id)) or 0
check(n_sess == 0, f"no earlier sessions ({n_sess})")
files = sorted(im.file_name for im in p.images)
if a.manifest:
    m = json.loads(Path(a.manifest).read_text())
    expected = sorted(x["file"] for x in m["set_A"] + m["set_B"])
    practice = {x["file"] for x in m.get("practice", [])}
    check(files == expected, f"images = set A + set B of the manifest ({len(files)} in project, {len(expected)} expected)")
    check(not (set(files) & practice), "no practice image in the study project")
else:
    check(len(files) > 0, f"{len(files)} images in project", warn=True)
try:
    db.execute(text("CREATE TEMP TABLE IF NOT EXISTS _write_check (x INTEGER)"))
    db.execute(text("INSERT INTO _write_check VALUES (1)"))
    db.rollback()
    check(True, "database accepts writes")
except Exception as exc:  # noqa: BLE001
    check(False, f"database write failed: {exc}")
for level, msg in results:
    print(f"{level:5s} {msg}")
failed = [r for r in results if r[0] == "FAIL"]
print("RESULT:", "READY" if not failed else f"NOT READY ({len(failed)} failed)")
sys.exit(1 if failed else 0)
