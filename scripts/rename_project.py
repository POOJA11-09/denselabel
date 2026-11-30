"""Rename a project:  python scripts/rename_project.py "Test" "MinneApple – DenseLabel annotations" ["description"]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from sqlalchemy import select  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.models import Project  # noqa: E402

if len(sys.argv) < 3:
    sys.exit(__doc__)
db = SessionLocal()
p = db.scalars(select(Project).where(Project.name == sys.argv[1])).first()
if p is None:
    sys.exit(f"project '{sys.argv[1]}' not found: {[x.name for x in db.scalars(select(Project)).all()]}")
p.name = sys.argv[2]
if len(sys.argv) > 3:
    p.description = sys.argv[3]
db.commit()
print(f"renamed to '{p.name}'")
