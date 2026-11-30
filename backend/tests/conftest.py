"""Test setup: SQLite database, temporary data dir, inline jobs and fake models.

The fake models return deterministic masks so the whole pipeline (API -> service -> geometry ->
database -> export) is tested without GPUs or model downloads.
"""
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

_tmp = tempfile.mkdtemp(prefix="denselabel_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["DATA_DIR"] = f"{_tmp}/data"
os.environ["JOBS_INLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.types import InstancePrediction  # noqa: E402


def disk(h, w, cx, cy, r):
    yy, xx = np.mgrid[:h, :w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


class FakeSam3:
    loaded = True
    error = None

    def predict(self, cache_key, image, prompts, threshold=0.3, mask_threshold=0.5):
        h, w = image.height, image.width
        out = []
        for ci, _ in enumerate(prompts):
            out.append(InstancePrediction(disk(h, w, 20, 20, 8), 0.9, ci))
            out.append(InstancePrediction(disk(h, w, 60, 40, 10), 0.45, ci))
        return [p for p in out if p.score >= threshold]

    def load(self):
        pass


class FakeSam2:
    loaded = True
    error = None

    def load(self):
        pass

    def _embeddings(self, key, image):
        return None

    def segment(self, cache_key, image, points=None, box=None):
        if box is not None:
            x0, y0, x1, y1 = box
            m = np.zeros((image.height, image.width), bool)
            m[int(y0):int(y1), int(x0):int(x1)] = True
            return m, 0.95
        x, y, _ = points[0]
        return disk(image.height, image.width, x, y, 6), 0.9


class FakeCoco(FakeSam2):
    def predict(self, image, class_map, threshold=0.3, mask_threshold=0.5):
        idx = next(iter(class_map.values()))
        return [InstancePrediction(disk(image.height, image.width, 30, 30, 7), 0.8, idx)]


class FakeRegistry:
    device = "cpu"

    def __init__(self):
        self.sam3, self.sam2, self.coco = FakeSam3(), FakeSam2(), FakeCoco()

    def sam3_enabled(self):
        return True

    def get_sam3(self):
        return self.sam3

    def get_sam2(self):
        return self.sam2

    def get_coco(self):
        return self.coco

    def get_project_model(self, *a, **k):
        return self.coco

    def status(self):
        return {
            "device": "cpu",
            "default_threshold": 0.4,
            "thresholds": {"sam3": 0.45, "maskrcnn_project": 0.70, "maskrcnn_coco": 0.50},
            "study_mode": False,
            "study_one_click": True,
            "models": {"sam3": {"enabled": True, "loaded": True, "error": None, "note": ""}},
        }

    def warmup(self):
        return {}


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.db import Base, engine
    from app.main import app
    from app.ml.registry import set_registry

    Base.metadata.create_all(engine)
    set_registry(FakeRegistry())
    with TestClient(app) as c:
        yield c


def png_bytes(w=96, h=64, color=(120, 200, 80)) -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def project(client):
    r = client.post("/api/projects", json={"name": "Orchard", "labels": [{"name": "apple"}]})
    assert r.status_code == 201, r.text
    return r.json()


@pytest.fixture()
def image(client, project):
    r = client.post(
        f"/api/projects/{project['id']}/images",
        files=[("files", ("tree_01.png", png_bytes(), "image/png"))],
    )
    assert r.status_code == 201, r.text
    return r.json()[0]
