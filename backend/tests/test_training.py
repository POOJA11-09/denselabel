"""Training pipeline smoke test on CPU (random init, tiny images) - checks the code path, not accuracy."""
import numpy as np
import pytest
from PIL import Image as PILImage

from app.ml import maskrcnn

from .conftest import disk


@pytest.fixture()
def small_model(monkeypatch):
    real = maskrcnn.build_model

    def fake_build(num_classes=None, pretrained=True):
        m = real(num_classes, pretrained=False)
        m.transform.min_size = (128,)
        m.transform.max_size = 128
        return m

    monkeypatch.setattr(maskrcnn, "build_model", fake_build)


def _samples(tmp_path, n=3):
    out = []
    for i in range(n):
        img = np.full((96, 96, 3), 40, np.uint8)
        m1, m2 = disk(96, 96, 30, 30, 10), disk(96, 96, 65, 60, 12)
        img[m1 | m2] = (200, 30, 30)
        path = tmp_path / f"s{i}.png"
        PILImage.fromarray(img).save(path)
        out.append(maskrcnn.TrainSample(str(path), 96, 96, masks=[(m1, 1), (m2, 1)]))
    return out


def test_train_and_evaluate_smoke(tmp_path, small_model):
    samples = _samples(tmp_path)
    state, history = maskrcnn.train_maskrcnn(samples[:2], num_classes=2, epochs=1, batch_size=2, val_samples=samples[2:], num_workers=0)
    assert history and "val_segm_AP" in history[0]
    model = maskrcnn.build_model(2, pretrained=False)
    model.load_state_dict(state)
    pred = maskrcnn.MaskRCNNPredictorWrapper("t", model=model.eval())
    out = pred.predict(PILImage.open(samples[0].image_path), {1: 0}, threshold=0.0)
    assert isinstance(out, list)


def test_train_job_end_to_end(client, project, tmp_path, small_model, monkeypatch):
    monkeypatch.setattr(maskrcnn, "train_maskrcnn", _fast_train(maskrcnn.train_maskrcnn))
    from .conftest import png_bytes

    pid = project["id"]
    lab = project["labels"][0]["id"]
    imgs = client.post(f"/api/projects/{pid}/images", files=[("files", (f"{i}.png", png_bytes(), "image/png")) for i in range(2)]).json()
    for im in imgs:
        client.post(f"/api/images/{im['id']}/annotations", json={"label_id": lab, "segmentation": [[10, 10, 40, 10, 40, 40, 10, 40]]})
        client.patch(f"/api/images/{im['id']}", json={"status": "done"})
    job = client.post(f"/api/projects/{pid}/train", json={"epochs": 1}).json()
    assert job["status"] == "done", job
    models = client.get(f"/api/projects/{pid}/models").json()
    assert models[0]["status"] == "done" and models[0]["version"] == 1
    assert client.get(f"/api/projects/{pid}").json()["active_model_version_id"] == models[0]["id"]


def _fast_train(fn):
    def wrapped(*args, **kwargs):
        kwargs["num_workers"] = 0
        return fn(*args, **kwargs)

    return wrapped
