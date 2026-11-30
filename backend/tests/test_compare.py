"""'Compare models on my data': every available model is scored on the project's own reviewed
images; training images of the project model are excluded; reference bias is reported."""
from app import geometry as geo

from .conftest import disk, png_bytes


def _project(client, name):
    p = client.post("/api/projects", json={"name": name, "labels": [{"name": "apple"}]}).json()
    return p, p["labels"][0]["id"]


def _done_image(client, pid, lab, name, circles):
    img = client.post(f"/api/projects/{pid}/images", files=[("files", (name, png_bytes(), "image/png"))]).json()[0]
    for cx, cy, r in circles:
        poly = geo.mask_to_polygons(disk(64, 96, cx, cy, r), epsilon=0.5)
        assert client.post(f"/api/images/{img['id']}/annotations", json={"label_id": lab, "segmentation": poly}).status_code == 201
    assert client.patch(f"/api/images/{img['id']}", json={"status": "done"}).status_code == 200
    return img


def _compare(client, pid, **params):
    r = client.post(f"/api/projects/{pid}/jobs/compare-models", params=params)
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] == "done", job
    return job["result"]


def test_compare_ranks_models_on_own_annotations(client):
    p, lab = _project(client, "Compare A")
    # the fake SAM 3 finds disks at (20,20,r8) and (60,40,r10); the fake COCO model one disk at (30,30,r7)
    for k in range(3):
        _done_image(client, p["id"], lab, f"c{k}.png", [(20, 20, 8), (60, 40, 10)])
    res = _compare(client, p["id"])
    by = {m["model"]: m for m in res["models"]}
    assert res["reference_images"] == 3 and res["warnings"] == []
    assert by["sam3"]["status"] == "ok" and by["sam3"]["f1"] == 1.0 and by["sam3"]["threshold"] == 0.40
    assert by["maskrcnn_coco"]["status"] == "ok" and by["maskrcnn_coco"]["recall"] == 0.0
    assert by["maskrcnn_project"]["status"] == "skipped" and "no trained project model" in by["maskrcnn_project"]["reason"]
    assert res["best_f1"] == "sam3"


def test_compare_needs_done_images(client):
    p, _ = _project(client, "Compare empty")
    res = _compare(client, p["id"])
    assert res["reference_images"] == 0 and "Done" in res["warnings"][0]


def test_reference_bias_is_reported(client):
    p, lab = _project(client, "Compare bias")
    img = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("b.png", png_bytes(), "image/png"))]).json()[0]
    created = client.post(f"/api/images/{img['id']}/suggest", json={"threshold": 0.3}).json()["created"]
    client.post("/api/annotations/bulk-status", json={"annotation_ids": [a["id"] for a in created], "status": "accepted"})
    client.patch(f"/api/images/{img['id']}", json={"status": "done"})
    res = _compare(client, p["id"])
    assert res["reference_from_model_unchanged"] == {"sam3": 1.0}
    assert any("favours sam3" in w for w in res["warnings"])


def test_project_model_never_scored_on_its_training_images(client):
    from app.db import SessionLocal
    from app.models import ModelVersion, Project

    p, lab = _project(client, "Compare train")
    imgs = [_done_image(client, p["id"], lab, f"t{k}.png", [(30, 30, 7)]) for k in range(3)]
    db = SessionLocal()
    mv = ModelVersion(project_id=p["id"], version=1, status="done", weights_path="/tmp/fake.pt", label_ids=[lab],
                      params={}, metrics={"train_image_ids": [imgs[0]["id"]], "val_image_ids": [imgs[1]["id"]]})
    db.add(mv)
    db.commit()
    proj = db.get(Project, p["id"])
    proj.active_model_version_id = mv.id
    db.commit()
    res = _compare(client, p["id"])
    assert res["excluded_training_images"] == 2 and res["reference_images"] == 1  # same reduced set for all models
    by = {m["model"]: m for m in res["models"]}
    assert by["maskrcnn_project"]["status"] == "ok" and by["maskrcnn_project"]["images"] == 1
    # a model trained in the app without recorded training images is skipped, not scored unfairly
    mv.metrics = {}
    db.commit()
    by = {m["model"]: m for m in _compare(client, p["id"])["models"]}
    assert by["maskrcnn_project"]["status"] == "skipped" and "retrain" in by["maskrcnn_project"]["reason"]
    db.close()


def test_compare_rejects_bad_limit(client):
    p, _ = _project(client, "Compare limit")
    assert client.post(f"/api/projects/{p['id']}/jobs/compare-models", params={"max_images": 0}).status_code == 422
