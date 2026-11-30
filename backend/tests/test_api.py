import base64
import io
import json
import zipfile

from PIL import Image as PILImage, ImageDraw
from pycocotools.coco import COCO

from .conftest import png_bytes

SQUARE = [[10, 10, 40, 10, 40, 40, 10, 40]]


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_project_and_labels(client, project):
    pid = project["id"]
    assert project["labels"][0]["name"] == "apple"
    r = client.post(f"/api/projects/{pid}/labels", json={"name": "leaf", "prompt": "green leaf"})
    assert r.status_code == 201
    assert client.post(f"/api/projects/{pid}/labels", json={"name": "Leaf"}).status_code == 409
    summary = client.get(f"/api/projects/{pid}").json()
    assert len(summary["labels"]) == 2 and summary["image_count"] == 0


def test_upload_rejects_non_images(client, project):
    r = client.post(f"/api/projects/{project['id']}/images", files=[("files", ("x.txt", b"hello", "text/plain"))])
    assert r.status_code == 422


def test_manual_annotation_crud(client, project, image):
    lab = project["labels"][0]["id"]
    r = client.post(f"/api/images/{image['id']}/annotations", json={"label_id": lab, "segmentation": SQUARE})
    assert r.status_code == 201, r.text
    ann = r.json()
    assert ann["source"] == "manual" and ann["bbox"] == [10, 10, 30, 30]
    r = client.patch(f"/api/annotations/{ann['id']}", json={"segmentation": [[0, 0, 20, 0, 20, 20, 0, 20]]})
    assert r.json()["bbox"] == [0, 0, 20, 20] and r.json()["edited"] is False
    box = client.post(f"/api/images/{image['id']}/annotations", json={"label_id": lab, "kind": "box", "bbox": [5, 5, 10, 10]}).json()
    assert box["kind"] == "box" and len(box["segmentation"][0]) == 8
    assert client.delete(f"/api/annotations/{ann['id']}").status_code == 204
    left = client.get(f"/api/images/{image['id']}/annotations").json()
    assert [a["id"] for a in left] == [box["id"]]
    assert client.get(f"/api/images/{image['id']}").json()["status"] == "in_progress"


def test_invalid_polygon_rejected(client, project, image):
    lab = project["labels"][0]["id"]
    r = client.post(f"/api/images/{image['id']}/annotations", json={"label_id": lab, "segmentation": [[1, 2, 3, 4]]})
    assert r.status_code == 422


def test_suggest_review_and_done_flow(client, project, image):
    lab = project["labels"][0]["id"]
    r = client.post(f"/api/images/{image['id']}/suggest", json={"threshold": 0.3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "sam3" and len(body["created"]) == 2
    assert all(a["status"] == "pending" for a in body["created"])
    # cannot finish while proposals are pending
    assert client.patch(f"/api/images/{image['id']}", json={"status": "done"}).status_code == 409
    hi, lo = sorted(body["created"], key=lambda a: -a["score"])
    client.post("/api/annotations/bulk-status", json={"annotation_ids": [hi["id"]], "status": "accepted"})
    # reject the low-confidence one: AI proposals are kept as 'rejected'
    assert client.delete(f"/api/annotations/{lo['id']}").status_code == 204
    all_anns = client.get(f"/api/images/{image['id']}/annotations?include_rejected=true").json()
    assert {a["status"] for a in all_anns} == {"accepted", "rejected"}
    # re-running suggest must not duplicate the accepted apple
    again = client.post(f"/api/images/{image['id']}/suggest", json={"threshold": 0.3}).json()
    assert len(again["created"]) == 1
    client.post("/api/annotations/bulk-status", json={"annotation_ids": [again["created"][0]["id"]], "status": "rejected"})
    assert client.patch(f"/api/images/{image['id']}", json={"status": "done"}).json()["status"] == "done"
    stats = client.get(f"/api/projects/{project['id']}/stats").json()
    assert stats["ai_proposals"]["accepted_unedited"] == 1 and stats["ai_proposals"]["rejected"] == 2
    del lab


def test_editing_ai_proposal_marks_edited(client, project, image):
    created = client.post(f"/api/images/{image['id']}/suggest", json={}).json()["created"]
    r = client.patch(f"/api/annotations/{created[0]['id']}", json={"segmentation": SQUARE, "status": "accepted"})
    assert r.json()["edited"] is True and r.json()["status"] == "accepted"


def test_coco_fallback_model(client, project, image):
    r = client.post(f"/api/images/{image['id']}/suggest", json={"model": "maskrcnn_coco"})
    assert r.status_code == 200 and r.json()["model"] == "maskrcnn_coco"
    pid = client.post("/api/projects", json={"name": "Shelf", "labels": [{"name": "pallet"}]}).json()["id"]
    img = client.post(f"/api/projects/{pid}/images", files=[("files", ("a.png", png_bytes(), "image/png"))]).json()[0]
    r = client.post(f"/api/images/{img['id']}/suggest", json={"model": "maskrcnn_coco"})
    assert r.status_code == 503  # 'pallet' is not a COCO class


def test_interactive_segment(client, project, image):
    lab = project["labels"][0]["id"]
    prev = client.post(f"/api/images/{image['id']}/segment", json={"label_id": lab, "points": [{"x": 30, "y": 30}], "preview": True})
    assert prev.status_code == 200 and prev.json()["annotation"] is None
    r = client.post(f"/api/images/{image['id']}/segment", json={"label_id": lab, "box": [5, 5, 25, 25]})
    ann = r.json()["annotation"]
    assert ann["source"] == "sam2"
    assert all(abs(a - b) <= 0.3 for a, b in zip(ann["bbox"], [5, 5, 20, 20]))  # pixel-edge accurate
    r = client.post(f"/api/images/{image['id']}/segment", json={"label_id": lab, "points": [{"x": 50, "y": 30}], "annotation_id": ann["id"]})
    assert r.json()["annotation"]["id"] == ann["id"]
    assert client.post(f"/api/images/{image['id']}/segment", json={"label_id": lab}).status_code == 422
    assert client.post(f"/api/images/{image['id']}/prepare").status_code == 200


def test_brush_mask(client, project, image):
    lab = project["labels"][0]["id"]
    canvas = PILImage.new("RGBA", (96, 64), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).ellipse([20, 10, 50, 40], fill=(255, 0, 0, 255))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    r = client.post(f"/api/images/{image['id']}/mask?label_id={lab}", json={"png_base64": data_url})
    assert r.status_code == 200, r.text
    assert 500 < r.json()["area"] < 1000


def test_export_zip_is_valid_coco_and_yolo(client, project, image):
    lab = project["labels"][0]["id"]
    client.post(f"/api/images/{image['id']}/annotations", json={"label_id": lab, "segmentation": SQUARE})
    client.patch(f"/api/images/{image['id']}", json={"status": "done"})
    r = client.get(f"/api/projects/{project['id']}/export")
    assert r.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(zf.namelist())
    assert {"annotations/instances.json", "README.md", "data.yaml", "images/tree_01.png", "labels/tree_01.txt"} <= names
    coco = json.loads(zf.read("annotations/instances.json"))
    c = COCO()
    c.dataset = coco
    c.createIndex()  # pycocotools accepts the file
    assert len(c.getAnnIds()) == 1 and c.loadCats(1)[0]["name"] == "apple"
    line = zf.read("labels/tree_01.txt").decode().split()
    assert line[0] == "0" and all(0 <= float(v) <= 1 for v in line[1:])
    rle = client.get(f"/api/projects/{project['id']}/export?rle=true")
    coco_rle = json.loads(zipfile.ZipFile(io.BytesIO(rle.content)).read("annotations/instances.json"))
    assert isinstance(coco_rle["annotations"][0]["segmentation"], dict)


def test_sessions_and_csv(client, project, image):
    s = client.post("/api/sessions", json={"image_id": image["id"], "participant": "P1", "mode": "manual"}).json()
    events = [
        {"t_ms": 10, "type": "click", "payload": {}},
        {"t_ms": 20, "type": "click", "payload": {}},
        {"t_ms": 30, "type": "polygon_complete", "payload": {"vertices": 12}},
        {"t_ms": 40, "type": "key", "payload": {"key": "Enter"}},
    ]
    assert client.post(f"/api/sessions/{s['id']}/events", json={"events": events}).status_code == 204
    out = client.post(f"/api/sessions/{s['id']}/end", json={"active_seconds": 42.0, "wall_seconds": 50.0, "final_annotations": 3}).json()
    assert out["counters"]["interactions"] == 3 and out["counters"]["vertices"] == 12
    csv_text = client.get(f"/api/projects/{project['id']}/sessions.csv").text
    assert "P1" in csv_text and "manual" in csv_text
    stats = client.get(f"/api/projects/{project['id']}/stats").json()
    assert stats["sessions"]["manual"]["median_seconds_per_object"] == 14.0


def test_suggest_all_job_and_uncertainty(client, project):
    pid = project["id"]
    client.post(f"/api/projects/{pid}/images", files=[("files", (f"{i}.png", png_bytes(), "image/png")) for i in range(3)])
    job = client.post(f"/api/projects/{pid}/jobs/suggest-all").json()
    assert job["status"] == "done", job
    assert job["result"]["images"] == 3 and job["result"]["proposals"] == 6
    job = client.post(f"/api/projects/{pid}/jobs/score").json()
    assert job["status"] == "done", job
    imgs = client.get(f"/api/projects/{pid}/images?order=uncertainty").json()
    assert all(i["uncertainty"] is not None and i["uncertainty"] > 0 for i in imgs)
    nb = client.get(f"/api/images/{imgs[0]['id']}/neighbors?order=uncertainty").json()
    assert nb["total"] == 3 and nb["next"] == imgs[1]["id"]


def test_train_requires_done_images(client, project, image):
    r = client.post(f"/api/projects/{project['id']}/train", json={"epochs": 1})
    assert r.status_code == 422


def test_clone_project(client, project, image):
    r = client.post(f"/api/projects/{project['id']}/clone?name=P2-manual")
    assert r.status_code == 201
    clone = r.json()
    imgs = client.get(f"/api/projects/{clone['id']}/images").json()
    assert len(imgs) == 1 and imgs[0]["annotation_count"] == 0
    assert client.get(f"/api/images/{imgs[0]['id']}/file").status_code == 200
