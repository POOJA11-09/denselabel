"""Provenance of AI annotations: the original proposal is kept, corrections are counted and every
proposal gets an outcome (accepted unchanged / minor / major / rejected / hidden / not reviewed)."""
import csv
import io

from .conftest import png_bytes


def _img(client, project, name):
    r = client.post(f"/api/projects/{project['id']}/images", files=[("files", (name, png_bytes(), "image/png"))])
    return r.json()[0]


def _suggest(client, img):
    r = client.post(f"/api/images/{img['id']}/suggest", json={"threshold": 0.3})
    assert r.status_code == 200, r.text
    return sorted(r.json()["created"], key=lambda a: -a["score"])


def _rows(client, project):
    text = client.get(f"/api/projects/{project['id']}/provenance.csv").text
    return {int(r["annotation_id"]): r for r in csv.DictReader(io.StringIO(text))}


def _shift(seg, dx):
    return [[v + (dx if i % 2 == 0 else 0) for i, v in enumerate(p)] for p in seg]


def test_outcome_of_every_ai_proposal(client, project):
    i1, i2, i3 = (_img(client, project, f"p{k}.png") for k in (1, 2, 3))
    a, b = _suggest(client, i1)
    c, d = _suggest(client, i2)
    e, f = _suggest(client, i3)
    # a: accepted as proposed; b: outline moved by 1 px (small fix) and accepted
    client.post("/api/annotations/bulk-status", json={"annotation_ids": [a["id"]], "status": "accepted"})
    assert client.patch(f"/api/annotations/{b['id']}", json={"segmentation": _shift(b["segmentation"], 1)}).status_code == 200
    client.post("/api/annotations/bulk-status", json={"annotation_ids": [b["id"]], "status": "accepted"})
    # c: replaced by a very different outline (major fix); d: hidden below threshold, rejected at Done
    big = client.patch(f"/api/annotations/{c['id']}", json={"segmentation": [[0, 0, 12, 0, 12, 12, 0, 12]], "status": "accepted"})
    assert big.status_code == 200
    client.post("/api/annotations/bulk-status", json={"annotation_ids": [d["id"]], "status": "rejected", "reason": "below_threshold"})
    # e: deleted by the user; f: left pending
    assert client.delete(f"/api/annotations/{e['id']}").status_code == 204

    rows = _rows(client, project)
    assert rows[a["id"]]["outcome"] == "accepted_unchanged" and rows[a["id"]]["corrections"] == "0"
    assert rows[b["id"]]["outcome"] == "minor_correction" and rows[b["id"]]["corrections"] == "1"
    assert 0.85 <= float(rows[b["id"]]["iou_original_final"]) < 0.99
    assert rows[c["id"]]["outcome"] == "major_correction"
    assert rows[d["id"]]["outcome"] == "hidden_rejected" and rows[d["id"]]["rejected_reason"] == "below_threshold"
    assert rows[e["id"]]["outcome"] == "rejected" and rows[e["id"]]["rejected_reason"] == "user"
    assert rows[f["id"]]["outcome"] == "not_reviewed"
    assert rows[a["id"]]["source"] == "sam3" and rows[a["id"]]["original_label"] == "apple"

    s = client.get(f"/api/projects/{project['id']}/provenance").json()["sources"]["sam3"]
    assert (s["total"], s["accepted_unchanged"], s["minor_correction"], s["major_correction"]) == (6, 1, 1, 1)
    assert (s["rejected"], s["hidden_rejected"], s["not_reviewed"]) == (1, 1, 1)


def test_original_is_never_overwritten_and_label_change_is_major(client, project):
    img = _img(client, project, "q.png")
    a, _ = _suggest(client, img)  # one label -> two proposals
    lab2 = client.post(f"/api/projects/{project['id']}/labels", json={"name": "leaf"})
    assert lab2.status_code in (200, 201), lab2.text
    for dx in (1, 1):  # two edits -> two corrections, original stays the first proposal
        cur = client.get(f"/api/images/{img['id']}/annotations").json()
        seg = next(x for x in cur if x["id"] == a["id"])["segmentation"]
        client.patch(f"/api/annotations/{a['id']}", json={"segmentation": _shift(seg, dx)})
    client.patch(f"/api/annotations/{a['id']}", json={"label_id": lab2.json()["id"], "status": "accepted"})
    r = _rows(client, project)[a["id"]]
    assert r["corrections"] == "3" and r["original_label"] == "apple" and r["final_label"] == "leaf"
    assert r["outcome"] == "major_correction"  # label changed


def test_sam2_click_manual_and_restore(client, project, image):
    lab = project["labels"][0]["id"]
    sam = client.post(f"/api/images/{image['id']}/segment", json={"label_id": lab, "points": [{"x": 30, "y": 30}]}).json()["annotation"]
    man = client.post(f"/api/images/{image['id']}/annotations",
                      json={"label_id": lab, "segmentation": [[1, 1, 9, 1, 9, 9]], "kind": "polygon"}).json()
    rows = _rows(client, project)
    assert rows[sam["id"]]["source"] == "sam2" and rows[sam["id"]]["outcome"] == "accepted_unchanged"
    assert man["id"] not in rows  # manual annotations have no AI provenance
    # reject, then undo: the rejection reason is cleared again
    client.delete(f"/api/annotations/{sam['id']}")
    assert _rows(client, project)[sam["id"]]["outcome"] == "rejected"
    client.post(f"/api/annotations/{sam['id']}/restore")
    assert _rows(client, project)[sam["id"]]["outcome"] == "accepted_unchanged"


def test_bulk_status_rejects_unknown_reason(client, project, image):
    a, _ = _suggest(client, image)
    r = client.post("/api/annotations/bulk-status", json={"annotation_ids": [a["id"]], "status": "rejected", "reason": "whatever"})
    assert r.status_code == 422
