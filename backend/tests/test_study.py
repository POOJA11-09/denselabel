"""Tests for the corrected interaction logging, the study configuration, model-specific thresholds,
database error handling and the study tools (stratified image sets, pre-session check)."""
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image as PILImage

from .conftest import png_bytes

ROOT = Path(__file__).resolve().parents[2]


def _session(client, image_id, events, mode="assisted", **end):
    s = client.post("/api/sessions", json={"image_id": image_id, "participant": "P9", "mode": mode}).json()
    assert client.post(f"/api/sessions/{s['id']}/events", json={"events": events}).status_code == 204
    body = {"active_seconds": 10.0, "wall_seconds": 12.0, "final_annotations": 2, **end}
    return client.post(f"/api/sessions/{s['id']}/end", json=body).json()


def _ev(t, typ, **payload):
    return {"t_ms": t, "type": typ, "payload": payload}


def test_only_deliberate_actions_are_counted(client, image):
    events = [
        _ev(0, "config", mode="assisted", model="maskrcnn_project", threshold=0.7, one_click=True),
        _ev(10, "key_action", name="g"),
        _ev(11, "ai_suggest", latency_ms=1500, proposals=40),  # detail of the same action -> not counted
        _ev(20, "ui_action", name="accept_all"),
        _ev(21, "accept_all", n=30),  # detail -> not counted
        _ev(30, "canvas_action", name="sam_click"),
        _ev(31, "sam_commit", latency_ms=200),
        _ev(40, "canvas_action", name="polygon_point"),
        _ev(50, "key_action", name="d"),
        _ev(60, "view", name="zoom"),
        _ev(61, "view", name="pan"),
        _ev(70, "nav", name="next"),
    ]
    out = _session(client, image["id"], events)
    c = out["counters"]
    assert (c["canvas_actions"], c["ui_actions"], c["key_actions"]) == (2, 1, 2)
    assert c["interactions"] == 5  # view, nav and detail events are excluded; nothing double counted
    assert c["nav_actions"] == 1 and c["view_actions"] == 2
    assert c["ai_wait_seconds"] == pytest.approx(1.7)
    assert c["config"]["model"] == "maskrcnn_project" and c["config"]["threshold"] == 0.7


def test_config_and_new_columns_in_sessions_csv(client, project, image):
    events = [_ev(0, "config", mode="assisted", model="sam3", threshold=0.45, one_click=False),
              _ev(5, "config_change", mode="assisted", model="sam3", threshold=0.6, one_click=False),
              _ev(9, "ui_action", name="threshold")]
    _session(client, image["id"], events, telemetry_errors=2)
    rows = list(csv.DictReader(io.StringIO(client.get(f"/api/projects/{project['id']}/sessions.csv").text)))
    r = rows[-1]
    assert r["cfg_model"] == "sam3" and float(r["cfg_threshold"]) == 0.45 and r["cfg_one_click"] == "False"
    assert r["config_changes"] == "1" and r["telemetry_errors"] == "2" and r["ui_actions"] == "1"


def test_legacy_click_and_key_events_still_counted(client, image):
    out = _session(client, image["id"], [_ev(0, "click"), _ev(1, "click"), _ev(2, "key", key="a")], mode="manual")
    assert out["counters"]["interactions"] == 3


def test_registry_reports_model_specific_thresholds():
    from app.ml.registry import Registry

    st = Registry().status()
    assert set(st["thresholds"]) == {"sam3", "maskrcnn_project", "maskrcnn_coco"}
    assert st["thresholds"]["sam3"] == 0.40 and st["thresholds"]["maskrcnn_project"] == 0.30
    assert st["study_mode"] is False


def test_database_error_gives_clear_503(client, monkeypatch):
    from sqlalchemy.exc import OperationalError

    from app import services

    def boom(*a, **k):
        raise OperationalError("SELECT 1", {}, Exception("database is locked"))

    monkeypatch.setattr(services, "project_counts", boom)
    r = client.get("/api/projects")
    assert r.status_code == 503
    assert "NOT saved" in r.json()["detail"]


def test_study_mode_blocks_prelabelling(client, project):
    from app.config import get_settings

    s = get_settings()
    s.study_mode = True
    try:
        r = client.post(f"/api/projects/{project['id']}/jobs/suggest-all")
        assert r.status_code == 409 and "study mode" in r.json()["detail"]
    finally:
        s.study_mode = False


def test_stratified_study_sets_are_matched_and_disjoint(tmp_path):
    imgs, anns, aid = [], [], 1
    for i in range(30):
        name = f"img_{i:02d}.png"
        PILImage.new("RGB", (8, 8)).save(tmp_path / name)
        imgs.append({"id": i + 1, "file_name": name, "width": 8, "height": 8})
        for _ in range(i + 1):  # image i has i+1 apples
            anns.append({"id": aid, "image_id": i + 1, "category_id": 1})
            aid += 1
    gt = {"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "apple"}], "info": {"image_root": str(tmp_path)}}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    out = tmp_path / "study"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_study_set.py"), "--stratify", "--gt", str(tmp_path / "gt.json"),
                        "--n", "12", "--practice", "2", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = json.loads((out / "manifest.json").read_text())
    a, b, p = ({x["file"] for x in m[k]} for k in ("set_A", "set_B", "practice"))
    assert len(a) == len(b) == 6 and len(p) == 2
    assert not (a & b) and not (p & (a | b))
    # pairs of neighbours by apple count -> totals differ by at most the sum of within-pair gaps
    assert abs(m["set_A_objects_total"] - m["set_B_objects_total"]) <= 6 * 3
    assert len(list((out / "set_A").iterdir())) == 6


def test_check_study_setup_detects_prelabelling(client, tmp_path):
    pid = client.post("/api/projects", json={"name": "Study PX", "labels": [{"name": "apple"}]}).json()["id"]
    img = client.post(f"/api/projects/{pid}/images", files=[("files", ("s1.png", png_bytes(), "image/png"))]).json()[0]
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"x")
    weights.with_suffix(".history.json").write_text(json.dumps({"train_images": 5, "best": {"epoch": 1}}))
    reg = subprocess.run([sys.executable, str(ROOT / "scripts/register_model.py"), "--project", "Study PX", "--weights", str(weights)],
                         capture_output=True, text=True)
    assert reg.returncode == 0, reg.stderr
    check = [sys.executable, str(ROOT / "scripts/check_study_setup.py"), "--project", "Study PX"]
    study_env = {**os.environ, "STUDY_MODE": "true"}
    r = subprocess.run(check, capture_output=True, text=True, env=study_env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RESULT: READY" in r.stdout and "OK    click mode locked to 1-click" in r.stdout
    # pre-labelling the project must make it NOT READY
    assert client.post(f"/api/images/{img['id']}/suggest", json={}).status_code == 200
    r = subprocess.run(check, capture_output=True, text=True, env=study_env)
    assert r.returncode == 1 and "FAIL  no pre-labelled AI proposals" in r.stdout


def _ready_project(client, tmp_path, name):
    client.post("/api/projects", json={"name": name, "labels": [{"name": "apple"}]})
    weights = tmp_path / f"{name.replace(' ', '_')}.pt"
    weights.write_bytes(b"x")
    weights.with_suffix(".history.json").write_text(json.dumps({"train_images": 5, "best": {"epoch": 1}}))
    reg = subprocess.run([sys.executable, str(ROOT / "scripts/register_model.py"), "--project", name, "--weights", str(weights)],
                         capture_output=True, text=True)
    assert reg.returncode == 0, reg.stderr
    return [sys.executable, str(ROOT / "scripts/check_study_setup.py"), "--project", name]


def test_check_study_setup_fails_when_study_mode_off(client, tmp_path):
    """Regression: STUDY_MODE=false used to be only a WARN and the project was still READY."""
    check = _ready_project(client, tmp_path, "Study PY")
    r = subprocess.run(check, capture_output=True, text=True, env={**os.environ, "STUDY_MODE": "false"})
    assert r.returncode == 1, r.stdout
    assert "FAIL  study mode on (STUDY_MODE=false" in r.stdout and "NOT READY" in r.stdout
    r = subprocess.run(check, capture_output=True, text=True, env={**os.environ, "STUDY_MODE": "true"})
    assert r.returncode == 0 and "RESULT: READY" in r.stdout, r.stdout


def test_check_study_setup_verifies_click_mode_and_threshold(client, tmp_path):
    check = _ready_project(client, tmp_path, "Study PZ")
    env = {**os.environ, "STUDY_MODE": "true", "STUDY_ONE_CLICK": "false"}
    r = subprocess.run(check, capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "FAIL  click mode locked to click+Enter" in r.stdout, r.stdout
    env = {**os.environ, "STUDY_MODE": "true", "THRESHOLD_PROJECT": "0.65"}
    r = subprocess.run([*check, "--expect-threshold", "0.70"], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "FAIL  threshold for maskrcnn_project: 0.65 (registered 0.7)" in r.stdout, r.stdout


def test_status_reports_locked_click_mode():
    from app.ml.registry import Registry

    assert Registry().status()["study_one_click"] is True


def test_config_mismatches_are_reported():
    import pandas as pd

    sys.path.insert(0, str(ROOT / "eval"))
    from analyze_study import config_mismatches

    df = pd.DataFrame([
        # ok
        dict(session_id=1, participant="P1", file_name="a.png", mode="manual", cfg_model="none", cfg_threshold=None, cfg_one_click=None),
        dict(session_id=2, participant="P1", file_name="b.png", mode="assisted", cfg_model="maskrcnn_project", cfg_threshold=0.7, cfg_one_click="True"),
        # wrong
        dict(session_id=3, participant="P2", file_name="c.png", mode="assisted", cfg_model="maskrcnn_project", cfg_threshold=0.4, cfg_one_click="True"),
        dict(session_id=4, participant="P2", file_name="d.png", mode="assisted", cfg_model="maskrcnn_project", cfg_threshold=0.7, cfg_one_click="False"),
        dict(session_id=5, participant="P2", file_name="e.png", mode="assisted", cfg_model="sam3", cfg_threshold=0.7, cfg_one_click="True"),
        dict(session_id=6, participant="P3", file_name="f.png", mode="manual", cfg_model="sam3", cfg_threshold=None, cfg_one_click=None),
        dict(session_id=7, participant="P3", file_name="g.png", mode="assisted", cfg_model=None, cfg_threshold=None, cfg_one_click=None),
    ])
    m = {x["session_id"]: x["reasons"] for x in config_mismatches(df, "maskrcnn_project", 0.7, True)}
    assert set(m) == {3, 4, 5, 6, 7}
    assert "threshold 0.4 != 0.7" in m[3][0] and "one_click False != True" in m[4][0]
    assert "model sam3 != maskrcnn_project" in m[5][0] and "manual session used model sam3" in m[6][0]
    assert m[7] == ["no configuration logged"]


def test_setup_study_creates_counterbalanced_projects(client, tmp_path):
    # stratified study set from a small fake ground truth
    imgs, anns, aid = [], [], 1
    for i in range(16):
        name = f"img_{i:02d}.png"
        PILImage.new("RGB", (8, 8)).save(tmp_path / name)
        imgs.append({"id": i + 1, "file_name": name, "width": 8, "height": 8})
        for _ in range(i + 1):
            anns.append({"id": aid, "image_id": i + 1, "category_id": 1})
            aid += 1
    (tmp_path / "gt.json").write_text(json.dumps({"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "apple"}],
                                                  "info": {"image_root": str(tmp_path)}}))
    out = tmp_path / "study"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_study_set.py"), "--stratify", "--gt", str(tmp_path / "gt.json"),
                        "--n", "12", "--practice", "2", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    run = [sys.executable, str(ROOT / "scripts/setup_study.py"), "--manifest", str(out / "manifest.json"), "--model", "sam3"]
    r = subprocess.run(run, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Study P3" in r.stdout and "images 1-6 = set_B manual" in r.stdout
    man = json.loads((out / "manifest.json").read_text())
    projects = {p["name"]: p for p in client.get("/api/projects").json()}
    p3 = projects["Study P3"]
    assert p3["suggest_model"] == "sam3"
    files = [im["file_name"] for im in client.get(f"/api/projects/{p3['id']}/images").json()]
    assert files[:6] == [x["file"] for x in man["set_B"]] and files[6:] == [x["file"] for x in man["set_A"]]
    # READY with the registered SAM 3 configuration
    env = {**os.environ, "STUDY_MODE": "true", "THRESHOLD_SAM3": "0.4"}
    chk = subprocess.run([sys.executable, str(ROOT / "scripts/check_study_setup.py"), "--project", "Study P3", "--manifest", str(out / "manifest.json"),
                          "--expect-model", "sam3", "--expect-threshold", "0.4"], capture_output=True, text=True, env=env)
    assert chk.returncode == 0 and "RESULT: READY" in chk.stdout, chk.stdout
    # running it twice must not create duplicates
    again = subprocess.run(run, capture_output=True, text=True)
    assert again.returncode == 1 and "already exist" in again.stderr
    # empty projects can be replaced (e.g. after choosing other images) ...
    r = subprocess.run([*run, "--replace-empty"], capture_output=True, text=True)
    assert r.returncode == 0 and "deleted empty project 'Study P1'" in r.stdout, r.stdout + r.stderr
    # ... but never once a participant has worked in them
    projects = {p["name"]: p for p in client.get("/api/projects").json()}
    pid = projects["Study P1"]["id"]
    img = client.get(f"/api/projects/{pid}/images").json()[0]
    lab = projects["Study P1"]["labels"][0]["id"]
    client.post(f"/api/images/{img['id']}/annotations", json={"label_id": lab, "segmentation": [[1, 1, 6, 1, 6, 6]]})
    r = subprocess.run([*run, "--replace-empty"], capture_output=True, text=True)
    assert r.returncode == 1 and "not deleted" in r.stderr
    assert client.get(f"/api/projects/{pid}").status_code == 200


def test_study_set_max_objects(tmp_path):
    imgs, anns, aid = [], [], 1
    for i in range(30):
        name = f"m_{i:02d}.png"
        PILImage.new("RGB", (8, 8)).save(tmp_path / name)
        imgs.append({"id": i + 1, "file_name": name, "width": 8, "height": 8})
        for _ in range(i * 5 + 1):  # 1 ... 146 objects
            anns.append({"id": aid, "image_id": i + 1, "category_id": 1})
            aid += 1
    (tmp_path / "gt.json").write_text(json.dumps({"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "apple"}],
                                                  "info": {"image_root": str(tmp_path)}}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_study_set.py"), "--stratify", "--gt", str(tmp_path / "gt.json"),
                        "--n", "6", "--practice", "2", "--max-objects", "40", "--out", str(tmp_path / "s")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = json.loads((tmp_path / "s" / "manifest.json").read_text())
    assert all(x["objects"] <= 40 for k in ("set_A", "set_B", "practice") for x in m[k])
    assert len(m["set_A"]) == len(m["set_B"]) == 3 and m["max_objects"] == 40
