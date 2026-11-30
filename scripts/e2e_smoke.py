"""End-to-end browser test of the full workflow with headless Chrome (Playwright).

Starts the API with SQLite, in-process jobs, the built frontend and FAKE models (deterministic
circles, so no GPU or downloads are needed), then clicks through:
create project -> upload -> open editor -> AI suggest -> accept/reject -> SAM click -> draw polygon
-> undo/redo -> done -> export ZIP, and checks the ZIP.

Usage (from repo root, after `cd frontend && npm run build`):
    python scripts/e2e_smoke.py
"""
from __future__ import annotations

import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp(prefix="dl_e2e_"))
os.environ.update({
    "DATABASE_URL": f"sqlite:///{tmp}/e2e.db", "DATA_DIR": str(tmp / "data"), "JOBS_MODE": "thread",
    "STATIC_DIR": str(ROOT / "frontend" / "dist"),
})
sys.path.insert(0, str(ROOT / "backend"))
# e.g. PREFIX=/user/pooja/proxy/8000 to test the app behind a JupyterHub proxy
PREFIX = os.environ.get("PREFIX", "").rstrip("/")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_server(port: int):
    import uvicorn

    from app.db import Base, engine
    from app.main import app
    from app.ml.registry import set_registry
    from tests.conftest import FakeRegistry

    Base.metadata.create_all(engine)
    set_registry(FakeRegistry())
    asgi = app
    if PREFIX:  # emulate jupyter-server-proxy: strips ".../proxy/<port>" before forwarding
        async def asgi(scope, receive, send):  # noqa: F811
            if scope["type"] in ("http", "websocket") and scope["path"].startswith(PREFIX):
                scope = dict(scope, path=scope["path"][len(PREFIX):] or "/", raw_path=None)
            await app(scope, receive, send)
    config = uvicorn.Config(asgi, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("server did not start")


def make_image(path: Path):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (320, 240), (40, 90, 40))
    d = ImageDraw.Draw(img)
    for x, y in ((20, 20), (60, 40), (200, 120)):
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(200, 40, 40))
    img.save(path)


def main():
    from playwright.sync_api import sync_playwright

    port = free_port()
    start_server(port)
    base = f"http://127.0.0.1:{port}{PREFIX}"
    img_path = tmp / "orchard_001.png"
    make_image(img_path)
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome" if Path("/usr/bin/google-chrome").exists() else None, headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)

        # Answer the AI status request slowly: the editor then starts with its temporary threshold
        # (0.4) and receives the model-specific one (sam3: 0.45) later. The FIRST logged config must
        # still be 0.45 and must not produce a spurious config_change.
        def slow_status(route):
            time.sleep(1.5)
            route.continue_()
        page.route("**/api/ai/status", slow_status)
        page.goto(base + "/")
        page.get_by_placeholder("e.g. Street scenes 2026").fill("E2E orchard")
        page.get_by_placeholder("e.g. car, person").fill("apple")  # no default label: user-defined
        page.get_by_role("button", name="Create project").click()
        page.wait_for_url("**/projects/*")
        page.locator("input[type=file]").set_input_files(str(img_path))
        page.wait_for_selector(".thumb")
        page.screenshot(path=str(tmp / "1_project.png"))
        page.get_by_role("button", name="▶ Start annotating").click()
        page.wait_for_url("**/images/*")
        try:
            page.wait_for_selector("canvas", timeout=8000)
        except Exception:
            page.screenshot(path=str(tmp / "fail.png")); print("ERRORS", errors[:5], page.content()[:800]); raise
        page.get_by_placeholder("P1").fill("tester")
        page.locator("canvas").last.click(position={"x": 5, "y": 5})  # move keyboard focus to the editor
        time.sleep(0.5)

        # AI suggest (G) -> fake model returns 2 proposals (0.9 and 0.45)
        page.keyboard.press("g")
        page.wait_for_selector(".qitem")
        n_queue = page.locator(".queue").first.locator(".qitem").count()
        assert n_queue == 2, f"expected 2 proposals, got {n_queue}"
        page.screenshot(path=str(tmp / "2_suggest.png"))
        page.locator(".queue").first.locator(".qitem").first.click()  # least certain first (0.45)
        page.keyboard.press("x")  # reject
        time.sleep(0.4)
        page.keyboard.press("Shift+A")  # accept the rest
        time.sleep(0.4)
        print("after accept-all:", page.locator("aside section").nth(3).locator(".qitem").count())

        # SAM click tool: click on the third apple and press Enter
        canvas = page.locator("canvas").last
        box = canvas.bounding_box()
        page.keyboard.press("s")
        # image is fitted: compute screen position of image pixel (200,120)
        scale = min(box["width"] / 320, box["height"] / 240) * 0.96
        ox = box["x"] + (box["width"] - 320 * scale) / 2
        oy = box["y"] + (box["height"] - 240 * scale) / 2
        page.mouse.click(ox + 200 * scale, oy + 120 * scale)
        time.sleep(0.6)
        page.keyboard.press("Enter")
        time.sleep(0.6)
        print("after SAM:", page.locator("aside section").nth(3).locator(".qitem").count())

        # polygon tool: draw a triangle, close with Enter, then undo and redo
        page.keyboard.press("p")
        for x, y in ((250, 30), (300, 40), (280, 90)):
            page.mouse.click(ox + x * scale, oy + y * scale)
        page.keyboard.press("Enter")
        time.sleep(0.6)
        print("after polygon:", page.locator("aside section").nth(3).locator(".qitem").count())
        # view gestures must NOT count as interactions: pan with Space+drag, zoom with the wheel
        page.keyboard.down("Space")
        page.mouse.move(ox + 100 * scale, oy + 100 * scale)
        page.mouse.down()
        page.mouse.move(ox + 130 * scale, oy + 110 * scale)
        page.mouse.up()
        page.keyboard.up("Space")
        page.mouse.wheel(0, -200)
        time.sleep(0.3)
        badge = page.locator(".editor-top .badge").nth(1).inner_text()
        print("config badge:", badge)
        assert "sam3" in badge and "0.45" in badge, badge
        page.keyboard.press("Control+z")
        time.sleep(0.6)
        print("after undo:", page.locator("aside section").nth(3).locator(".qitem").count())
        page.keyboard.press("Control+Shift+z")
        time.sleep(0.6)
        page.screenshot(path=str(tmp / "3_annotated.png"))
        print("after redo:", page.locator("aside section").nth(3).locator(".qitem").count(), "tmp", tmp)
        objects = page.locator("aside section").nth(3).locator(".qitem").count()
        assert objects == 3, f"expected 3 accepted objects (1 AI + 1 SAM + 1 polygon), got {objects}"

        page.keyboard.press("d")  # done
        page.wait_for_url("**/projects/*", timeout=10000)
        page.goto(page.url.rstrip("/") + "/stats")
        page.wait_for_selector(".kpi")
        page.screenshot(path=str(tmp / "4_stats.png"))
        pid = page.url.split("/projects/")[1].split("/")[0]
        # Models tab: compare the models on this project's own Done image, and the AI models panel
        page.goto(page.url.rsplit("/stats", 1)[0] + "/models")
        page.get_by_role("button", name="Compare models").click()
        page.wait_for_selector("text=reference images", timeout=60000)
        cmp_text = page.locator(".card:has(h2:text-is('Compare models on this project'))").inner_text()
        print("compare:", " | ".join(line for line in cmp_text.splitlines() if "sam3" in line or "maskrcnn" in line)[:300])
        assert "sam3" in cmp_text and "best F1" in cmp_text, cmp_text
        assert page.locator("text=AI models in DenseLabel").count() == 1
        page.screenshot(path=str(tmp / "5_models.png"), full_page=True)
        browser.close()

    import urllib.request

    data = urllib.request.urlopen(f"{base}/api/projects/{pid}/export").read()
    zf = zipfile.ZipFile(io.BytesIO(data))
    coco = json.loads(zf.read("annotations/instances.json"))
    sources = sorted(a["attributes"]["source"] for a in coco["annotations"])
    sessions = urllib.request.urlopen(f"{base}/api/projects/{pid}/sessions.csv").read().decode()
    import csv as _csv
    rows = list(_csv.DictReader(io.StringIO(sessions)))
    r0 = rows[0]
    # expected: keys g,x,Shift+A,s,Enter,p,Enter,Ctrl+Z,Ctrl+Shift+Z,d = 10; canvas: SAM click + 3 polygon
    # points = 4; ui: one click on a review-queue item = 1. Pan/zoom/focus click/prev-next: not counted.
    counts = {k: int(r0[k]) for k in ("key_actions", "canvas_actions", "ui_actions", "interactions")}
    print("counted:", counts, "| config:", r0["cfg_model"], r0["cfg_threshold"], r0["cfg_one_click"])
    assert counts == {"key_actions": 10, "canvas_actions": 4, "ui_actions": 1, "interactions": 15}, counts
    assert r0["cfg_model"] == "sam3" and float(r0["cfg_threshold"]) == 0.45, r0
    assert r0["config_changes"] == "0", r0  # no change from the temporary default was logged
    prov = list(_csv.DictReader(io.StringIO(urllib.request.urlopen(f"{base}/api/projects/{pid}/provenance.csv").read().decode())))
    outcomes = sorted({r["outcome"] for r in prov})
    print("provenance:", len(prov), "AI annotations, outcomes", outcomes)
    assert prov and all(r["outcome"] != "unknown" for r in prov), prov
    real_errors = [e for e in errors if "favicon" not in e]
    print("export sources:", sources)
    print("sessions.csv:\n", sessions)
    print("screenshots:", tmp)
    assert sources == ["manual", "sam2", "sam3"], sources
    assert "tester" in sessions and "assisted" in sessions
    assert not real_errors, real_errors
    print("E2E OK")


if __name__ == "__main__":
    main()
