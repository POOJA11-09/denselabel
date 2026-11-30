"""Create the user-study projects in one command (uses the app's own API in-process; the app server
does not need to run, and no AI model is loaded).

    source scripts/lab_env.sh
    python scripts/setup_study.py --manifest data/study_images/manifest.json --model sam3

Creates
  * "Practice"            – the practice images (never analysed)
  * "Study P1", "P2", "P3" – set A + set B (12 images), uploaded in the participant's block order,
                            so for every participant images 1-6 = block 1 and images 7-12 = block 2
with the label "apple" and the AI Suggest model fixed to --model. Counterbalancing (docs/USER_STUDY.md):
    P1: set A manual   -> set B AI
    P2: set A AI       -> set B manual
    P3: set B manual   -> set A AI
    P4: set B AI       -> set A manual
Refuses to touch a project name that already exists.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

PLAN = {
    "P1": [("set_A", "manual"), ("set_B", "AI-assisted")],
    "P2": [("set_A", "AI-assisted"), ("set_B", "manual")],
    "P3": [("set_B", "manual"), ("set_A", "AI-assisted")],
    "P4": [("set_B", "AI-assisted"), ("set_A", "manual")],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/study_images/manifest.json")
    ap.add_argument("--participants", nargs="+", default=["P1", "P2", "P3"], choices=list(PLAN))
    ap.add_argument("--model", default="sam3", choices=["sam3", "maskrcnn_project", "maskrcnn_coco"])
    ap.add_argument("--label", default="apple")
    ap.add_argument("--replace-empty", action="store_true",
                    help="delete existing Practice/Study projects first, but ONLY if they contain no annotations and no sessions")
    a = ap.parse_args()

    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)  # no "with": the app's startup (model preloading) is not run
    man_path = Path(a.manifest)
    man = json.loads(man_path.read_text())
    folder = man_path.parent
    existing = {p["name"] for p in client.get("/api/projects").json()}
    wanted = ["Practice"] + [f"Study {p}" for p in a.participants]
    clash = [n for n in wanted if n in existing]
    if clash and a.replace_empty:
        for p in client.get("/api/projects").json():
            if p["name"] not in clash:
                continue
            stats = client.get(f"/api/projects/{p['id']}/stats").json()
            n_ann = sum(im.get("annotation_count", 0) + im.get("pending_count", 0) for im in client.get(f"/api/projects/{p['id']}/images").json())
            if n_ann or stats.get("sessions", 0):
                raise SystemExit(f"'{p['name']}' already has annotations or sessions - not deleted. Nothing was changed.")
        for p in client.get("/api/projects").json():
            if p["name"] in clash:
                client.delete(f"/api/projects/{p['id']}").raise_for_status()
                print(f"deleted empty project '{p['name']}'")
        clash = []
    if clash:
        raise SystemExit(f"Projects already exist: {clash}. Rename or delete them in the app first; nothing was changed.")

    def make(name: str, groups: list[str]) -> int:
        r = client.post("/api/projects", json={"name": name, "description": "user study", "labels": [{"name": a.label}]})
        r.raise_for_status()
        pid = r.json()["id"]
        client.patch(f"/api/projects/{pid}", json={"suggest_model": a.model}).raise_for_status()
        for g in groups:
            for item in man[g]:
                path = folder / g / item["file"]
                with open(path, "rb") as f:
                    up = client.post(f"/api/projects/{pid}/images", files=[("files", (item["file"], f.read(), "image/png"))])
                up.raise_for_status()
        return pid

    pid = make("Practice", ["practice"])
    print(f"Practice (project {pid}): {len(man['practice'])} images")
    for p in a.participants:
        blocks = PLAN[p]
        pid = make(f"Study {p}", [blocks[0][0], blocks[1][0]])
        n1, n2 = len(man[blocks[0][0]]), len(man[blocks[1][0]])
        print(f"Study {p} (project {pid}): images 1-{n1} = {blocks[0][0]} {blocks[0][1]}, "
              f"images {n1 + 1}-{n1 + n2} = {blocks[1][0]} {blocks[1][1]}")
    print(f"AI Suggest model fixed to '{a.model}'. Next: start the app and run scripts/check_study_setup.py for every study project.")


if __name__ == "__main__":
    main()
