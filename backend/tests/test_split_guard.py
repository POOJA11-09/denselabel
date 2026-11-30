"""Leakage guards of the evaluation pipeline: video grouping on real-style MinneApple file names,
verification of the grouped split, and the stop in eval/reproduce.sh when grouped data is invalid."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval"
sys.path.insert(0, str(EVAL))


def _raw(root: Path, names: list[str]) -> Path:
    for sub in ("images", "masks"):
        (root / "train" / sub).mkdir(parents=True, exist_ok=True)
    (root / "test" / "images").mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(names):
        Image.fromarray(np.full((24, 32, 3), 60, np.uint8)).save(root / "train" / "images" / n)
        m = np.zeros((24, 32), np.uint16)
        m[4:10, 4 + i % 10: 10 + i % 10] = 1
        Image.fromarray(m).save(root / "train" / "masks" / n)
    return root


def _prep(*args):
    return subprocess.run([sys.executable, str(EVAL / "prepare_minneapple.py"), *map(str, args)], capture_output=True, text=True)


# real MinneApple style: <date>_<time>_image<frame>.png, several videos
REAL_STYLE = [f"2015091{d}_17{d}1{d}1_image{f}.png" for d in range(6) for f in range(5, 30, 5)]


def test_video_groups_counted_from_real_style_names(tmp_path):
    raw = _raw(tmp_path / "raw", REAL_STYLE)
    r = _prep("--src", raw, "--out", tmp_path / "x", "--report-groups", "--expect-videos", "6")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "6 videos, 30 images" in r.stdout and "20150910_170101_image: 5 images" in r.stdout
    assert not (tmp_path / "x").exists()  # report only, nothing written
    r = _prep("--src", raw, "--out", tmp_path / "x", "--report-groups", "--expect-videos", "10")
    assert r.returncode == 1 and "found 6 videos, expected 10" in r.stdout


def test_group_split_refuses_names_without_video_pattern(tmp_path):
    raw = _raw(tmp_path / "raw", [f"img_{c}.png" for c in "abcdefghijkl"])  # no frame numbers -> 1 group per image
    r = _prep("--src", raw, "--out", tmp_path / "g", "--split", "group", "--val", "2", "--test", "2")
    assert r.returncode == 1 and "one group per image" in r.stdout
    assert not (tmp_path / "g" / "test.json").exists()


def _grouped(tmp_path) -> Path:
    raw = _raw(tmp_path / "raw", REAL_STYLE)
    r = _prep("--src", raw, "--out", tmp_path / "data" / "minneapple_grouped", "--split", "group", "--val", "5", "--test", "5")
    assert r.returncode == 0, r.stdout + r.stderr
    return tmp_path / "data" / "minneapple_grouped"


def test_verify_split_accepts_valid_and_detects_leakage(tmp_path):
    from verify_split import verify

    d = _grouped(tmp_path)
    problems, s = verify(d, expect_videos=6)
    assert problems == [] and s["n_videos"] == 6
    # move one frame of a training video into test -> leakage must be detected
    train, test = json.loads((d / "train.json").read_text()), json.loads((d / "test.json").read_text())
    test["images"].append(train["images"][0])
    (d / "test.json").write_text(json.dumps(test))
    problems, _ = verify(d)
    assert any(p.startswith("LEAKAGE") for p in problems), problems


def test_verify_split_rejects_folder_without_manifest(tmp_path):
    from verify_split import verify

    d = _grouped(tmp_path)
    (d / "split_manifest.json").unlink()
    problems, _ = verify(d)
    assert problems and "missing" in problems[0]


def _reproduce(data: Path):
    env = {**os.environ, "DATA": str(data), "SPLIT": "group", "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
    return subprocess.run(["bash", str(EVAL / "reproduce.sh")], capture_output=True, text=True, env=env, timeout=120)


def test_reproduce_stops_on_grouped_folder_without_manifest(tmp_path):
    d = _grouped(tmp_path)
    (d / "split_manifest.json").unlink()  # e.g. an old image-level split copied into the grouped folder
    r = _reproduce(tmp_path / "data")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "STOP:" in r.stdout and "is not a valid grouped split" in r.stdout
    assert ">>> python" not in r.stdout.split("verify_split.py")[-1]  # nothing ran after the guard


def test_reproduce_stops_on_results_from_another_split(tmp_path):
    _grouped(tmp_path)
    res = tmp_path / "data" / "results_grouped"
    res.mkdir(parents=True)
    (res / "ft_test.json").write_text("[]")  # old results without a split stamp
    r = _reproduce(tmp_path / "data")
    assert r.returncode == 1 and "no split stamp" in r.stdout, r.stdout + r.stderr
    (res / "split_manifest.sha256").write_text("deadbeef\n")
    r = _reproduce(tmp_path / "data")
    assert r.returncode == 1 and "different split" in r.stdout, r.stdout + r.stderr
    shutil.rmtree(res)
