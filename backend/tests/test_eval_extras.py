"""Uncertainty-guided review analysis (eval/uncertainty_review.py) and the extra learning-curve sizes."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval"
sys.path.insert(0, str(EVAL))


def _data(tmp_path):
    import selftest as st

    st.make_dataset(tmp_path / "raw", n_train=24, n_test=2)
    r = subprocess.run([sys.executable, str(EVAL / "prepare_minneapple.py"), "--src", str(tmp_path / "raw"), "--out", str(tmp_path / "d"),
                        "--val", "8", "--test", "8"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    st.fake_predictions(tmp_path / "d" / "test.json", tmp_path / "pt.json")
    st.fake_predictions(tmp_path / "d" / "val.json", tmp_path / "pv.json")
    return tmp_path / "d"


def _run(*args):
    return subprocess.run([sys.executable, str(EVAL / "uncertainty_review.py"), *map(str, args)], capture_output=True, text=True)


def test_uncertainty_review_ranks_errors_and_fits_on_validation_only(tmp_path):
    d = _data(tmp_path)
    r = _run("--gt", d / "test.json", "--pred", tmp_path / "pt.json", "--val-gt", d / "val.json", "--val-pred", tmp_path / "pv.json",
             "--threshold", "0.3", "--out-dir", tmp_path / "u")
    assert r.returncode == 0, r.stderr
    s = json.loads((tmp_path / "u" / "uncertainty_summary.json").read_text())
    assert s["combined_score"]["fitted_on"].endswith("val.json")  # never fitted on test
    assert s["needs_correction"] > 0 and s["proposals"] > s["needs_correction"]
    o = s["orderings"]
    # in the synthetic data the false positives have low scores -> confidence order beats random order
    assert o["confidence"]["auc"] > 0.6
    assert o["confidence"]["global"]["0.2"]["errors_found_share"] > o["random"]["global"]["0.2"]["errors_found_share"]
    assert o["oracle"]["global"]["0.5"]["errors_found_share"] == 1.0
    assert (tmp_path / "u" / "review_curve.png").exists() and "ROC-AUC" in (tmp_path / "u" / "report.md").read_text()


def test_uncertainty_review_refuses_test_as_validation(tmp_path):
    d = _data(tmp_path)
    r = _run("--gt", d / "test.json", "--pred", tmp_path / "pt.json", "--val-gt", d / "test.json", "--val-pred", tmp_path / "pt.json",
             "--threshold", "0.3", "--out-dir", tmp_path / "u")
    assert r.returncode == 1 and "must not be the test split" in r.stderr


def test_auc_and_found_curve_basics():
    import numpy as np
    from uncertainty_review import auc, found_curve

    y = np.array([True, True, False, False])
    assert auc(np.array([0.9, 0.8, 0.1, 0.2]), y) == 1.0
    assert auc(np.array([0.1, 0.2, 0.9, 0.8]), y) == 0.0
    c = found_curve(np.array([0.9, 0.1, 0.8, 0.2]), y, None, [0.5])
    assert c[0.5]["errors_found_share"] == 0.5 and c[0.5]["error_rate_in_reviewed"] == 0.5


def test_learning_curve_extra_sizes_dry_run(tmp_path):
    d = _data(tmp_path)
    n = len(json.loads((d / "train.json").read_text())["images"])
    r = subprocess.run([sys.executable, str(EVAL / "learning_curve.py"), "--train", str(d / "train.json"), "--val", str(d / "val.json"),
                        "--test", str(d / "test.json"), "--out-dir", str(tmp_path / "lc"), "--sizes", "4", "--dry-run"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert f"n0004: 4 images -> 4 of {n} training images" in r.stdout
    assert r.stdout.index("frac025") < r.stdout.index("n0004") < r.stdout.index("frac100")  # sorted by size


def test_correction_report_combines_participants(tmp_path):
    cols = "annotation_id,image_id,file_name,source,model_version_id,score,original_label,final_label,status,rejected_reason,corrections,iou_original_final,outcome"
    rows1 = ["1,1,a.png,maskrcnn_project,1,0.9,apple,apple,accepted,,0,1.0,accepted_unchanged",
             "2,1,a.png,maskrcnn_project,1,0.5,apple,apple,accepted,,1,0.9,minor_correction",
             "3,1,a.png,maskrcnn_project,1,0.2,apple,apple,rejected,below_threshold,0,,hidden_rejected"]
    rows2 = ["4,2,b.png,maskrcnn_project,1,0.6,apple,apple,rejected,user,0,,rejected",
             "5,2,b.png,sam2,,0.9,apple,apple,accepted,,2,0.6,major_correction"]
    (tmp_path / "P1.csv").write_text("\n".join([cols, *rows1]) + "\n")
    (tmp_path / "P2.csv").write_text("\n".join([cols, *rows2]) + "\n")
    r = subprocess.run([sys.executable, str(EVAL / "correction_report.py"), "--provenance", str(tmp_path / "P1.csv"), str(tmp_path / "P2.csv"),
                        "--out-dir", str(tmp_path / "c")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = {row["source"]: row for row in json.loads((tmp_path / "c" / "corrections_summary.json").read_text())["rows"]}
    allr = s["all"]
    assert allr["shown_and_decided"] == 4 and allr["hidden_rejected"] == 1  # hidden ones are not human decisions
    assert allr["accepted_unchanged_%"] == 25.0 and allr["rejected_%"] == 25.0
    assert s["maskrcnn_project"]["shown_and_decided"] == 3
