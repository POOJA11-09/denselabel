"""What did people do with the AI proposals? Combines provenance.csv files (Statistics tab, one per
participant project) into one table: accepted unchanged / minor / major correction / rejected,
per model source and in total.

Outcome definitions are in backend/app/routers/provenance.py (fixed before the user study).
Proposals hidden below the threshold (never shown) and unfinished ones are reported separately
and are not counted as human decisions.

    python eval/correction_report.py --provenance study/P1_provenance.csv study/P2_provenance.csv study/P3_provenance.csv \
        --out-dir data/results_grouped/study_corrections
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import md_table, save_json

DECIDED = ["accepted_unchanged", "minor_correction", "major_correction", "rejected"]
OTHER = ["hidden_rejected", "not_reviewed", "unknown"]


def summarise(df: pd.DataFrame) -> list[dict]:
    rows = []
    for source, g in [*df.groupby("source"), ("all", df)]:
        decided = g[g["outcome"].isin(DECIDED)]
        n = len(decided)
        row = {"source": source, "shown_and_decided": n}
        for o in DECIDED:
            row[f"{o}_%"] = 100.0 * (decided["outcome"] == o).sum() / n if n else float("nan")
        acc = decided[decided["outcome"] != "rejected"]
        row["mean_corrections_per_accepted"] = float(acc["corrections"].mean()) if len(acc) else float("nan")
        for o in OTHER:
            row[o] = int((g["outcome"] == o).sum())
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provenance", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    frames = []
    for p in a.provenance:
        d = pd.read_csv(p)
        d["file"] = Path(p).name
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    rows = summarise(df)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_json({"files": a.provenance, "rows": rows}, out / "corrections_summary.json")
    md = ["# What happened to the AI proposals (user study)", "",
          "Percentages are of the proposals a person saw and decided on; hidden_rejected = below the threshold, never shown.", "",
          md_table(rows, floatfmt=".1f")]
    (out / "corrections.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
