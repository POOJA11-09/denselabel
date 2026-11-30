#!/usr/bin/env bash
# Copy the result files the report and README refer to from data/results_grouped (not in git:
# large predictions and weights) into docs/results (in git). Run in the repo root after
# eval/reproduce.sh. Galleries: the 4 worst images per model only.
set -euo pipefail
R="${1:-data/results_grouped}"
O=docs/results
mkdir -p "$O"
cp -f "$R"/thresholds.env "$R"/latency*.json "$O"/ 2>/dev/null || true
for d in eval_sam3_test eval_coco_test eval_ft_test eval_sam3_wgisd; do
  [ -d "$R/$d" ] || continue
  mkdir -p "$O/$d/failures"
  cp -f "$R/$d"/{report.md,metrics.json,failures.json,per_image.csv} "$O/$d/" 2>/dev/null || true
  ls "$R/$d/failures"/*.png 2>/dev/null | head -4 | xargs -r -I{} cp -f {} "$O/$d/failures/"
done
for d in threshold_sam3 threshold_ft simulation_sam3 simulation_ft uncertainty_sam3 uncertainty_ft; do
  [ -d "$R/$d" ] || continue
  mkdir -p "$O/$d"
  find "$R/$d" -maxdepth 1 -type f \( -name '*.md' -o -name '*.json' -o -name '*.png' \) -exec cp -f {} "$O/$d/" \;
done
if [ -d "$R/learning_curve" ]; then
  mkdir -p "$O/learning_curve"
  cp -f "$R"/learning_curve/learning_curve.{md,json,png} "$O/learning_curve/" 2>/dev/null || true
  cp -f "$R"/learning_curve/*.history.json "$O/learning_curve/" 2>/dev/null || true
fi
if [ -d "$R/active_learning" ]; then
  mkdir -p "$O/active_learning"
  cp -f "$R"/active_learning/{active_learning.md,active_learning.json,pool_ranking.json} "$R"/active_learning/*.ids.json "$O/active_learning/" 2>/dev/null || true
fi
for d in "$R"/gen_*; do
  [ -d "$d" ] || continue
  mkdir -p "$O/$(basename "$d")/failures"
  cp -f "$d"/{generalization.md,generalization.json,metrics.json,report.md,per_image.csv} "$O/$(basename "$d")/" 2>/dev/null || true
  ls "$d"/failures/*.png 2>/dev/null | head -4 | xargs -r -I{} cp -f {} "$O/$(basename "$d")/failures/"
done
cp -f "$R"/latency_cpu.json "$O/" 2>/dev/null || true
cp -f "$R"/maskrcnn_full.history.json "$O/" 2>/dev/null || true
# shrink gallery pictures (PNG, ~2 MB each) to JPEG so the repository stays small
python3 - "$O" <<'PY'
import sys, pathlib
from PIL import Image
for p in pathlib.Path(sys.argv[1]).glob("*/failures/*.png"):
    im = Image.open(p).convert("RGB"); im.thumbnail((1400, 1400))
    im.save(p.with_suffix(".jpg"), quality=82); p.unlink()
PY
cp -f data/minneapple_grouped/split_manifest.json data/minneapple_grouped/split_summary.json "$O/" 2>/dev/null || true
du -sh "$O"
