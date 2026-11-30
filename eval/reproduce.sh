#!/usr/bin/env bash
# Regenerate every number and figure of the report (Tier 3: "make reproduce").
#   SPLIT=group  (default) whole videos per split - the leakage-free evaluation used in the report
#   SPLIT=image  random per image - the original, leaky split, kept only for the comparison table
# Docker:        docker compose exec backend bash /eval/reproduce.sh
# Lab (no Docker): source scripts/lab_env.sh && bash eval/reproduce.sh
# Steps that need SAM 3 are skipped automatically when it is unavailable.
set -euo pipefail
EVAL="$(cd "$(dirname "$0")" && pwd)"
DATA="${DATA:-/workspace/data}"
SPLIT="${SPLIT:-group}"
EPOCHS="${EPOCHS:-15}"
if [ "$SPLIT" = "group" ]; then MA="$DATA/minneapple_grouped"; R="$DATA/results_grouped"; else MA="$DATA/minneapple"; R="$DATA/results"; fi
mkdir -p "$R"
py() { echo; echo ">>> python $*"; python -u "$@"; }
echo "split=$SPLIT  data=$MA  results=$R  epochs=$EPOCHS"

# 1. data split (fixed seed, rule documented in prepare_minneapple.py) + WGISD
EXPECT=()
[ -n "${EXPECT_VIDEOS:-}" ] && EXPECT=(--expect-videos "$EXPECT_VIDEOS")
[ -f "$MA/test.json" ] || py "$EVAL/prepare_minneapple.py" --src "$DATA/raw/minneapple/detection" --out "$MA" --split "$SPLIT" ${EXPECT[@]+"${EXPECT[@]}"}
if [ "$SPLIT" = "group" ]; then
  # guard: never reuse a data folder that is not a valid grouped split (stops the whole script)
  py "$EVAL/verify_split.py" --data "$MA" ${EXPECT[@]+"${EXPECT[@]}"} || { echo "STOP: $MA is not a valid grouped split"; exit 1; }
  # results must belong to exactly this split: stamp the results folder with the manifest hash
  HASH="$(python "$EVAL/verify_split.py" --data "$MA" --print-hash)"
  if [ -f "$R/split_manifest.sha256" ] && [ "$(cat "$R/split_manifest.sha256")" != "$HASH" ]; then
    echo "STOP: $R was computed on a different split (manifest hash differs). Move $R away and run again."; exit 1
  fi
  if [ ! -f "$R/split_manifest.sha256" ] && [ -n "$(ls -A "$R" 2>/dev/null | grep -v -e '^reproduce.log$')" ]; then
    echo "STOP: $R already contains results but no split stamp - cannot prove they belong to this split. Move $R away and run again."; exit 1
  fi
  echo "$HASH" > "$R/split_manifest.sha256"
fi
if [ -d "$DATA/raw/wgisd" ] && [ ! -f "$DATA/wgisd/all_masked.json" ]; then py "$EVAL/prepare_wgisd.py" --src "$DATA/raw/wgisd" --out "$DATA/wgisd"; fi

# 2. zero-shot models on val (threshold choice) and test (final numbers)
HAVE_SAM3=1
[ -f "$R/sam3_val.json" ] || py "$EVAL/predict.py" --gt "$MA/val.json" --model sam3 --prompt apple --out "$R/sam3_val.json" || HAVE_SAM3=0
if [ "$HAVE_SAM3" = 1 ]; then
  [ -f "$R/sam3_test.json" ] || py "$EVAL/predict.py" --gt "$MA/test.json" --model sam3 --prompt apple --out "$R/sam3_test.json"
fi
[ -f "$R/coco_test.json" ] || py "$EVAL/predict.py" --gt "$MA/test.json" --model maskrcnn_coco --prompt apple --out "$R/coco_test.json"

# 3. fine-tune our own model (best epoch chosen on val; test never used)
[ -f "$R/maskrcnn_full.pt" ] || py "$EVAL/train.py" --train "$MA/train.json" --val "$MA/val.json" --out "$R/maskrcnn_full.pt" --epochs "$EPOCHS"
[ -f "$R/ft_val.json" ]  || py "$EVAL/predict.py" --gt "$MA/val.json"  --model "maskrcnn:$R/maskrcnn_full.pt" --out "$R/ft_val.json"
[ -f "$R/ft_test.json" ] || py "$EVAL/predict.py" --gt "$MA/test.json" --model "maskrcnn:$R/maskrcnn_full.pt" --out "$R/ft_test.json"

# 4. Tier 1: thresholds chosen on VALIDATION data only
MAIN=ft
[ "$HAVE_SAM3" = 1 ] && MAIN=sam3
[ "$HAVE_SAM3" = 1 ] && py "$EVAL/threshold_sweep.py" --gt "$MA/val.json" --pred "$R/sam3_val.json" --out-dir "$R/threshold_sam3"
py "$EVAL/threshold_sweep.py" --gt "$MA/val.json" --pred "$R/ft_val.json" --out-dir "$R/threshold_ft"
TFT=$(python -c "import json;print(json.load(open('$R/threshold_ft/threshold_sweep.json'))['recommended_threshold'])")
T=$TFT
[ "$HAVE_SAM3" = 1 ] && T=$(python -c "import json;print(json.load(open('$R/threshold_sam3/threshold_sweep.json'))['recommended_threshold'])")
echo "recommended thresholds (validation): sam3=$T  finetuned=$TFT"
printf 'THRESHOLD_SAM3=%s\nTHRESHOLD_PROJECT=%s\n' "$T" "$TFT" > "$R/thresholds.env"

# 5. model quality on the test split + failure analysis + difficulty
[ "$HAVE_SAM3" = 1 ] && py "$EVAL/evaluate.py" --gt "$MA/test.json" --pred "$R/sam3_test.json" --threshold "$T" --out-dir "$R/eval_sam3_test" --name "SAM 3 zero-shot"
py "$EVAL/evaluate.py" --gt "$MA/test.json" --pred "$R/ft_test.json" --threshold "$TFT" --out-dir "$R/eval_ft_test" --name "Mask R-CNN fine-tuned"
py "$EVAL/evaluate.py" --gt "$MA/test.json" --pred "$R/coco_test.json" --threshold 0.5 --out-dir "$R/eval_coco_test" --name "Mask R-CNN COCO zero-shot"

# 6. generalisation: grapes, zero-shot (independent of the MinneApple split)
if [ "$HAVE_SAM3" = 1 ] && [ -f "$DATA/wgisd/all_masked.json" ]; then
  [ -f "$R/sam3_wgisd.json" ] || py "$EVAL/predict.py" --gt "$DATA/wgisd/all_masked.json" --model sam3 --prompt "grape cluster" --out "$R/sam3_wgisd.json"
  py "$EVAL/evaluate.py" --gt "$DATA/wgisd/all_masked.json" --pred "$R/sam3_wgisd.json" --threshold "$T" --out-dir "$R/eval_sam3_wgisd" --name "SAM 3 on grapes"
fi

# 7. Tier 2: simulated annotator (40 test images, IoU targets 0.5/0.75/0.85, manual fallback after 3 clicks)
SIM="--targets 0.5,0.75,0.85 --max-clicks 10 --fallback-after 3 --limit ${SIM_LIMIT:-40}"
[ "$HAVE_SAM3" = 1 ] && py "$EVAL/simulate_annotator.py" --gt "$MA/test.json" --pred "$R/sam3_test.json" --threshold "$T" --out-dir "$R/simulation_sam3" $SIM
py "$EVAL/simulate_annotator.py" --gt "$MA/test.json" --pred "$R/ft_test.json" --threshold "$TFT" --out-dir "$R/simulation_ft" $SIM

# 6b. uncertainty-guided review: does "least certain first" find the proposals that need correction?
#     The combined score is fitted on the validation predictions only; test is used for evaluation only.
[ "$HAVE_SAM3" = 1 ] && py "$EVAL/uncertainty_review.py" --gt "$MA/test.json" --pred "$R/sam3_test.json" \
   --val-gt "$MA/val.json" --val-pred "$R/sam3_val.json" --threshold "$T" --out-dir "$R/uncertainty_sam3" --name "SAM 3"
py "$EVAL/uncertainty_review.py" --gt "$MA/test.json" --pred "$R/ft_test.json" \
   --val-gt "$MA/val.json" --val-pred "$R/ft_val.json" --threshold "$TFT" --out-dir "$R/uncertainty_ft" --name "fine-tuned Mask R-CNN"

# 8. Tier 2: learning curve (last point = the model above)
SAM3M=""
[ "$HAVE_SAM3" = 1 ] && SAM3M="--sam3-metrics $R/eval_sam3_test/metrics.json"
py "$EVAL/learning_curve.py" --train "$MA/train.json" --val "$MA/val.json" --test "$MA/test.json" \
   --out-dir "$R/learning_curve" --epochs "$EPOCHS" --threshold "$TFT" --skip-existing --sizes "${LC_SIZES:-20}" --full-checkpoint "$R/maskrcnn_full.pt" $SAM3M

# 8b. active learning vs random selection (20 seed images + 27 chosen by the app's uncertainty score
#     vs + 27 random, 3 seeds); reuses the 20-image learning-curve model as the seed model
py "$EVAL/active_learning.py" --train "$MA/train.json" --val "$MA/val.json" --test "$MA/test.json" \
   --out-dir "$R/active_learning" --epochs "$EPOCHS" --threshold "$TFT" --skip-existing \
   --seed-checkpoint "$R/learning_curve/n0020.pt"

# 9. Tier 1: latency (GPU); run again with CUDA_VISIBLE_DEVICES="" for CPU numbers
py "$EVAL/latency_benchmark.py" --gt "$MA/test.json" --images 20 --checkpoint "$R/maskrcnn_full.pt" --out "$R/latency.json"

# 10. user study (only if the exported files are present - see docs/USER_STUDY.md)
if ls "$DATA"/study/*_sessions.csv >/dev/null 2>&1; then
  py "$EVAL/analyze_study.py" --gt "$MA/test.json" --sessions "$DATA"/study/*_sessions.csv --exports "$DATA"/study/*_export.zip --out-dir "$R/study"
fi
echo; echo "All results are in $R"
