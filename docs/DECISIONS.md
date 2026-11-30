# Architecture and design decisions

Short records of the main decisions: the context, the decision, and what it costs.

## 1. SAM 3 as the default "AI Suggest" model
- **Context.** Dense scenes need every object proposed at once; the tool must work for any user-defined class (course requirement: general purpose).
- **Decision.** SAM 3 with the label name as text prompt. `auto` mode uses SAM 3 when a GPU is present, otherwise the project model, otherwise COCO Mask R-CNN.
- **Evidence.** Best on the leakage-free MinneApple test split (mask AP 0.324 vs 0.202 COCO and 0.183 fine-tuned) and 0.536 on grapes without training (docs/RESULTS.md).
- **Cost.** Large model (≈0.59 s per image on an RTX A6000, slow on CPU), gated download (Hugging Face token), coarse boundaries on small objects.

## 2. SAM 2.1 tiny for clicks, boxes and refinement
- **Context.** Missed or wrong objects must be fixable with one click, for any object.
- **Decision.** SAM 2.1 hiera-tiny with the image embedding cached per image (LRU): first click ≈48 ms, every further click ≈5 ms.
- **Cost.** A second model in memory; the tiny variant is less precise than larger SAM 2.1 models.

## 3. A fine-tuned project model in the app
- **Context.** A general model does not know special objects or a project's labelling rules.
- **Decision.** Mask R-CNN R50-FPN v2 (torchvision), trained as a background job on the project's Done images; best epoch by validation mask AP; training image ids are recorded.
- **Evidence.** Learns the convention (best F1 on the sparser test video) but did not reach SAM 3 on the dense video, even with 470 images. Validation AP peaked at epoch 4 of 15 (overfitting afterwards), so best-epoch selection matters.
- **Cost.** Needs labelled images first and a GPU to be practical.

## 4. Split by video, guarded automatically
- **Context.** MinneApple images are frames of 10 videos; a random image split put 0.99-correlated neighbouring frames into train and test.
- **Decision.** Whole videos per split (`prepare_minneapple.py --split group`); `verify_split.py` stops `reproduce.sh` if a video is in two splits or results belong to another split; thresholds only from validation.
- **Cost.** Only 10 groups: validation is one video and test two videos.

## 5. Thresholds chosen from data, per model
- **Decision.** `threshold_sweep.py` on validation, minimising expected review interactions (a false positive costs a reject, a miss costs a manual mask): SAM 3 0.40, project model 0.30, COCO 0.50. Each image opens with the threshold of the model in use; changes are logged.

## 6. Polygons in the database, RLE only where needed
- **Decision.** Annotations are stored as COCO polygons (editable vertices), converted from masks by tracing pixel edges on a 4× upsampled crop (IoU > 0.99 round trip). Export offers polygons or RLE, plus YOLO-seg.
- **Cost.** Very small or thin objects can lose a little area in the polygon.

## 7. FastAPI + PostgreSQL + Redis/RQ in Docker; SQLite + threads in the lab
- **Context.** One-command start required; the university lab has no Docker.
- **Decision.** `docker compose up` starts PostgreSQL, Redis, an RQ worker and a training worker; the same code runs with SQLite and thread jobs in the lab (`scripts/run_local.sh`). Alembic migrations in both. SQLite runs with a 30 s busy timeout; database errors return a clear "NOT saved" message.
- **Cost.** SQLite supports one annotator at a time (the study ran sessions sequentially).

## 8. Measure the tool from normal use
- **Decision.** Every editor session logs active time and deliberate actions (canvas, buttons, keys; not pan/zoom); every AI proposal keeps its original outline, model and version (provenance).
- **Why.** Effort saved and correction rates can be computed from real work, not only from a separate experiment.

## 9. No external AI services
- **Decision.** All models are downloaded once and run locally (GPU or CPU); `HF_HUB_OFFLINE=1` works after download. No cloud API is called at any point (course rule).
