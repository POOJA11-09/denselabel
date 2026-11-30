# DenseLabel – AI-assisted instance segmentation for any kind of image

DenseLabel is a web application for drawing **instance masks** (one outline per object) on your own
images. You create a project, type the classes you need (`apple`, `cat, dog`, `bottle, can`, …),
upload images and press **AI Suggest**. A segmentation model that runs on your own machine proposes
an outline for every object it finds; you accept, reject or correct the proposals and add what it
missed. The result is exported as COCO and YOLO together with the images.

The tool was built for scenes with many objects of the same kind, where drawing every polygon by
hand takes the longest (apples on a tree, grape clusters, items on a shelf), but nothing in it is
tied to one domain: the label names you type are the text prompts of the model.

Data Engineering 1 exam project · SRH University Heidelberg · Pooja Chandrappa · November 2026

---

## Contents
1. [What the app does](#what-the-app-does)
2. [Quick start (one command)](#quick-start-one-command)
3. [How to use it](#how-to-use-it)
4. [Models](#models)
5. [Results](#results)
6. [Exported dataset](#exported-dataset)
7. [Architecture](#architecture)
8. [Reproducing the evaluation](#reproducing-the-evaluation)
9. [Tests](#tests)
10. [Project structure](#project-structure)
11. [Rules, licences and references](#rules-licences-and-references)

---

## What the app does

| Feature | Why it is there |
|---|---|
| **Projects with your own labels** | Any classes, any image domain. Each label name is also the AI prompt and can be reworded (e.g. "red apple", "grape cluster"). |
| **AI Suggest** (SAM 3, text prompt) | One key press proposes every instance of a class, instead of one click per object. |
| **Review queue**: least certain first, confidence slider, accept all visible | Attention goes to the doubtful proposals; confident ones are accepted in one step. Proposals below the threshold stay hidden. |
| **Click correction** (SAM 2.1): positive/negative clicks or a box | Fixes a wrong mask or adds a missed object with one or two clicks. |
| **Manual tools**: polygon, box, brush/eraser, vertex editing, zoom/pan, undo/redo | Full control where a model fails. The app also works with no model at all. |
| **Models tab**: train a project model, compare models | Fine-tunes Mask R-CNN on the images you finished; compares all available models against your own finished images, excluding the images a model was trained on. |
| **Pre-label all / most informative first** | Background jobs: proposals are ready when an image is opened; images the model is least sure about can be labelled first. |
| **Provenance** | Every AI proposal keeps its original outline, model and version. You can see later how many were accepted unchanged, corrected or rejected (`provenance.csv`). |
| **Effort logging and study mode** | Active time and actions per image are logged, so the time saved can be measured from real work. |
| **Export** | ZIP with images, COCO (polygons or RLE), YOLO-seg, `data.yaml` and a dataset card. |

## Quick start (one command)

Requirements: Docker with Docker Compose. An NVIDIA GPU is optional but makes SAM 3 usable.

```bash
git clone https://github.com/POOJA11-09/denselabel.git
cd denselabel
cp .env.example .env          # optional: put your Hugging Face token in HF_TOKEN (see below)
docker compose up --build     # CPU
```

With an NVIDIA GPU (NVIDIA Container Toolkit installed):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Then open **http://localhost:8080**. The first start builds the images and downloads model weights,
which takes a while; later starts are fast. The model status is shown at the top of every page.

**About SAM 3.** The SAM 3 weights are gated on Hugging Face. Request access at
<https://huggingface.co/facebook/sam3>, create a read token and put it into `.env` as `HF_TOKEN`.
Without the token, or without a GPU, the app still runs: clicks use SAM 2.1 (open weights, fine on a
CPU) and AI Suggest uses the COCO-pretrained Mask R-CNN (only COCO classes such as "apple", "dog",
"cat", "bottle") or the project model once you have trained one.

**Without Docker** (this is how it runs in the university JupyterHub lab):

```bash
bash scripts/run_local.sh      # SQLite + background threads, http://localhost:8000
```

The settings are in `.env` (see `.env.example`), e.g. the confidence thresholds per model
(`THRESHOLD_SAM3=0.40`, `THRESHOLD_PROJECT=0.30`, `THRESHOLD_COCO=0.50`, chosen on validation data).

## How to use it

1. **New project.** Give it a name and one or more labels, separated by commas.
2. **Upload** images by drag and drop (JPEG/PNG).
3. **Annotate.** Open an image and work with the keyboard:

   | Key | Action |
   |---|---|
   | `G` | AI Suggest for the current label |
   | `A` / `X` / `N` | accept / reject / next proposal |
   | `Shift+A` | accept all visible proposals |
   | `S` | click tool (SAM 2.1): click on an object, `Shift`+click to remove an area, `Enter` to keep |
   | `P` `B` `R` `V` | polygon, box, brush, select/edit vertices |
   | `Ctrl+Z` / `Ctrl+Shift+Z` | undo / redo |
   | `D` | done, go to the next image |

4. **Models tab** (optional). Train a project model from your finished images, choose it for
   AI Suggest, or compare the models on your own labels.
5. **Export tab.** Download the ZIP (images, COCO, YOLO, dataset card) or `provenance.csv`.
6. **Statistics tab.** Time and actions per image, manual vs AI-assisted.

The annotation rules used for the apple experiments are in
[`docs/ANNOTATION_GUIDE.md`](docs/ANNOTATION_GUIDE.md).

## Models

All models are downloaded once and run locally. No external AI service is called.

| Model | Used for | Notes |
|---|---|---|
| **SAM 3** (`facebook/sam3`) | AI Suggest: text prompt → all instances | default when a GPU is present; gated download |
| **SAM 2.1 hiera-tiny** | clicks, boxes, refining a mask | image embedding cached per image: about 5 ms per further click |
| **Mask R-CNN R50-FPN v2, COCO** | fallback for AI Suggest | 80 COCO classes only |
| **Project model** (Mask R-CNN fine-tuned in the app) | AI Suggest after training | learns the project's own labelling rules |

Why these models and the other design decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md).
Model card of the fine-tuned apple model: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Results

Full tables, interpretation and limitations: [`docs/RESULTS.md`](docs/RESULTS.md). Raw result files:
[`docs/results/`](docs/results/).

**Data.** MinneApple (670 labelled orchard images from 10 videos), split **by video** so that
neighbouring frames of one video can never be in training and test at the same time (checked
automatically by `eval/verify_split.py`). Train 470 images / 7 videos, validation 100 / 1 video,
test 100 / 2 videos (7,539 apples). Thresholds were chosen on validation only.

**Model quality on the test split**

| Model | trained on apples | mask AP | AP50 | F1 (IoU 0.5) |
|---|---|---|---|---|
| SAM 3, prompt "apple" | no | **0.324** | **0.729** | **0.757** |
| Mask R-CNN, COCO weights | no | 0.202 | 0.448 | 0.421 |
| Mask R-CNN, fine-tuned on 470 images | yes | 0.183 | 0.371 | 0.452 |

The fine-tuned model is the best on the test video that looks like the training data (F1 0.69 vs
0.65) but loses on the very dense one (about 98 apples per image), mostly by missing small apples.
Its validation AP peaked at epoch 4 of 15 and then fell while the training loss kept dropping, so
the epoch-4 weights are kept.

**New domains without training.** SAM 3 with the project's label names as prompts:

| Test | images | classes in the same image | mask AP | F1 (right object and label) |
|---|---|---|---|---|
| Grape clusters (WGISD) | 137 | 1 | 0.536 | 0.719 |
| Mixed animals (COCO) | 25 | 10 animal classes | 0.687 | 0.809 |
| Mixed litter (TACO) | 25 | 6 litter classes | 0.444 | 0.544 |

Animals work well; litter is harder, mainly because tiny cigarette butts are missed.

**Effort saved – user study.** Three participants annotated held-out test images, half by hand and
half with SAM 3 suggestions (protocol and exclusion rules: [`docs/USER_STUDY.md`](docs/USER_STUDY.md)).

| | manual | AI-assisted |
|---|---|---|
| measured image sessions | 14 | 4 |
| median seconds per apple | 4.16 | 1.33 |
| median actions per apple | 2.89 | 0.29 |
| F1 at IoU 0.5 | 0.02 | 0.56 |

Time saved per apple: **68 %** (bootstrap 95 % CI 33–77 %, Mann-Whitney p = 0.004,
rank-biserial effect size 0.86). The manual outlines were mostly rough 3-point polygons, which is
why their F1 is so low; at IoU 0.25 it is 0.33 (manual) vs 0.64 (assisted). With only 18 measured
sessions and 4 of them assisted, these numbers are indicative. Extrapolated to 1,000 images like the
test set (75 apples each) at the German minimum wage of €13.90/h: about 87 h / €1,209 by hand vs
28 h / €386 with AI assistance.

**Effort saved – simulation** (40 test images): to reach IoU 0.5, reviewing SAM 3 proposals needs
0.97 actions per apple vs 4.84 for polygons (−80 %). At IoU 0.85 AI assistance is slower, because
coarse masks of small apples take many clicks to correct.

**Speed** (median): on an RTX A6000, SAM 3 suggest 588 ms per image and a SAM 2.1 click 5 ms
(48 ms for the first click on an image); on a CPU only, 7.2 s for SAM 3 and 65 ms per click.

## Exported dataset

[`dataset/denselabel_minneapple30/`](dataset/denselabel_minneapple30/): 30 unlabelled MinneApple
test images annotated in DenseLabel with SAM 3 suggestions and manual review: 1,038 apple masks in
COCO and YOLO format. Of the 2,322 SAM 3 proposals that were shown, 1,027 were accepted and 1,295
rejected (mostly apples on rows further back, which the MinneApple convention does not label); 11
apples were drawn by hand. Details in the dataset's README; licence CC BY-NC-SA 3.0 US (as MinneApple).

## Architecture

### Overview

DenseLabel is a three-tier web application with two additions for machine learning: model
inference that runs inside the API process (fast, interactive), and background workers for long
jobs (pre-labelling, model comparison, training). `docker compose up` starts six services.

```mermaid
flowchart LR
  subgraph Browser
    U[React + TypeScript SPA<br/>Konva canvas editor]
  end
  subgraph Docker Compose
    N[nginx<br/>static UI + /api proxy]
    A[FastAPI backend<br/>REST API, SQLAlchemy, Alembic<br/>SAM 2.1 + SAM 3 + Mask R-CNN in-process]
    P[(PostgreSQL 16<br/>projects, labels, images,<br/>annotations + provenance,<br/>sessions, events, jobs, models)]
    V[(Docker volume /data<br/>images, thumbnails,<br/>model weights, exports)]
    R[(Redis 7<br/>job queue)]
    W[RQ worker<br/>pre-label all, compare models,<br/>most informative first]
    T[Trainer<br/>fine-tunes Mask R-CNN]
  end
  U -- HTTP /api --> N --> A
  A -- SQL --> P
  A -- files --> V
  A -- enqueue --> R
  R --> W
  R --> T
  W --> P
  W --> V
  T --> P
  T -- new weights --> V
```

| Service | Image / code | Role |
|---|---|---|
| `frontend` | `frontend/` (Vite build served by nginx) | the single-page app; proxies `/api` to the backend |
| `backend` | `backend/` (FastAPI + Uvicorn) | REST API, database access, interactive model calls |
| `worker` | same image, `worker.py` | background jobs on the default queue |
| `trainer` | same image, `worker.py` on the training queue | model training, so a long training never blocks pre-labelling |
| `db` | `postgres:16-alpine` | all metadata, annotations, logs |
| `redis` | `redis:7-alpine` | job queue (RQ) |

Without Docker (university JupyterHub lab) the same code runs with **SQLite instead of PostgreSQL
and Python threads instead of Redis/RQ** (`bash scripts/run_local.sh`); the API also serves the
built frontend. Only environment variables differ.

### Backend layers

```
backend/app/
├── main.py          FastAPI app, routers, static frontend (lab mode), startup (migrations, model preload)
├── config.py        all settings from environment / .env (thresholds, SAM3_MODE, STUDY_MODE, …)
├── db.py            engine + sessions (PostgreSQL or SQLite with busy timeout)
├── models.py        SQLAlchemy tables (data model below)
├── schemas.py       Pydantic request/response types
├── routers/         HTTP endpoints, one file per area
│   ├── projects.py      projects, labels, clone, export
│   ├── images.py        upload (EXIF-corrected), file, thumbnail, status, neighbours
│   ├── annotations.py   create/edit/delete/restore, bulk accept/reject, mask → polygon
│   ├── ai.py            model status, suggest, click/box segment, jobs, training, model versions
│   ├── telemetry.py     annotation sessions, events, statistics, CSV export
│   └── provenance.py    what happened to every AI proposal (JSON + CSV)
├── services.py      business logic (provenance, uncertainty score, training samples, …)
├── jobs.py          background jobs: suggest-all, score uncertainty, compare models, train
├── compare.py       model comparison on the project's own Done images
├── export.py        ZIP: images + COCO (polygons or RLE) + YOLO-seg + data.yaml + dataset card
├── geometry.py      mask ↔ polygon (pixel-edge tracing, IoU > 0.99), RLE, IoU
├── storage.py       file storage, EXIF orientation, thumbnails
└── ml/              model wrappers behind one registry
    ├── registry.py      loads models once, chooses the model for "auto", per-model thresholds
    ├── sam3_concept.py  SAM 3: text prompt (label name) → all instances
    ├── sam2_interactive.py  SAM 2.1 tiny: clicks/box → one mask; LRU cache of image embeddings
    ├── maskrcnn.py      COCO Mask R-CNN (zero-shot) + fine-tuning + project model
    ├── metrics.py, runtime.py, types.py
```

### Data model

```mermaid
erDiagram
  PROJECT ||--o{ LABEL : has
  PROJECT ||--o{ IMAGE : has
  PROJECT ||--o{ MODEL_VERSION : trains
  PROJECT ||--o{ JOB : runs
  IMAGE ||--o{ ANNOTATION : has
  LABEL ||--o{ ANNOTATION : classifies
  MODEL_VERSION ||--o{ ANNOTATION : proposed
  IMAGE ||--o{ ANNOTATION_SESSION : "worked on in"
  ANNOTATION_SESSION ||--o{ EVENT : logs
```

| Table | Key fields |
|---|---|
| `projects` | name, description |
| `labels` | name, colour, **prompt** (text sent to SAM 3; defaults to the name) |
| `images` | file, width, height, status (`unlabeled` / `in_progress` / `done`), uncertainty |
| `annotations` | COCO polygon, label, **source** (`manual`, `sam2`, `sam3`, `maskrcnn_coco`, `maskrcnn_project`), score, status (`pending`, `accepted`, `rejected`), edited; provenance: original outline and label, model version, corrections, rejected reason |
| `model_versions` | version, status, weights path, label ids, training parameters, metrics (incl. the training and validation image ids) |
| `jobs` | type, status, progress, message, result |
| `annotation_sessions` | image, mode (manual / assisted), active time, interaction counts, model and threshold used |
| `events` | session, time, type (canvas / button / key action, AI suggest, accept, …), payload |

Migrations: `alembic/versions/0001_initial_schema.py`, `0002_annotation_provenance.py`.

### How the AI is integrated

| Editor action | Request | What happens on the server |
|---|---|---|
| open an image | `POST /api/images/{id}/prepare` | SAM 2.1 computes the image embedding once and caches it |
| **AI Suggest** (`G`) | `POST /api/images/{id}/suggest` | the registry picks the model (`auto`: SAM 3 on GPU, else project model, else COCO Mask R-CNN); SAM 3 gets the label's prompt; masks → polygons; saved as `pending` annotations with score and model version |
| review (`A` / `X` / `Shift+A`) | `POST /api/annotations/bulk-status`, `PATCH /api/annotations/{id}` | status changes; below-threshold proposals are rejected with reason `below_threshold` on Done |
| click / box (`S`), refine | `POST /api/images/{id}/segment` | SAM 2.1 decodes a mask from the cached embedding (≈5 ms on GPU) |
| manual polygon / brush | `POST /api/images/{id}/annotations`, `/mask` | stored as `manual` |
| Pre-label all, most informative | `POST /api/projects/{id}/jobs/suggest-all`, `/jobs/score` | background job over all images |
| Train | `POST /api/projects/{id}/train` | trainer fine-tunes Mask R-CNN on Done images, keeps the best validation epoch, registers a new model version |
| Compare models | `POST /api/projects/{id}/jobs/compare-models` | every available model vs the project's accepted annotations (training images excluded) |
| Export | `GET /api/projects/{id}/export` | ZIP with images, COCO, YOLO-seg, dataset card |

```mermaid
sequenceDiagram
  participant E as Editor (browser)
  participant A as FastAPI
  participant M as Model registry
  participant D as Database
  E->>A: POST /images/{id}/suggest (label)
  A->>M: predict(image, prompt = label prompt)
  M-->>A: masks + scores
  A->>A: masks → polygons
  A->>D: save as pending (source, score, model version, original outline)
  A-->>E: proposals
  E->>E: review queue, least certain first
  E->>A: accept / reject / correct
  A->>D: status + provenance outcome
```

### Frontend

```
frontend/src/
├── pages/ProjectsPage.tsx   project list, new project with user-defined labels
├── pages/ProjectPage.tsx    images, labels & AI, Models tab (train, compare), export, statistics
├── pages/EditorPage.tsx     the annotation editor, keyboard shortcuts, review flow
├── components/AnnotationCanvas.tsx  Konva canvas: polygons, brush, vertices, zoom/pan
├── components/ReviewPanel.tsx       proposals sorted least certain first, confidence slider
├── components/ModelComparison.tsx   model info panel and comparison results
├── lib/api.ts, history.ts (undo/redo), geometry.ts, telemetry.ts (effort logging), types.ts
```

### Evaluation pipeline

The evaluation scripts in `eval/` import the same model wrappers and geometry code as the app,
so the numbers describe the models exactly as the app runs them. `eval/reproduce.sh` runs the
whole chain: split by video → guard against leakage → train → predict → evaluate → threshold
sweep → simulation → uncertainty review → learning curve → active learning → latency.

## Reproducing the evaluation

Everything in `docs/RESULTS.md` comes from the scripts in `eval/`. Step-by-step instructions,
including the lab setup, are in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

```bash
python eval/prepare_minneapple.py --split group     # split by video, writes split_manifest.json
SPLIT=group bash eval/reproduce.sh                   # train, predict, evaluate, simulate, ... (GPU)
bash scripts/snapshot_results.sh                     # copy key results to docs/results/
```

| Script | Question it answers |
|---|---|
| `prepare_minneapple.py`, `verify_split.py` | split by video; stops the run if a video is in two splits |
| `train.py` | fine-tunes Mask R-CNN, keeps the best validation epoch |
| `predict.py`, `evaluate.py` | mask/box AP, precision/recall/F1, failure categories with picture gallery |
| `threshold_sweep.py` | which threshold needs the fewest review actions (validation only) |
| `simulate_annotator.py` | actions per object: polygons vs clicks vs reviewing proposals |
| `learning_curve.py` | quality of the fine-tuned model with 20 … 470 training images |
| `uncertainty_review.py` | does "least certain first" find the proposals that need fixing earlier? |
| `prepare_wgisd.py` | grape-cluster test set for the second domain |
| `analyze_user_study.py` | user study: time, quality, bootstrap CI, Mann-Whitney, effect size, cost |
| `correction_report.py` | what happened to the AI proposals (from `provenance.csv`) |
| `latency_benchmark.py` | median / p95 time of each model |
| `selftest.py` | runs the pipeline on synthetic data, no downloads |

The user study can be re-analysed from the files in the repository:

```bash
R=docs/results/study/raw
python eval/analyze_user_study.py --gt $R/study_gt.json --out-dir /tmp/study \
  --participant P1 $R/P1_sessions.csv $R/P1_events.csv $R/P1_export.json \
  --participant P2 $R/P2_sessions.csv $R/P2_events.csv $R/P2_export.json \
  --participant P3 $R/P3_sessions.csv $R/P3_events.csv $R/P3_export.json
```

## Tests

```bash
cd backend && python -m pytest -q     # 60 tests: API, geometry, export, provenance, training, study analysis, split guard
python eval/selftest.py               # evaluation pipeline on synthetic data
python scripts/e2e_smoke.py           # headless browser runs the whole workflow with stand-in models
```

## Project structure

```
backend/    FastAPI app (app/), model wrappers (app/ml/), Alembic migrations, tests
frontend/   React + TypeScript + Konva editor
eval/       data preparation, evaluation, simulation, user-study analysis
scripts/    local launcher, model download, study set-up, end-to-end test, results snapshot
dataset/    exported annotated dataset (images + COCO + YOLO)
docs/       results, decisions, model card, annotation guide, user study, provenance, runbook, demo script
```

## Rules, licences and references

- All models are open checkpoints that are **downloaded and run locally** by this code; no hosted
  inference API is used.
- No existing annotation tool (CVAT, Label Studio, Roboflow, …) is forked, wrapped or embedded. The
  editor, review workflow, back end, training and evaluation are implemented in this repository; the
  canvas is drawn with the general-purpose library Konva.
- Pretrained models, datasets and libraries with their licences and citations: [`REFERENCES.md`](REFERENCES.md).
  MinneApple images are CC BY-NC-SA 3.0 US, WGISD is CC BY-NC 4.0, the SAM 3 weights are under the
  SAM License.
- The tools and models were approved by the course instructor on 19 Nov 2026.
