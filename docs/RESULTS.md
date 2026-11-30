# DenseLabel – evaluation results (30 Nov 2026)

All numbers below were produced by `SPLIT=group bash eval/reproduce.sh` on the lab GPU (NVIDIA RTX
A6000) and copied from the files in `data/results_grouped/` (key files in `docs/results/`). Nothing was estimated by hand.

## Setup
- **Dataset:** MinneApple detection/segmentation, 670 labelled images from 10 videos.
- **Split by video** (frames of one video never in two splits): train 470 images / 7 videos
  (17 522 apples), validation 100 images / 1 video (3 118 apples), test 100 images / 2 videos (7 539 apples).
  The test set is much denser (≈ 75 apples per image) than training (≈ 37) and validation (≈ 31).
- **Thresholds chosen on validation only** (`thresholds.env`): SAM 3 0.40, fine-tuned Mask R-CNN 0.30.
  COCO Mask R-CNN uses 0.50.
- **Second domain:** WGISD grape clusters (137 images), SAM 3 with the prompt "grape cluster", no training.

## 1. Model quality on the test split (100 images, 7 539 apples)

| Model | Training on apples | mask AP | AP50 | AP75 | Precision | Recall | F1 | mean IoU (matched) |
|---|---|---|---|---|---|---|---|---|
| SAM 3 (text prompt "apple") | none | **0.324** | **0.729** | **0.242** | 0.790 | **0.726** | **0.757** | 0.736 |
| Mask R-CNN, COCO weights | none | 0.202 | 0.448 | 0.144 | 0.753 | 0.292 | 0.421 | 0.754 |
| Mask R-CNN, fine-tuned (470 images) | yes | 0.183 | 0.371 | 0.155 | 0.728 | 0.328 | 0.452 | 0.763 |

Precision/recall/F1: one-to-one matching at IoU 0.5 at the validation-selected threshold.

### Per test video (computed from `per_image.csv`)

| Test video | images | apples / image | SAM 3 F1 | fine-tuned F1 | COCO F1 |
|---|---|---|---|---|---|
| 20150921_131729 | 34 | 31 | 0.65 | **0.69** | 0.56 |
| 20150919_174151 | 66 | 98 | **0.78** | 0.38 | 0.39 |

**Interpretation.** On the test video that resembles the training data (≈ 31 apples per image) the
fine-tuned model is slightly better than SAM 3. On the very dense video (≈ 98 mostly small apples
per image) its recall drops to 0.25 while SAM 3 keeps 0.71. On validation (1 video, ≈ 31 apples per
image) the fine-tuned model also looked better (F1 0.733 vs 0.691 for SAM 3 at the chosen
thresholds), i.e. **model selection on a single validation video did not transfer to a denser test
video**. This is reported as a finding, not hidden.

## 2. Failure analysis (test split, share of all errors)

| Category | SAM 3 | COCO | fine-tuned |
|---|---|---|---|
| missed_small (GT < 32×32 px not found) | 31.3 % | 71.6 % | 70.5 % |
| coarse_boundary (matched, IoU < 0.75) | 47.3 % | 13.9 % | 14.0 % |
| background_fp (prediction on no apple) | 17.3 % | 5.3 % | 7.8 % |
| missed / merged / duplicate / poor localisation | 4.1 % | 9.3 % | 7.6 % |

- The Mask R-CNN models mainly **miss small apples**; SAM 3 finds them but its **outlines are often
  too coarse** for IoU ≥ 0.75.
- SAM 3's background false positives include apples on rows further back and on the ground, which
  the MinneApple ground truth does not label (docs/ANNOTATION_GUIDE.md): partly a labelling-convention
  difference, not only a model error. Its precision is lowest on sparse images (0.45 on images with ≤ 20 apples).
- Picture galleries: `eval_*_test/failures/`.

## 3. Effort saved – simulated annotator (40 test images, 4 114 apples)

Interactions per apple to reach a required mask quality (IoU with the ground truth). Manual =
polygon clicks; click-SAM = SAM 2.1 clicks with fallback to a polygon after 3 unsuccessful clicks;
concept = review AI proposals (accept/reject) and fix the rest with clicks.

| Required IoU | manual | click-SAM | SAM 3 proposals | saving SAM 3 vs manual | fine-tuned proposals | saving fine-tuned vs manual |
|---|---|---|---|---|---|---|
| 0.50 | 4.84 | 2.26 | **0.97** | **80.0 %** | 1.86 | 61.6 % |
| 0.75 | 5.88 | 5.09 | 5.09 | 13.6 % | 4.99 | 15.3 % |
| 0.85 | 6.76 | 9.10 | 10.15 | **−50.0 %** | 9.46 | −39.8 % |

**Interpretation.** AI assistance saves most effort when a rough outline is enough (IoU 0.5: SAM 3
proposals need 80 % fewer interactions). At IoU 0.75 the saving is small, and at IoU 0.85 AI is
slower than drawing polygons, because correcting coarse masks of tiny apples takes more clicks.
Limitations: the simulated manual annotator places polygon vertices perfectly (optimistic for the
manual baseline at high IoU); the ground-truth outlines themselves are rough (mean matched IoU of
all models ≈ 0.74–0.76), so IoU 0.85 is a very strict target. The real user study measures time.

## 4. Learning curve (fine-tuned Mask R-CNN, same test split)

| Training images | 20 | 47 (10 %) | 118 (25 %) | 235 (50 %) | 470 (100 %) |
|---|---|---|---|---|---|
| mask AP | 0.129 | 0.107 | 0.158 | 0.173 | 0.183 |
| F1 | 0.377 | 0.304 | 0.381 | 0.419 | 0.452 |

Each point is one training run on one random subset (seed 42). The 20-image model scoring higher
than the 47-image model shows how much a single small subset varies (which videos and frames it
happens to contain); with more time, several subsets per size would be averaged.

SAM 3 zero-shot: mask AP 0.324. The fine-tuned model **did not reach SAM 3** within the available
470 training images; the gain from 235 to 470 images is small (AP +0.010).

### Over- or underfitting? (full model, `maskrcnn_full.history.json`)

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|
| training loss | 1.562 | 1.084 | 1.004 | 0.970 | 0.924 | 0.883 | 0.817 | 0.744 | 0.685 | 0.643 |
| validation mask AP | 0.271 | 0.230 | 0.284 | **0.297** | 0.275 | 0.278 | 0.252 | 0.259 | 0.259 | 0.249 |

Training loss falls in every epoch, but validation AP is highest at epoch 4 and lower afterwards:
the model starts to **overfit** the 7 training videos after a few epochs. It is not underfitting
(training loss and validation AP both improve strongly in the first epochs). The epoch-4 weights
are kept (early stopping by validation AP). Test AP (0.183) is lower than validation AP (0.297)
because the test video is much denser – a distribution shift, not leakage.

## 5. Generalisation to a second domain – grapes (WGISD, 137 images, no training)

| Model | mask AP | AP50 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| SAM 3, prompt "grape cluster", threshold 0.40 | 0.536 | 0.829 | 0.620 | 0.855 | 0.719 |

Main errors: background false positives (33 %), merged neighbouring clusters (27 %), coarse
boundaries (25 %). The threshold was taken over from the apple validation split (not tuned on grapes).

## 5b. New domains with mixed classes (`eval/generalization_test.py`, SAM 3, threshold 0.40, no training)

| | Animals (COCO val2017) | Litter (TACO) |
|---|---|---|
| images / objects | 25 / 80 | 25 / 116 |
| prompts | bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe | bottle, can, bottle cap, cup, cigarette, plastic bag |
| mask AP (class-aware) / AP50 | 0.687 / 0.935 | 0.444 / 0.622 |
| precision / recall / F1 (right object and label) | 0.718 / 0.925 / 0.809 | 0.528 / 0.560 / 0.544 |
| F1 ignoring the label | 0.831 | 0.594 |
| mean IoU matched | 0.858 | 0.858 |
| median time per image | 0.41 s | 2.2 s |

Animals: mistakes are mostly names (cow→horse 5, cat→dog 3); COCO images may overlap with SAM 3's
pre-training data. Litter: 30 of the 51 missed objects are cigarette butts (tiny, below threshold);
crumpled plastic and cans are confused with bottles. Matched outlines are equally good in both (IoU 0.86).

Demo projects in the app with the same models: 6 pets (Oxford-IIIT Pet) all found and accepted
unchanged, 6–9 s per image; 6 single bottles/cans (TrashNet) 5 found, 1 drawn by hand; 13 TACO
images accepted without correction reach F1 0.45 against the TACO ground truth (cigarettes missing).

## 6. Speed (20 test images, RTX A6000)

| Operation | median | p95 |
|---|---|---|
| SAM 2.1 first click (image embedding + mask) | 48 ms | 54 ms |
| SAM 2.1 further click (cached embedding) | 5 ms | 12 ms |
| SAM 3 "AI Suggest" (one text prompt) | 588 ms | 623 ms |
| Mask R-CNN COCO | 432 ms | 489 ms |
| Mask R-CNN fine-tuned | 173 ms | 199 ms |

All interactive operations are well below one second on the GPU.

CPU only (lab server, GPU hidden, 5 test images, 5 clicks each – the p95 values rest on few calls):

| Operation | median | p95 |
|---|---|---|
| SAM 2.1 first click | 779 ms | 3 603 ms |
| SAM 2.1 further click (cached) | 65 ms | 1 425 ms |
| SAM 3 "AI Suggest" | 7 236 ms | 12 487 ms |
| Mask R-CNN COCO | 1 603 ms | 1 889 ms |
| Mask R-CNN fine-tuned | 1 103 ms | 1 214 ms |

Without a GPU, clicks stay interactive and Mask R-CNN takes about a second per image, but SAM 3 needs
about 7 s per suggestion; `SAM3_MODE=auto` therefore uses SAM 3 only on a GPU.

## 7. Uncertainty-guided review (`eval/uncertainty_review.py`, test split)

Does reviewing AI proposals "least certain first" find the proposals that need correction (false
positive, or IoU < 0.75 with the true apple) earlier than a random order? The combined score
(confidence, small mask, touching the border, overlap, low box fill) was fitted on the validation
split only.

| | SAM 3 (threshold 0.40) | fine-tuned (threshold 0.30) |
|---|---|---|
| proposals on test | 6 936 | 3 393 |
| need correction | 4 226 (60.9 %) | 1 855 (54.7 %) |
| missed apples (not reachable by review) | 2 062 of 7 539 | 5 068 of 7 539 |
| ROC-AUC confidence / combined | 0.720 / 0.781 | 0.654 / 0.826 |

Share of all proposals-needing-correction found after reviewing 20 % of each image's proposals
(as in the editor's queue):

| Order | SAM 3 | fine-tuned |
|---|---|---|
| random | 20.0 % | 19.9 % |
| confidence (editor today) | 28.1 % | 28.2 % |
| combined score | 29.2 % | 33.5 % |
| oracle (upper bound) | 32.8 % | 36.5 % |

Error rate among the first 20 % reviewed: SAM 3 random 61 % → confidence 86 % → combined 89 %;
fine-tuned random 55 % → confidence 77 % → combined 92 %.

**Interpretation.** Both review orders clearly beat random review; the combined score adds most
for the fine-tuned model. The largest weight is on "small mask": small apples are the ones whose
outline most often misses IoU 0.75. Limits: most proposals needing correction are coarse
outlines measured against rough ground truth; missed apples cannot be found by reviewing
proposals at all. Confidence is used as a review signal, not as a calibrated probability. The
editor currently orders by confidence; using the combined score in the editor is future work.

## 7b. Active learning vs random selection (`eval/active_learning.py`, test split)

Start: the 20-image learning-curve model. It scored the other 450 training images with the app's
uncertainty function (sum of binary entropies); the 27 most uncertain were added (active), or 27
random ones with 3 seeds. Same training recipe and seed for every arm.

| arm | training images | apples | mask AP | F1 |
|---|---|---|---|---|
| starting set | 20 | 698 | 0.129 | 0.377 |
| active (27 most uncertain) | 47 | 2 408 | 0.121 | 0.346 |
| random, seed 1 | 47 | 1 681 | 0.104 | 0.232 |
| random, seed 2 | 47 | 1 601 | 0.104 | 0.288 |
| random, seed 3 | 47 | 1 522 | 0.163 | 0.407 |

Active mask AP 0.121 vs random mean 0.124 (range 0.104–0.163); F1 0.346 vs 0.309 (0.232–0.407):
inside the random spread, so **no evidence that uncertainty ordering helps here**. 21 of the 27
chosen images come from one video (summed entropy favours crowded images); single runs at 47 images
are noisy (two random arms score below the 20-image start). Diversity-aware selection and repeated
runs would be needed.

## 8. User study (3 participants, `eval/analyze_user_study.py`, files in `docs/results/study/`)

Protocol in `docs/USER_STUDY.md`. 6 held-out test images with at most 40 apples, each participant
annotated images by hand and with SAM 3 suggestions (threshold 0.40). Sessions were measured by
rules fixed before the analysis (the session holding the first "Done" of an image; sessions after
Done or opened in the other mode before switching are excluded): **18 measured, 27 excluded**.
Deviations: one participant did all images by hand, so only 4 measured sessions are AI-assisted.

| | manual | AI-assisted (SAM 3) |
|---|---|---|
| measured image sessions | 14 | 4 |
| median seconds per ground-truth apple | 4.16 | 1.33 |
| median actions per ground-truth apple | 2.89 | 0.29 |
| precision / recall / F1, IoU 0.5 (pre-registered) | 0.03 / 0.02 / 0.02 | 0.43 / 0.80 / 0.56 |
| precision / recall / F1, IoU 0.25 (post hoc) | 0.42 / 0.27 / 0.33 | 0.49 / 0.92 / 0.64 |

- **Time saved per apple: 68.1 %** (bootstrap 95 % CI 33.1–77.4 %), Mann-Whitney U (manual slower)
  p = 0.0039, rank-biserial effect size 0.86 (large).
- The manual F1 is close to zero because participants drew many quick 3-point polygons (best IoU
  with the true apple ≈ 0.23); the IoU 0.25 metric was added after seeing this and is labelled post hoc.
- AI waiting time was 0.6–0.9 s per suggestion.

**Cost estimate** (extrapolation from the medians: 1,000 images like the test split, 75.4 apples
each, German minimum wage €13.90/h since 1 Jan 2026):

| workflow | s per apple | hours | cost |
|---|---|---|---|
| manual | 4.16 | 87.0 | €1,209 |
| AI-assisted | 1.33 | 27.7 | €386 |

The manual figure is a lower bound: these manual outlines were much rougher than the AI ones.

## 9. Exported dataset and correction rates (`dataset/denselabel_minneapple30`)

30 unlabelled MinneApple test images annotated by one annotator with SAM 3 + review, 68 min active
time, 1,038 apples (≈ 3.9 s per apple). From `provenance.csv` (`eval/correction_report.py`):

| SAM 3 proposals | count | share of shown |
|---|---|---|
| shown and accepted unchanged | 1,027 | 44.2 % |
| shown and rejected | 1,295 | 55.8 % |
| below threshold, never shown | 3,243 | – |
| apples drawn by hand | 11 | – |

Most rejections were apples on rows further back and on the ground, which the MinneApple convention
does not label (docs/ANNOTATION_GUIDE.md) – the same pattern as the background false positives in §2.

## Limitations
- Validation is one video and test two videos; results reflect these scenes.
- Test videos come from the same orchard (10 videos from 6 rows).
- Mask quality is measured against rough ground-truth outlines.
- Simulated effort counts interactions, not seconds.
- The user study is small (3 participants, 4 measured AI-assisted sessions) and participants were
  not trained annotators; its numbers are indicative, not general.
- The exported dataset has one annotator and no agreement check.
