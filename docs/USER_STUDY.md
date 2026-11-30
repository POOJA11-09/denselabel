# User study protocol – manual vs AI-assisted annotation

**Question:** Does AI assistance reduce annotation time and interactions per object in dense orchard
images *without lowering annotation quality*?

Everything in this file is fixed **before** the first participant starts. Changes after that point
must be reported as deviations in the report.

## 1. Registered conditions (fill in the values BEFORE the study, from the lab output)

| Condition | AI model | Weights / version | Threshold | Prompt mode |
|---|---|---|---|---|
| Manual | none (polygon, brush, box tools only) | – | – | – |
| AI-assisted | `maskrcnn_project` = Mask R-CNN fine-tuned on the **grouped** MinneApple train split | `data/results_grouped/maskrcnn_full.pt`, registered as project model version v__ | `THRESHOLD_PROJECT` = ____ (from `data/results_grouped/thresholds.env`, chosen on the validation split) | SAM 2.1 refine, 1-click mode ON (`STUDY_ONE_CLICK=true`, locked in the editor) |

- The AI Suggest model is set to **Fine-tuned (project)** in Project settings, not *auto*.
- The threshold is **not** chosen by hand: it is the validation-selected value written by
  `eval/reproduce.sh`. Participants may move the slider; every change is logged (`config_changes`).
- The editor shows the active configuration in the top bar (e.g. `AI: maskrcnn_project · threshold 0.xx · 1-click`)
  and every session stores it (`cfg_model`, `cfg_threshold`, `cfg_one_click` in sessions.csv).
- SAM 3 is **not** used in the study (it is evaluated offline only), so the condition is one fixed model.

## 2. Images

Created once with a fixed seed from the **grouped test split** (videos never seen in training or
threshold selection):

```bash
python scripts/make_study_set.py --stratify --gt data/minneapple_grouped/test.json \
    --n 12 --practice 2 --out data/study_images --seed 7
```

- 12 study images spread over the whole range of apples per image, paired by apple count:
  one image of each pair goes to **set A**, the other to **set B** → two sets of 6 with matched difficulty.
- 2 **practice images** (near the median count). They are used for training only and never analysed.
- `data/study_images/manifest.json` records files, apple counts and the seed (goes into the report).

## 3. Design – within-subject, counterbalanced

Every participant annotates one set manually and the other set with AI. Both the set↔condition
assignment and the order are counterbalanced:

| Participant | First block | Second block |
|---|---|---|
| P1 | set A – manual | set B – AI-assisted |
| P2 | set A – AI-assisted | set B – manual |
| P3 | set B – manual | set A – AI-assisted |
| P4 (if available) | set B – AI-assisted | set A – manual |

Across P1+P2 (and P3+P4) every image is annotated in both conditions → paired comparison per image.

## 4. Setup per participant (study lead)

1. In `.env`: `STUDY_MODE=true` (blocks "pre-label all images" and locks the click mode),
   `STUDY_ONE_CLICK=true`, `THRESHOLD_PROJECT=<registered value>`; restart the app.
2. Create one project per participant (`Study P1`, …) with label `apple`, upload set A + set B only.
3. Register the fine-tuned model to the project:
   `python scripts/register_model.py --project "Study P1" --weights data/results_grouped/maskrcnn_full.pt`
   and set *AI Suggest model* = Fine-tuned (project).
4. Check before the participant sits down – must print `RESULT: READY`:
   ```bash
   python scripts/check_study_setup.py --project "Study P1" --manifest data/study_images/manifest.json \
       --expect-threshold <registered value> --expect-one-click true
   ```
   It fails if `STUDY_MODE` is not `true`, the click mode or threshold differs from section 1, the
   project already contains annotations or pre-labelled proposals, earlier sessions, wrong images,
   a missing model, or a database that cannot be written.
5. Practice images go into a separate project (`Practice`) – never into the study projects.

## 5. Procedure

1. Read the consent text (section 8).
2. **Practice (max. 5 min):** show the annotation rule with the two example pictures in
   `docs/ANNOTATION_GUIDE.md` (1 min), then one practice image manually and one with AI in the
   `Practice` project. Explain the tools; questions are allowed only here.
3. Participant enters their id (P1…) in the editor and the study lead sets the mode (top right)
   before the first image of a block. The study lead checks the top-bar badge.
4. Task instruction (identical for both conditions, read aloud from this file): *"Outline every
   apple on the front tree row – the trees closest to the camera – that is at least partly visible.
   Ignore apples on trees further back and apples on the ground. Work as you would for a real
   dataset: accurate, but not pixel-perfect. Press Done when the image is finished."*
   This is the labelling convention of the MinneApple ground truth (docs/ANNOTATION_GUIDE.md), so
   participants are scored against the rule they were given.
5. Press **Done** after each image. Do not reopen finished images. No help from the study lead
   during timed images.
6. **One participant at a time** (sequential sessions): the lab runs SQLite, which is safe for one
   annotator at a time but is not built for several people writing simultaneously.
7. After both blocks: download `sessions.csv`, `provenance.csv` (Statistics tab) and the export
   ZIP of the project.

## 6. Measures

- **Primary:** active time per object (seconds, pauses > 30 s excluded).
- **Secondary:** interactions per object = deliberate canvas actions (polygon point, brush stroke,
  box, SAM click, vertex edit, selecting an object) + buttons/controls in toolbar and review panel
  (accept, reject, refine, AI suggest, tool change, threshold, …) + handled keyboard shortcuts.
  Pan, zoom, fit and previous/next navigation are **not** counted. Interaction counts are a
  secondary measure; time is the primary measure.
- **Quality:** against ground truth – F1 at IoU 0.5, mean IoU, share of objects with IoU ≥ 0.9.
- **What happened to each AI proposal** (provenance, recorded automatically): accepted unchanged
  (mask IoU original→final ≥ 0.99), minor correction (≥ 0.85), major correction (< 0.85 or label
  changed), rejected; proposals below the threshold are never shown and are reported separately.
  `python eval/correction_report.py --provenance P1_provenance.csv P2_provenance.csv P3_provenance.csv --out-dir data/results_grouped/study_corrections`
- Analysis (the `--expect-*` values are the registered ones from section 1):
  ```bash
  python eval/analyze_study.py --gt data/minneapple_grouped/test.json --sessions … --exports … \
      --expect-model maskrcnn_project --expect-threshold <registered value> --expect-one-click true \
      --out-dir data/results_grouped/study
  ```

## 7. Exclusion criteria (decided in advance)

A session (one participant × one image) is excluded if, and only if:

1. `telemetry_errors > 0` in sessions.csv (the interaction log was incomplete) – applied automatically by `analyze_study.py`;
2. the image was re-opened after Done, or the participant was interrupted by something outside the
   task for more than 2 minutes (the study lead notes this during the session);
3. the logged configuration differs from section 1 (`cfg_model`, initial `cfg_threshold`, `cfg_one_click`;
   manual sessions must show model `none`) – applied automatically by `analyze_study.py`, which lists
   every such session with the reason (`config_mismatches` in study_summary.json);
4. a technical failure (app crash, "NOT saved" error) – note the image and the time.

Excluded sessions are listed in the report with their reason. Nothing else is removed, and
participants are never excluded because of their results.

## 8. Consent (read to each participant)

> You are helping to evaluate an annotation tool for a university exam project. The tool records how
> long you work on each image and which actions you take (clicks on tools, keys). No personal data
> except a pseudonym (P1, P2, …) is stored. You can stop at any time. The results are reported only
> in aggregate.

## 9. Threats to validity (put into the report)

- Small sample (3–4 participants, 36–48 image sessions) → report medians and bootstrap CIs; treat p-values as indicative.
- Participants are students, not professional annotators.
- Learning effects are reduced by counterbalancing and practice images, not eliminated.
- One domain (apples), one GPU; model latency affects only the assisted condition (logged as `ai_wait_seconds`).
- Test videos come from the same orchard rows as training videos (10 videos from 6 rows) – the group split prevents frame leakage, not orchard-level similarity.
- The study author is also a participant (possible bias) – report results with and without P1.
- The front-row rule needs judgement at the edges (where does the front row end?); the same rule
  and example pictures are given to every participant, and boundary cases affect both conditions.
