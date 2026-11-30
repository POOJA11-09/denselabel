# Provenance of AI annotations and uncertainty-guided review

## What is stored (database migration `0002_annotation_provenance`)
Every annotation that comes from a model (SAM 3, SAM 2.1 click/box, Mask R-CNN COCO or project
model) keeps, in addition to its current geometry:

| Field | Meaning |
|---|---|
| `original_segmentation`, `original_label_id` | the proposal exactly as the model produced it – never changed afterwards |
| `source`, `model_version_id`, `score` | which model (and project model version) proposed it, with its confidence |
| `corrections` | number of human edits of the outline or label (refine, vertex edit, brush, label change) |
| `status`, `rejected_reason` | accepted / pending / rejected; `user` = a person rejected it, `below_threshold` = it was hidden and rejected automatically at Done |

Manual annotations have no provenance. Annotations created before the migration show `unknown`.
Nothing existing is changed by the migration (only new nullable/defaulted columns).

## Outcome per AI proposal (`/api/projects/{id}/provenance.csv`, Statistics tab)
| Outcome | Rule |
|---|---|
| accepted_unchanged | accepted, mask IoU(original, final) ≥ 0.99, same label |
| minor_correction | accepted, IoU ≥ 0.85, same label |
| major_correction | accepted, IoU < 0.85, or label changed |
| rejected | rejected or deleted by a person |
| hidden_rejected | below the confidence threshold – never shown, not a human decision |
| not_reviewed | still pending |

The thresholds 0.99 / 0.85 were fixed before the user study. `eval/correction_report.py` combines
the files of several participants.

Not measured: the review time per single annotation (time is measured per image session).

## Uncertainty-guided review (`eval/uncertainty_review.py`)
The editor's review queue shows AI proposals least confident first. The script tests on data with
ground truth whether this order finds the proposals that need correction (false positive, or
IoU < 0.75 with the true object) earlier than a random order, and whether a combined score
(confidence, small mask, touching the border, overlap with another proposal, low box fill) helps.
The combined score is fitted on the **validation** split only; the test split is used only to
report the result. Confidence scores are treated as review signals, not as calibrated
probabilities. Objects the model missed cannot be found by reviewing proposals and are reported
separately.
