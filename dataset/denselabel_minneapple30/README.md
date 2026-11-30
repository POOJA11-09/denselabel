# MinneApple dataset (DenseLabel)

Annotated with **DenseLabel** (AI-assisted, human-reviewed). Every annotation in this export
was created or accepted by a human annotator in the DenseLabel editor.

- Images: 30
- Instances: 1038
- Exported: 2026-11-30T04:28:48.791233+00:00

## Instances per class
- apple: 1038

## How the annotations were created
- source `manual`: 11
- source `sam3`: 1027
- AI proposals edited by the annotator before acceptance: 0

`manual` = drawn by hand; `sam3`/`maskrcnn_*` = AI proposal accepted (possibly edited);
`sam2` = created interactively with clicks.

## Formats
- `annotations/instances.json`: COCO instance segmentation (polygons, absolute pixels).
- `labels/` + `data.yaml`: YOLO segmentation format (one polygon per instance, normalised).

## Description
30 images from the official MinneApple detection *test* folder (orchard rows 'Dataset 1-4', front and back), which ship without labels in `detection.tar.gz`. None of them was used for training, validation, threshold selection or the user study.

## Annotation protocol
- Label `apple`, one instance mask per apple, following the MinneApple convention: only apples on the
  **front tree row**; apples on rows further back and fallen apples are not labelled
  (DenseLabel `docs/ANNOTATION_GUIDE.md`).
- Workflow per image: SAM 3 AI Suggest (prompt "apple", threshold 0.40) -> the annotator rejected wrong
  proposals (background rows, ground, leaves) -> accepted the rest -> added missed apples by hand.
- One annotator, 68 minutes of active work for the 30 images (about 3.9 s per final apple).

## What happened to the AI proposals (provenance)
| | count |
|---|---|
| SAM 3 proposals shown and accepted unchanged | 1,027 (44.2 %) |
| SAM 3 proposals shown and rejected by the annotator | 1,295 (55.8 %) |
| proposals below the threshold, never shown | 3,243 |
| apples drawn by hand | 11 |

## Limitations
- Single annotator, no second-annotator agreement check.
- Outlines are SAM 3 masks accepted unchanged; boundaries can be coarse on small apples
  (see the DenseLabel report, failure analysis).
- The front-row rule needs judgement where rows overlap.

## Licence and citation
The images come from MinneApple and are licensed **CC BY-NC-SA 3.0 US**
(Attribution-NonCommercial-ShareAlike). This dataset (images + annotations) is shared under the same
licence. Cite:

Haeni, N., Roy, P., Isler, V. (2019). MinneApple: A Benchmark Dataset for Apple Detection and Segmentation.
Data Repository for the University of Minnesota, http://hdl.handle.net/11299/206575 ·
Häni, Roy, Isler, IEEE Robotics and Automation Letters 5(2), 2020, doi:10.1109/LRA.2020.2965061.
