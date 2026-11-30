# Annotation guide – what counts as an apple

DenseLabel uses one rule for the user study, for the exported dataset and for interpreting the
evaluation. It follows the labelling convention of the MinneApple ground truth, which was checked
visually on ground-truth overlays (eval Phase 1 check, `~/dl_audit/gt_overlay_*`).

## The rule

**Outline every apple on the front tree row – the trees closest to the camera – that is at least
partly visible.**

| Label it | Do not label it |
|---|---|
| Apples on the front tree, also when partly hidden by leaves | Apples on trees in rows further back |
| Small or partly cut-off apples at the image border | Fallen apples on the ground |
| Each apple separately, also in clusters | Apple-coloured leaves, reflections, blur you cannot identify |

**Quality:** accurate but not pixel-perfect – the outline should follow the visible part of the
apple; the ground-truth outlines are also fairly rough.

## Examples from the MinneApple ground truth (green = labelled)

![Front row labelled densely; red apples on the rows behind and fallen apples are not labelled](img/gt_rule_front_row.jpg)

*Front tree: green apples labelled densely. Red apples on the trees behind (right) and fallen
apples (bottom) are not labelled.* – image `20150921_131625_image501`

![Only a few apples on the near tree are labelled; yellow apples on trees further back are not](img/gt_rule_sparse_val_video.jpg)

*Only the few apples on the near tree are labelled; the many yellow apples on the trees further
back and the apples on the ground are not.* – image `20150919_174730_image206` (validation video)

## Consequences for the evaluation (for the report)

- A model prompted with the concept "apple" (SAM 3) also finds apples on background rows and on
  the ground. The ground truth counts these as false positives (`background_fp`), although they
  are apples: this is a **difference in labelling convention, not only a model error**. The
  failure gallery should show such cases separately.
- The validation split of the grouped evaluation is one video (`20150919_174730`), in which many
  visible background apples are unlabelled. Thresholds chosen on it tend to favour precision;
  this is reported as a limitation.
- The fine-tuned Mask R-CNN learns this convention from the training labels; zero-shot models do
  not. Whether this changes the comparison is checked with the evaluation results, not assumed.

## Data leakage example (why the split is by video)

![Old random split: a test image and its nearest training image are almost identical](img/leakage_pair_old_split.jpg)

*Old image-level split: a test image (left) and its most similar training image (right), pixel
correlation 0.99 – neighbouring frames of the same video. The grouped split
(`eval/prepare_minneapple.py --split group`) keeps whole videos in one split.* The MinneApple
codebook confirms that the images were extracted from video sequences.

Images: MinneApple (Häni, Roy, Isler 2019, http://hdl.handle.net/11299/206575), licensed
CC BY-NC-SA 3.0 US; overlays drawn by the DenseLabel Phase 1 check.
