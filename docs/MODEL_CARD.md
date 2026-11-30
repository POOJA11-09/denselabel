# Model card – DenseLabel fine-tuned Mask R-CNN (apples)

| | |
|---|---|
| Architecture | Mask R-CNN, ResNet-50-FPN v2 (torchvision), COCO-pretrained, new 2-class heads (background, apple) |
| Training data | MinneApple, training split grouped by video: 470 images from 7 videos, 17,522 apples (`eval/prepare_minneapple.py --split group`, seed 42) |
| Validation | 100 images from 1 video (3,118 apples); best epoch by validation mask AP |
| Training | `eval/train.py`: SGD, lr 0.01, batch 4, 15 epochs, seed 42; 24 minutes on an NVIDIA RTX A6000 |
| Training curve | training loss fell every epoch (1.56 → 0.64); validation mask AP peaked at epoch 4 (0.297) and fell to 0.249 by epoch 15 → overfitting after epoch 4; the epoch-4 weights are kept |
| Evaluation | MinneApple test split by video: 100 images from 2 videos, 7,539 apples; never used for training or threshold selection |
| Results (test) | mask AP 0.183, AP50 0.371, AP75 0.155; at threshold 0.30 (chosen on validation): precision 0.728, recall 0.328, F1 0.452 |
| Results by test video | sparse video (31 apples/image): F1 0.69 · dense video (98 apples/image): F1 0.38, recall 0.25 |
| Comparison | SAM 3 zero-shot on the same split: mask AP 0.324, F1 0.757 |
| Speed | 173 ms per image (median, RTX A6000) |
| Intended use | pre-labelling apples in orchard images inside DenseLabel, always followed by human review |
| Not intended for | yield estimation without review; denser scenes or other camera set-ups without re-training; other fruit |
| Known failure modes | misses small apples (70.5 % of its errors), coarse boundaries (14.0 %), background false positives (7.8 %) |
| Licence | weights derived from torchvision COCO weights (BSD-3-Clause), trained on MinneApple (CC BY-NC-SA 3.0 US): non-commercial use, share alike. Weights are not part of the repository (`*.pt` ignored); retrain with `eval/reproduce.sh` |
