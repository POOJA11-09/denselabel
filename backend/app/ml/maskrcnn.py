"""Mask R-CNN (torchvision, ResNet-50-FPN v2) - COCO zero-shot fallback and project fine-tuning.

Two roles:
1. COCO-pretrained, zero-shot: works for any label whose name is a COCO category (e.g. "apple").
   Needs no gated weights, so the app has an automatic assistant out of the box.
2. Fine-tuned on the accepted annotations of a project ("Train model" button / eval scripts).
   This is the model work done in this project: a closed-set detector specialised on the user's
   data, which can be compared against open-vocabulary SAM 3.
"""
from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from ..geometry import polygons_to_mask, rle_to_mask
from .runtime import get_device, inference_lock, model_device
from .types import InstancePrediction, ModelUnavailable

log = logging.getLogger(__name__)

# Dense scenes: MinneApple images contain up to a few hundred apples, the torchvision default
# (100 detections per image) would silently cut recall.
MAX_DETECTIONS = 300


def build_model(num_classes: int | None = None, pretrained: bool = True):
    """num_classes=None -> COCO head (91 classes). Otherwise replace box & mask heads."""
    import torchvision
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(
        weights=weights, weights_backbone=None, box_detections_per_img=MAX_DETECTIONS
    )
    if num_classes is not None:
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        in_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_mask, 256, num_classes)
    return model


def coco_category_names() -> list[str]:
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights

    return list(MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"])


def _to_tensor(image: PILImage.Image):
    import torchvision.transforms.functional as F

    return F.to_tensor(image.convert("RGB"))


class MaskRCNNPredictorWrapper:
    """Inference wrapper.

    class_map maps model class index -> output class index (index into the caller's label list).
    For the COCO model it maps COCO category ids of matching names; for fine-tuned models it is
    the identity shifted by one (index 0 is background).
    """

    def __init__(self, name: str, model=None, weights_path: str | Path | None = None, num_classes: int | None = None):
        self.name = name
        self.device = model_device(model) if model is not None else get_device()
        self._model = model
        self.weights_path = Path(weights_path) if weights_path else None
        self.num_classes = num_classes
        self.error: str | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch

            t = time.time()
            if self.weights_path is None:
                model = build_model(None, pretrained=True)
            else:
                model = build_model(self.num_classes, pretrained=False)
                state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
                model.load_state_dict(state)
            self._model = model.to(self.device).eval()
            log.info("Loaded %s on %s in %.1fs", self.name, self.device, time.time() - t)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            raise ModelUnavailable(f"Mask R-CNN '{self.name}' could not be loaded: {self.error}") from exc

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def predict(
        self,
        image: PILImage.Image,
        class_map: dict[int, int],
        threshold: float = 0.3,
        mask_threshold: float = 0.5,
    ) -> list[InstancePrediction]:
        import torch

        self.load()
        with inference_lock(), torch.inference_mode():
            out = self._model([_to_tensor(image).to(self.device)])[0]
        preds: list[InstancePrediction] = []
        labels = out["labels"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        masks = out["masks"].cpu().numpy()[:, 0] if len(labels) else np.zeros((0, image.height, image.width))
        for lab, score, m in zip(labels, scores, masks):
            if score < threshold or int(lab) not in class_map:
                continue
            binary = m >= mask_threshold
            if binary.any():
                preds.append(InstancePrediction(mask=binary, score=float(score), class_index=class_map[int(lab)]))
        return preds


def coco_class_map(label_names: list[str]) -> dict[int, int]:
    """Map COCO category ids to positions in label_names when names match (case-insensitive)."""
    cats = [c.lower() for c in coco_category_names()]
    out: dict[int, int] = {}
    for i, name in enumerate(label_names):
        key = name.strip().lower()
        for alias in {key, key.rstrip("s")}:  # "apples" -> "apple"
            if alias in cats:
                out[cats.index(alias)] = i
                break
    return out


# ------------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------
@dataclass
class TrainSample:
    image_path: str
    height: int
    width: int
    # list of (polygons, class_index) where class_index starts at 1 (0 = background)
    instances: list[tuple[list[list[float]], int]] = field(default_factory=list)
    # alternatively, precomputed masks as bool arrays or COCO RLE dicts (used by eval scripts).
    # RLE keeps memory low: 470 images x 40 full-resolution boolean masks would need ~17 GB.
    masks: list[tuple[np.ndarray | dict, int]] | None = None
    # id of the DenseLabel image (recorded so model comparisons can exclude training images)
    image_id: int | None = None


class _Dataset:
    def __init__(self, samples: list[TrainSample], train: bool):
        self.samples = samples
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import torch

        s = self.samples[idx]
        img = PILImage.open(s.image_path).convert("RGB")
        if s.masks is not None:
            masks = [rle_to_mask(m) if isinstance(m, dict) else m for m, _ in s.masks]
            classes = [c for _, c in s.masks]
        else:
            masks = [polygons_to_mask(p, s.height, s.width) for p, _ in s.instances]
            classes = [c for _, c in s.instances]
        keep = [i for i, m in enumerate(masks) if m.any()]
        masks = [masks[i] for i in keep]
        classes = [classes[i] for i in keep]
        image = _to_tensor(img)
        if masks:
            mask_t = torch.from_numpy(np.stack(masks).astype(np.uint8))
        else:
            mask_t = torch.zeros((0, s.height, s.width), dtype=torch.uint8)
        if self.train and random.random() < 0.5:  # horizontal flip augmentation
            image = image.flip(-1)
            mask_t = mask_t.flip(-1)
        boxes = []
        for m in mask_t:
            ys, xs = torch.nonzero(m, as_tuple=True)
            x0, x1 = xs.min().item(), xs.max().item() + 1
            y0, y1 = ys.min().item(), ys.max().item() + 1
            boxes.append([x0, y0, x1, y1])
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(classes, dtype=torch.int64),
            "masks": mask_t,
        }
        return image, target


def _collate(batch):
    return tuple(zip(*batch))


def train_maskrcnn(
    train_samples: list[TrainSample],
    num_classes: int,
    epochs: int = 12,
    lr: float = 0.005,
    batch_size: int = 2,
    val_samples: list[TrainSample] | None = None,
    progress: Callable[[float, str], None] | None = None,
    seed: int = 42,
    num_workers: int = 2,
):
    """Fine-tune Mask R-CNN (COCO-pretrained backbone and heads, new class heads).

    SGD + momentum with linear warm-up and cosine decay, mixed precision on GPU. Evaluates
    mask AP on the validation set after every epoch and keeps the best checkpoint.
    Returns (best_state_dict, history).
    """
    import torch
    from torch.utils.data import DataLoader

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = get_device()
    model = build_model(num_classes, pretrained=True).to(device)
    loader = DataLoader(
        _Dataset(train_samples, train=True),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
        num_workers=num_workers,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    total_steps = max(1, epochs * len(loader))
    warmup = min(200, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress_ = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress_))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict] = []
    best_state, best_ap, step = None, -1.0, 0
    for epoch in range(epochs):
        model.train()
        t0, losses = time.time(), []
        for images, targets in loader:
            images = [i.to(device) for i in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                log.warning("Non-finite loss, skipping batch")
                optimizer.zero_grad()
                continue
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.detach()))
            step += 1
            if progress:
                progress(step / total_steps * 0.95, f"epoch {epoch + 1}/{epochs} loss {np.mean(losses):.3f}")
        entry = {"epoch": epoch + 1, "loss": float(np.mean(losses)) if losses else None, "seconds": time.time() - t0}
        if val_samples:
            metrics = evaluate_maskrcnn(model, val_samples, num_classes)
            entry.update({f"val_{k}": v for k, v in metrics.items()})
            ap = metrics.get("segm_AP", 0.0)
        else:
            ap = -entry["loss"] if entry["loss"] is not None else 0.0
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            entry["best"] = True
        history.append(entry)
        log.info("epoch %s: %s", epoch + 1, entry)
    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return best_state, history


def evaluate_maskrcnn(model, samples: list[TrainSample], num_classes: int, threshold: float = 0.05) -> dict:
    """COCO mask/box AP of a (training) model on samples with ground truth."""
    from .metrics import coco_evaluate, gt_coco_from_samples

    gt = gt_coco_from_samples(samples, num_classes)
    wrapper = MaskRCNNPredictorWrapper("eval", model=model)
    was_training = model.training
    model.eval()
    results = []
    from ..geometry import mask_to_rle

    for img_id, s in enumerate(samples, start=1):
        image = PILImage.open(s.image_path).convert("RGB")
        preds = wrapper.predict(image, {c: c for c in range(1, num_classes)}, threshold=threshold)
        for p in preds:
            rle = mask_to_rle(p.mask)
            ys, xs = np.nonzero(p.mask)
            results.append(
                {
                    "image_id": img_id,
                    "category_id": p.class_index,
                    "segmentation": rle,
                    "bbox": [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)],
                    "score": p.score,
                }
            )
    if was_training:
        model.train()
    out = {}
    for iou_type in ("segm", "bbox"):
        stats = coco_evaluate(gt, results, iou_type)
        out.update({f"{iou_type}_{k}": v for k, v in stats.items() if k in ("AP", "AP50", "AP75")})
    return out
