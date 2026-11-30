"""SAM 2.1 (hiera-tiny) for interactive segmentation from clicks and boxes.

Why SAM 2.1 tiny for clicks: it is small (~39M parameters, Apache-2.0), runs on CPU, and its
image embedding can be cached so that each extra click only runs the lightweight mask decoder.
This keeps click-to-mask latency low even on laptops without a GPU.
"""
from __future__ import annotations

import logging
import time

import numpy as np
from PIL import Image as PILImage

from .runtime import LRUCache, get_device, inference_lock, model_device
from .types import ModelUnavailable

log = logging.getLogger(__name__)


class Sam2Interactive:
    name = "sam2"

    def __init__(self, model_id: str, token: str | None = None, model=None, processor=None):
        self.model_id = model_id
        self.token = token
        self.device = model_device(model) if model is not None else get_device()
        self._model = model
        self._processor = processor
        self._cache = LRUCache(capacity=8)
        self.error: str | None = None

    # ---- loading -------------------------------------------------------------------------------
    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import Sam2Model, Sam2Processor

            t = time.time()
            self._processor = Sam2Processor.from_pretrained(self.model_id, token=self.token)
            self._model = Sam2Model.from_pretrained(self.model_id, token=self.token).to(self.device).eval()
            log.info("Loaded %s on %s in %.1fs", self.model_id, self.device, time.time() - t)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            raise ModelUnavailable(f"SAM 2.1 could not be loaded: {self.error}") from exc

    @property
    def loaded(self) -> bool:
        return self._model is not None

    # ---- inference -----------------------------------------------------------------------------
    def _embeddings(self, cache_key, image: PILImage.Image):
        import torch

        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        inputs = self._processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            emb = self._model.get_image_embeddings(inputs["pixel_values"].to(self.device))
        entry = (emb, inputs["original_sizes"])
        self._cache.put(cache_key, entry)
        return entry

    def segment(
        self,
        cache_key,
        image: PILImage.Image,
        points: list[tuple[float, float, bool]] | None = None,
        box: list[float] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return (bool mask HxW, predicted IoU score) for one object.

        points: (x, y, is_positive). box: [x0, y0, x1, y1]. At least one must be given.
        With a single click SAM's prediction is ambiguous (part vs whole object), so we ask
        for 3 candidate masks and keep the one with the highest predicted IoU.
        """
        import torch

        if not points and box is None:
            raise ValueError("Give at least one point or a box")
        self.load()
        with inference_lock():
            emb, original_sizes = self._embeddings(cache_key, image)
            kwargs = {}
            if points:
                kwargs["input_points"] = [[[[float(x), float(y)] for x, y, _ in points]]]
                kwargs["input_labels"] = [[[1 if pos else 0 for _, _, pos in points]]]
            if box is not None:
                kwargs["input_boxes"] = [[[float(v) for v in box]]]
            # only the click/box coordinates need normalising: pass the cached original size instead
            # of the image, so a click does not re-run the image pre-processing (~50-100 ms saved)
            prompt = self._processor(original_sizes=original_sizes, return_tensors="pt", **kwargs)
            model_kwargs = {
                k: prompt[k].to(self.device)
                for k in ("input_points", "input_labels", "input_boxes")
                if k in prompt and prompt[k] is not None
            }
            single_click = bool(points) and len(points) == 1 and box is None
            with torch.inference_mode():
                out = self._model(image_embeddings=emb, multimask_output=single_click, **model_kwargs)
            masks = self._processor.post_process_masks(out.pred_masks.cpu(), original_sizes)[0]
            scores = out.iou_scores.cpu()[0, 0]  # (num_masks,)
            best = int(torch.argmax(scores))
            mask = masks[0, best].numpy().astype(bool)
            return mask, float(scores[best])

    def clear_cache(self) -> None:
        self._cache.clear()
