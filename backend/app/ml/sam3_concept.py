"""SAM 3 for promptable concept segmentation: one text prompt -> masks for *all* instances.

Why SAM 3: in dense scenes (40+ apples per image) click-based tools need one interaction per
object. SAM 3 takes a noun phrase ("apple") and returns every matching instance with a score,
so the annotator's job changes from drawing to reviewing. It is open-vocabulary, so the same
app works for grapes, pallets or cells without retraining.

The vision embedding is computed once per image and reused for every label prompt.
"""
from __future__ import annotations

import logging
import time

from PIL import Image as PILImage

from .runtime import LRUCache, get_device, inference_lock, model_device
from .types import InstancePrediction, ModelUnavailable

log = logging.getLogger(__name__)


class Sam3Concept:
    name = "sam3"

    def __init__(self, model_id: str, token: str | None = None, model=None, processor=None):
        self.model_id = model_id
        self.token = token
        self.device = model_device(model) if model is not None else get_device()
        self._model = model
        self._processor = processor
        self._cache = LRUCache(capacity=4)
        self._dtype = None
        self.error: str | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor

            t = time.time()
            dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
            self._processor = Sam3Processor.from_pretrained(self.model_id, token=self.token)
            self._model = (
                Sam3Model.from_pretrained(self.model_id, token=self.token, dtype=dtype).to(self.device).eval()
            )
            self._dtype = dtype
            log.info("Loaded %s on %s (%s) in %.1fs", self.model_id, self.device, dtype, time.time() - t)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            raise ModelUnavailable(
                "SAM 3 could not be loaded. Did you request access on Hugging Face and set HF_TOKEN? "
                f"({self.error})"
            ) from exc

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _vision(self, cache_key, image: PILImage.Image):
        import torch

        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        inputs = self._processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, dtype=self._dtype or torch.float32)
        with torch.inference_mode():
            vision = self._model.get_vision_features(pixel_values=pixel_values)
        self._cache.put(cache_key, vision)
        return vision

    def predict(
        self,
        cache_key,
        image: PILImage.Image,
        prompts: list[str],
        threshold: float = 0.3,
        mask_threshold: float = 0.5,
    ) -> list[InstancePrediction]:
        """Run one text prompt per class. Returns predictions with class_index = prompt index."""
        import torch

        self.load()
        preds: list[InstancePrediction] = []
        with inference_lock():
            vision = self._vision(cache_key, image)
            for ci, prompt in enumerate(prompts):
                text = self._processor(text=[prompt], return_tensors="pt")
                text_kwargs = {"input_ids": text["input_ids"].to(self.device)}
                if "attention_mask" in text:
                    text_kwargs["attention_mask"] = text["attention_mask"].to(self.device)
                with torch.inference_mode():
                    out = self._model(vision_embeds=vision, **text_kwargs)
                res = self._processor.post_process_instance_segmentation(
                    out,
                    threshold=threshold,
                    mask_threshold=mask_threshold,
                    target_sizes=[(image.height, image.width)],
                )[0]
                masks = res["masks"].cpu().numpy().astype(bool)
                scores = res["scores"].float().cpu().numpy()
                for m, s in zip(masks, scores):
                    if m.any():
                        preds.append(InstancePrediction(mask=m, score=float(s), class_index=ci))
        return preds

    def clear_cache(self) -> None:
        self._cache.clear()
