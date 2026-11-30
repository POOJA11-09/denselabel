"""Central place that owns model instances, decides which model to use and reports status."""
from __future__ import annotations

import logging
import threading

from ..config import get_settings
from .maskrcnn import MaskRCNNPredictorWrapper
from .runtime import get_device
from .sam2_interactive import Sam2Interactive
from .sam3_concept import Sam3Concept
from .types import ModelUnavailable

log = logging.getLogger(__name__)

SUGGEST_MODELS = ("sam3", "maskrcnn_project", "maskrcnn_coco")


class Registry:
    def __init__(self):
        s = get_settings()
        self.settings = s
        self.device = get_device()
        self.sam3 = Sam3Concept(s.sam3_model_id, token=s.hf_token)
        self.sam2 = Sam2Interactive(s.sam2_model_id, token=s.hf_token)
        self.coco = MaskRCNNPredictorWrapper("maskrcnn_coco")
        self._project_models: dict[int, MaskRCNNPredictorWrapper] = {}
        self._lock = threading.Lock()

    # ---- availability ---------------------------------------------------------------------------
    def sam3_enabled(self) -> bool:
        if self.settings.disable_ml:
            return False
        mode = self.settings.sam3_mode.lower()
        if mode == "off":
            return False
        if mode == "auto":
            return self.device == "cuda"
        return True

    def status(self) -> dict:
        def entry(enabled: bool, model, note: str = "") -> dict:
            return {
                "enabled": enabled,
                "loaded": bool(model is not None and model.loaded),
                "error": getattr(model, "error", None),
                "note": note,
            }

        ml = not self.settings.disable_ml
        sam3_note = "" if self.sam3_enabled() else (
            "disabled (no CUDA GPU; set SAM3_MODE=on to force CPU)" if self.settings.sam3_mode == "auto" else "disabled"
        )
        return {
            "device": self.device,
            "default_threshold": self.settings.default_threshold,
            "thresholds": {
                "sam3": self.settings.threshold_sam3,
                "maskrcnn_project": self.settings.threshold_project,
                "maskrcnn_coco": self.settings.threshold_coco,
            },
            "study_mode": self.settings.study_mode,
            "study_one_click": self.settings.study_one_click,
            "models": {
                "sam3": entry(self.sam3_enabled(), self.sam3, sam3_note),
                "sam2": entry(ml, self.sam2),
                "maskrcnn_coco": entry(ml, self.coco, "zero-shot; only labels whose name is a COCO class"),
            },
        }

    # ---- model access ---------------------------------------------------------------------------
    def get_sam3(self) -> Sam3Concept:
        if not self.sam3_enabled():
            raise ModelUnavailable("SAM 3 is disabled on this machine (no GPU or SAM3_MODE=off)")
        return self.sam3

    def get_sam2(self) -> Sam2Interactive:
        if self.settings.disable_ml:
            raise ModelUnavailable("ML is disabled (DISABLE_ML=1)")
        return self.sam2

    def get_coco(self) -> MaskRCNNPredictorWrapper:
        if self.settings.disable_ml:
            raise ModelUnavailable("ML is disabled (DISABLE_ML=1)")
        return self.coco

    def get_project_model(self, version_id: int, weights_path: str, num_classes: int) -> MaskRCNNPredictorWrapper:
        if self.settings.disable_ml:
            raise ModelUnavailable("ML is disabled (DISABLE_ML=1)")
        with self._lock:
            m = self._project_models.get(version_id)
            if m is None:
                m = MaskRCNNPredictorWrapper(f"maskrcnn_project_v{version_id}", weights_path=weights_path, num_classes=num_classes)
                self._project_models[version_id] = m
            return m

    def warmup(self) -> dict:
        """Load models eagerly (first request would otherwise pay the loading time)."""
        done = {}
        for name, getter in (("sam2", self.get_sam2), ("sam3", self.get_sam3), ("maskrcnn_coco", self.get_coco)):
            try:
                getter().load()
                done[name] = "ok"
            except ModelUnavailable as exc:
                done[name] = str(exc)
        return done


_registry: Registry | None = None
_registry_lock = threading.Lock()


def get_registry() -> Registry:
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = Registry()
        return _registry


def set_registry(reg: Registry | None) -> None:
    """Used by tests to inject fake models."""
    global _registry
    _registry = reg
