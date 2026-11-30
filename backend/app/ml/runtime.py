"""Device selection, an LRU cache for image embeddings and a global inference lock."""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

_lock = threading.RLock()


def inference_lock() -> threading.RLock:
    """Models are not thread-safe and GPU memory is limited: serialise inference calls."""
    return _lock


def get_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def model_device(model) -> str:
    """Device of an already-built model (used when a model object is injected, e.g. in tests
    or during training validation), so inputs are moved to where the weights are."""
    try:
        return str(next(model.parameters()).device)
    except Exception:  # noqa: BLE001
        return get_device()


class LRUCache:
    """Small LRU cache. Image embeddings are the expensive part of SAM (the image encoder);
    caching them makes every additional click on the same image cost only the light decoder."""

    def __init__(self, capacity: int = 8):
        self.capacity = capacity
        self._data: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key):
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key, value) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)
