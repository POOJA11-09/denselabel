from dataclasses import dataclass

import numpy as np


@dataclass
class InstancePrediction:
    """One predicted object instance in full image resolution."""

    mask: np.ndarray  # bool, (H, W)
    score: float
    class_index: int = 0  # index into the prompt / class list that produced it


class ModelUnavailable(RuntimeError):
    """Raised when a model cannot be used (no weights, no GPU, disabled...)."""
