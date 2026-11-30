"""Run the real SAM 2.1 wrapper code against a randomly initialised SAM 2 model.

Weights are not downloaded in CI, so the predicted masks are meaningless - the test checks that
our prompt formatting, embedding cache and post-processing match the transformers API.
"""
import numpy as np
import pytest
from PIL import Image as PILImage

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def sam2():
    from transformers import Sam2Config, Sam2ImageProcessor, Sam2Model, Sam2Processor

    from app.ml.sam2_interactive import Sam2Interactive

    model = Sam2Model(Sam2Config()).eval()
    proc = Sam2Processor(image_processor=Sam2ImageProcessor())
    return Sam2Interactive("random", model=model, processor=proc)


def test_sam2_click_box_and_cache(sam2):
    img = PILImage.fromarray((np.random.default_rng(0).random((120, 160, 3)) * 255).astype("uint8"))
    mask, score = sam2.segment("k", img, points=[(40, 50, True)])
    assert mask.shape == (120, 160) and mask.dtype == bool and isinstance(score, float)
    assert len(sam2._cache) == 1
    mask2, _ = sam2.segment("k", img, points=[(40, 50, True), (100, 60, False)], box=[10, 10, 90, 90])
    assert mask2.shape == (120, 160)
    assert len(sam2._cache) == 1  # embedding reused
