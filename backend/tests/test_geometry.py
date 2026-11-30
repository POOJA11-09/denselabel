import numpy as np

from app import geometry as geo
from app.ml.metrics import match_instances

from .conftest import disk


def test_mask_polygon_roundtrip_keeps_shape():
    m = disk(100, 120, 50, 40, 20)
    polys = geo.mask_to_polygons(m)
    assert len(polys) == 1
    back = geo.polygons_to_mask(polys, 100, 120)
    assert geo.mask_iou(m, back) > 0.99


def test_small_objects_survive_polygon_conversion():
    # dense orchard scenes contain apples of ~5-10 px radius
    for r in (4, 6, 10):
        m = disk(60, 60, 30, 30, r)
        assert geo.mask_iou(m, geo.polygons_to_mask(geo.mask_to_polygons(m), 60, 60)) > 0.95


def test_two_components_give_two_polygons():
    m = disk(100, 120, 20, 20, 8) | disk(100, 120, 80, 70, 10)
    assert len(geo.mask_to_polygons(m)) == 2


def test_rle_roundtrip():
    m = disk(50, 60, 25, 25, 10)
    assert np.array_equal(geo.rle_to_mask(geo.mask_to_rle(m)), m)


def test_bbox_and_area():
    poly = [[10, 10, 30, 10, 30, 20, 10, 20]]
    assert geo.polygons_bbox(poly) == [10.0, 10.0, 20.0, 10.0]
    assert 180 <= geo.polygons_area(poly, 50, 50) <= 231


def test_clip_polygons_inside_image():
    out = geo.clip_polygons([[-5, -5, 200, 0, 200, 200, 0, 200]], 100, 80)
    arr = np.array(out[0]).reshape(-1, 2)
    assert arr[:, 0].min() >= 0 and arr[:, 0].max() <= 100 and arr[:, 1].max() <= 80


def test_empty_mask():
    assert geo.mask_to_polygons(np.zeros((10, 10), bool)) == []
    assert geo.polygons_to_mask([], 10, 10).sum() == 0


def test_hungarian_matching_counts():
    gt = [disk(80, 80, 20, 20, 8), disk(80, 80, 60, 60, 8), disk(80, 80, 20, 60, 8)]
    pred = [disk(80, 80, 21, 20, 8), disk(80, 80, 60, 61, 8), disk(80, 80, 60, 20, 8)]
    r = match_instances(pred, gt, 0.5)
    assert (r.tp, r.fp, r.fn) == (2, 1, 1)
    assert 0.8 < r.mean_iou <= 1.0
    assert abs(r.precision - 2 / 3) < 1e-9 and abs(r.recall - 2 / 3) < 1e-9
