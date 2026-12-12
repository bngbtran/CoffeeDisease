"""Leaf segmenter post-processing and the per-leaf aggregation (no model needed)."""

import numpy as np
import pytest
from PIL import Image

from vision.detector import (
    FILL_RGB,
    LeafBox,
    contained,
    crop_leaf,
    iou,
    leaves_to_classify,
    load_detector,
    nms,
)
from vision.inference import main_leaf
from vision.schemas import LabelScore, LeafPrediction


def box(x0, y0, x1, y1, score=0.5):
    return LeafBox(x0, y0, x1, y1, score)


def test_iou_and_containment():
    a, b = box(0, 0, 10, 10), box(5, 0, 15, 10)
    assert iou(a, b) == pytest.approx(50 / 150)
    assert iou(a, box(20, 20, 30, 30)) == 0
    assert contained(box(2, 2, 8, 8), a)
    assert not contained(a, box(2, 2, 8, 8))


def test_nms_keeps_highest_score():
    kept = nms([box(0, 0, 10, 10, 0.3), box(1, 1, 10, 10, 0.9), box(50, 50, 60, 60, 0.2)])
    assert [k.score for k in kept] == [0.9, 0.2]


def test_close_up_or_no_leaf_means_whole_photo():
    assert leaves_to_classify([], image_area=100 * 100) == []
    full = LeafBox(0, 0, 100, 100, 0.9, np.ones((100, 100), bool))  # the leaf fills the frame
    assert leaves_to_classify([full, box(10, 10, 20, 20)], image_area=100 * 100) == []
    small = [box(0, 0, 40, 40), box(50, 0, 90, 40)]
    assert leaves_to_classify(small, image_area=100 * 100) == small


def test_crop_leaf_adds_margin_inside_image():
    img = Image.new("RGB", (100, 50))
    assert crop_leaf(img, box(10, 10, 50, 40)).size == (44, 32)  # margin 2 px / 1 px
    assert crop_leaf(img, box(0, 0, 100, 50)).size == (100, 50)


def test_masked_crop_paints_background_fill():
    img = Image.new("RGB", (20, 20), (0, 200, 0))
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:8] = True
    crop = np.asarray(crop_leaf(img, LeafBox(5, 5, 15, 15, 0.9, mask), margin=0.0))
    assert tuple(crop[5, 5]) == (0, 200, 0)  # leaf pixel kept
    assert tuple(crop[0, 0]) == FILL_RGB  # outside the mask
    assert tuple(np.asarray(crop_leaf(img, LeafBox(5, 5, 15, 15, 0.9, mask), fill=None))[0, 0]) == (0, 200, 0)


def leaf(label, conf, ood=False):
    return LeafPrediction(
        box=(0, 0, 1, 1), detector_score=0.5, label=label, confidence=conf,
        top_k=[LabelScore(label="rust", score=conf)], is_ood=ood,
    )  # fmt: skip


def test_main_leaf_prefers_diseased_then_healthy():
    assert main_leaf([leaf("healthy", 0.99), leaf("rust", 0.7), leaf("phoma", 0.8)]) == 2
    assert main_leaf([leaf("unknown", 0.5, ood=True), leaf("healthy", 0.9)]) == 1
    assert main_leaf([leaf("unknown", 0.4), leaf("unknown", 0.55)]) == 1


def test_missing_detector_is_optional(tmp_path):
    assert load_detector(tmp_path) is None
