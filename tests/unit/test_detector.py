"""Leaf detector post-processing and the per-leaf aggregation (no model needed)."""

import pytest
from PIL import Image

from vision.detector import LeafBox, contained, crop_leaf, iou, load_detector, nms, select_leaves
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


def test_dominant_leaf_means_single_leaf_photo():
    # a close-up: one box covers most of the image, smaller boxes are parts of the same leaf
    boxes = [box(0, 0, 90, 90, 0.4), box(10, 10, 40, 40, 0.6), box(50, 50, 80, 80, 0.3)]
    assert select_leaves(boxes, image_area=100 * 100) == [boxes[0]]


def test_group_box_is_dropped():
    leaves = [box(0, 0, 40, 40), box(50, 0, 90, 40)]
    group = box(0, 0, 95, 45, 0.9)  # contains both leaves but is not dominant
    assert select_leaves([group, *leaves], image_area=200 * 200) == leaves


def test_crop_leaf_adds_margin_inside_image():
    img = Image.new("RGB", (100, 50))
    assert crop_leaf(img, box(10, 10, 50, 40)).size == (44, 32)  # margin 2 px / 1 px
    assert crop_leaf(img, box(0, 0, 100, 50)).size == (100, 50)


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
