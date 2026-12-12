"""Leaf finder helpers (no SAM weights needed) and the per-leaf decision for confirmed leaves."""

import numpy as np

from tests.unit.test_multilabel import _predictor
from vision.sam_leaves import full_mask, load_leaf_finder, overlap, plant_mask, to_box


def test_plant_mask_keeps_green_and_yellow_not_soil():
    rgb = np.array([[[60, 140, 40], [200, 190, 60], [150, 70, 40], [20, 20, 20]]], np.uint8)
    assert plant_mask(rgb).tolist() == [[True, True, False, False]]


def test_overlap_is_relative_to_the_smaller_mask():
    a = np.zeros((10, 10), bool)
    a[:, :5] = True
    b = np.zeros((10, 10), bool)
    b[2:4, 1:3] = True
    assert overlap(a, b) == 1.0
    assert overlap(a, ~a) == 0.0


def test_mask_box_round_trip():
    m = np.zeros((20, 30), bool)
    m[5:9, 10:16] = True
    b = to_box(m, 0.9)
    assert (b.x0, b.y0, b.x1, b.y1) == (10, 5, 16, 9) and b.leaf_area == 24
    assert (full_mask(b, 20, 30) == m).all()
    assert to_box(np.zeros((4, 4), bool), 0.5) is None


def test_no_models_means_no_leaf_finder(tmp_path):
    assert load_leaf_finder(tmp_path, tmp_path) is None


def test_confirmed_leaf_keeps_best_guess_when_out_of_distribution():
    p = _predictor("softmax")
    p.ood_threshold = -1e9  # every row counts as out-of-distribution
    logits = np.array([-5.0, 4.0, -5.0, -5.0, -5.0])
    assert p.decide(logits).label == "unknown"
    d = p.decide(logits, reject_ood=False)
    assert d.label == "rust" and d.is_ood
