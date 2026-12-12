"""Multi-label head (sigmoid per class), leaf cut-outs for training, and the serving decision."""

import numpy as np
import pytest
from PIL import Image

from tests.unit.test_background import _paper_leaf
from vision import metrics as M
from vision.detector import FILL_RGB
from vision.inference import VisionPredictor
from vision.leaf_masks import cut_out, load_index

LABELS = ["healthy", "rust", "miner", "phoma", "cercospora"]


def test_multi_hot_from_labels_all():
    m = M.multi_hot(["miner+rust", "healthy", "cercospora"], LABELS)
    assert m.tolist() == [[0, 1, 1, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 1]]


def test_joint_energy_is_higher_for_unsure_rows():
    logits = np.array([[6.0, -4, -4, -4, -4], [-4.0, -4, -4, -4, -4]])
    e = M.ood_score(logits, 1.0, "multilabel")
    assert e[0] < e[1]
    assert np.allclose(M.probabilities(logits, 1.0, "multilabel")[0, 0], 1 / (1 + np.exp(-6)))


def test_sigmoid_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    targets = (rng.random((400, 5)) < 0.3).astype(np.float32)
    logits = (targets * 2 - 1) * 1.0 + rng.normal(size=(400, 5))
    assert M.fit_temperature_sigmoid(logits * 4, targets) > 1


def test_multilabel_report_counts_photos_with_two_diseases():
    targets = M.multi_hot(["miner+rust", "rust"], LABELS)
    probs = np.array([[0.1, 0.9, 0.7, 0, 0], [0.1, 0.9, 0.2, 0, 0]])
    rep = M.multilabel_report(probs, targets, LABELS)
    assert rep["n_multi"] == 1 and rep["multi_all_found"] == 1.0 and rep["exact_match"] == 1.0


def _predictor(head: str) -> VisionPredictor:
    p = object.__new__(VisionPredictor)  # no model files: only the decision rule is tested
    p.labels, p.head, p.temperature = LABELS, head, 1.0
    p.ood_threshold, p.confidence_threshold = 0.0, 0.6
    return p


def test_multilabel_decision_reports_second_disease():
    d = _predictor("multilabel").decide(np.array([-5.0, 4.0, 2.0, -5.0, -5.0]))
    assert d.label == "rust" and d.also_present == ["miner"] and not d.is_ood
    soft = _predictor("softmax")
    soft.ood_threshold = 10.0
    assert soft.decide(np.array([-5.0, 4.0, 2.0, -5.0, -5.0])).also_present == []


def test_cut_out_paints_background_and_keeps_size():
    rgb, _ = _paper_leaf()
    done = cut_out(Image.fromarray(rgb))
    assert done is not None
    img, frac = done
    assert img.size == (224, 224) and 0.1 < frac < 0.4
    arr = np.asarray(img)
    assert tuple(arr[2, 2]) == pytest.approx(FILL_RGB, abs=2)  # corner: flat fill, no paper or padding
    assert arr[112, 112, 1] > arr[112, 112, 0]  # centre: still the green leaf


def test_missing_mask_cache_is_empty(tmp_path):
    assert load_index(tmp_path) == {}
