"""Vision: metrics and image helpers (no trained model needed)."""

import io

import numpy as np
import pytest
from PIL import Image

from vision.inference import InvalidImageError, jet, load_image, to_square
from vision.metrics import (
    classification_report,
    confusion_matrix,
    energy,
    expected_calibration_error,
    fit_temperature,
    softmax,
)


def test_softmax_and_energy():
    logits = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    p = softmax(logits)
    assert np.allclose(p.sum(1), 1)
    assert np.allclose(p[1], 1 / 3)
    assert softmax(logits, 2.0)[0, 0] < p[0, 0]
    e = energy(logits)
    assert e.shape == (2,) and e[0] < e[1]


def test_confusion_and_report():
    y = np.array([0, 0, 1, 1, 2])
    pred = np.array([0, 1, 1, 1, 2])
    cm = confusion_matrix(y, pred, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    rep = classification_report(y, pred, ["a", "b", "c"])
    assert rep["accuracy"] == pytest.approx(0.8)
    assert 0 < rep["macro_f1"] <= 1


def test_ece_and_temperature():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 500)
    logits = rng.normal(size=(500, 3))
    logits[np.arange(500), y] += 2.0
    logits *= 3  # overconfident
    t = fit_temperature(logits, y)
    assert t > 1
    ece_before = expected_calibration_error(softmax(logits), y)
    ece_after = expected_calibration_error(softmax(logits, t), y)
    assert ece_after <= ece_before


def _png(w, h, color=(10, 120, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def test_load_image_and_square():
    img = load_image(_png(300, 200))
    sq = to_square(img)
    assert sq.size[0] == sq.size[1] == 300


def test_load_image_rejects_garbage_and_tiny():
    with pytest.raises(InvalidImageError):
        load_image(b"not an image")
    with pytest.raises(InvalidImageError):
        load_image(_png(10, 10))


def test_jet_colormap():
    rgb = jet(np.linspace(0, 1, 5).reshape(1, 5))
    assert rgb.shape == (1, 5, 3)
    assert rgb[0, 0, 2] > rgb[0, 0, 0]  # low -> blue
    assert rgb[0, -1, 0] > rgb[0, -1, 2]  # high -> red
