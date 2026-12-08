"""Background swap for whole-leaf photos on paper (numpy + Pillow only)."""

import numpy as np
from PIL import Image, ImageDraw

from vision import background as bg


def _paper_leaf(size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    """Like coffee-leaf-diseases: grey padding, white paper band, green leaf with a lesion and a hole."""
    img = Image.new("RGB", (size, size), (150, 140, 146))  # padding colour (differs from the paper)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 60, size - 1, 164), fill=(232, 226, 228))  # white paper band
    box = (30, 80, 194, 144)
    draw.ellipse(box, fill=(60, 110, 40))
    draw.ellipse((90, 100, 110, 118), fill=(110, 70, 40))  # lesion
    draw.ellipse((140, 106, 148, 114), fill=(232, 226, 228))  # insect hole showing the paper
    truth = Image.new("L", (size, size), 0)
    ImageDraw.Draw(truth).ellipse(box, fill=255)
    return np.asarray(img), np.asarray(truth) > 0


def test_leaf_mask_keeps_leaf_and_drops_paper():
    rgb, truth = _paper_leaf()
    mask = bg.leaf_mask(rgb)
    assert mask is not None
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.9
    assert not mask[62:78, :].any()  # the paper band above the leaf
    assert mask[110, 144]  # the hole inside the leaf is filled


def test_leaf_mask_rejects_blank_and_full_frames():
    assert bg.leaf_mask(np.full((64, 64, 3), 230, np.uint8)) is None
    assert bg.leaf_mask(np.full((64, 64, 3), (40, 90, 30), np.uint8)) is None


def test_random_background_is_deterministic_per_seed():
    a = bg.random_background(np.random.default_rng(1), 64)
    assert a.shape == (64, 64, 3) and a.dtype == np.uint8
    assert np.array_equal(a, bg.random_background(np.random.default_rng(1), 64))
    assert not np.array_equal(a, bg.random_background(np.random.default_rng(2), 64))


def test_swap_moves_leaf_off_paper(tmp_path):
    rgb, _ = _paper_leaf()
    Image.fromarray(rgb).save(tmp_path / "leaf.png")
    swap = bg.BackgroundSwap(tmp_path, clutter=["leaf.png"], max_clutter=3)
    out = np.asarray(swap(Image.fromarray(rgb), "leaf.png", np.random.default_rng(0)))
    assert out.shape == rgb.shape
    paper = np.all(np.abs(out.astype(int) - (232, 226, 228)) < 12, axis=2)
    assert paper.mean() < 0.01  # the white paper is gone
    leafy = (out[..., 1] > out[..., 0] + 20) & (out[..., 1] > out[..., 2] + 20)
    assert leafy.mean() > 0.05  # the leaf is still there
    assert len(swap._masks) == 1  # mask computed once, then cached


def test_swap_leaves_untrusted_images_alone(tmp_path):
    blank = Image.new("RGB", (32, 32), (230, 230, 230))
    assert bg.BackgroundSwap(tmp_path, clutter=[])(blank, "x.png", np.random.default_rng(0)) is blank
