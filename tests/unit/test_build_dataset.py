import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")

from PIL import Image  # noqa: E402

from data import build_dataset as bd  # noqa: E402


def test_pad_to_square_keeps_content_and_makes_square() -> None:
    arr = np.zeros((50, 100, 3), dtype=np.uint8)
    arr[:, :, 0] = 200
    out = bd.pad_to_square(Image.fromarray(arr), "reflect")
    assert out.size == (100, 100)
    assert np.asarray(out)[50, 50, 0] == 200  # original centred
    tall = bd.pad_to_square(Image.fromarray(np.zeros((90, 30, 3), dtype=np.uint8)), "border")
    assert tall.size == (90, 90)


def test_pad_border_uses_background_colour() -> None:
    arr = np.full((20, 60, 3), 230, dtype=np.uint8)
    arr[8:12, 20:40] = (10, 120, 10)  # "leaf"
    out = np.asarray(bd.pad_to_square(Image.fromarray(arr), "border"))
    assert out.shape == (60, 60, 3)
    assert tuple(out[0, 0]) == (230, 230, 230)


def test_leaf_bbox_with_margin() -> None:
    mask = np.zeros((100, 200, 3), dtype=np.uint8)
    mask[...] = (229, 226, 221)
    mask[40:60, 50:150] = (67, 101, 6)
    left, top, right, bottom = bd.leaf_bbox(mask, (229, 226, 221), margin=0.0)
    assert (left, top, right, bottom) == (50, 40, 150, 60)
    assert bd.leaf_bbox(np.full((10, 10, 3), 7, np.uint8), (7, 7, 7)) == (0, 0, 10, 10)


def test_primary_label_picks_largest_area() -> None:
    cols = ["miner", "rust", "phoma"]
    row = pd.Series({"miner": 1, "rust": 1, "phoma": 0, "px_miner": 0.01, "px_rust": 0.03})
    assert bd.primary_label(row, cols) == ("rust", "miner+rust")
    assert bd.primary_label(pd.Series({"miner": 0, "rust": 0, "phoma": 0}), cols) == ("healthy", "healthy")


def test_stratified_group_split_never_splits_a_group() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for label in ("a", "b"):
        for g in range(40):
            rows += [{"label": label, "group": f"{label}{g}"}] * int(rng.integers(1, 6))
    df = pd.DataFrame(rows)
    split = bd.stratified_group_split(df, (0.7, 0.15, 0.15), seed=1)
    assert (df.assign(s=split).groupby("group").s.nunique() == 1).all()
    frac = split.value_counts(normalize=True)
    assert 0.6 < frac["train"] < 0.8 and frac["val"] > 0.08 and frac["test"] > 0.08
    # deterministic
    assert split.equals(bd.stratified_group_split(df, (0.7, 0.15, 0.15), seed=1))
    # zero ratio -> split unused
    assert "test" not in set(bd.stratified_group_split(df, (0.85, 0.15, 0.0)))


def test_center_crop_mode_and_center_square() -> None:
    assert bd.center_square((256, 120)) == (68, 0, 188, 120)
    out = bd.pad_to_square(Image.fromarray(np.zeros((120, 256, 3), dtype=np.uint8)), "center_crop")
    assert out.size == (120, 120)


def test_lesion_square_centres_on_lesion() -> None:
    bg, leaf, rust = (229, 226, 221), (67, 101, 6), (226, 200, 31)
    mask = np.zeros((100, 300, 3), dtype=np.uint8)
    mask[...] = bg
    mask[30:70, 20:280] = leaf
    mask[45:55, 240:250] = rust
    left, top, right, bottom = bd.lesion_square(mask, bg, [rust], scale=1.0)
    assert right - left == bottom - top == 40
    assert left <= 240 and right >= 250  # lesion inside the crop
    # healthy leaf -> centred on the leaf
    mask[45:55, 240:250] = leaf
    left, _, right, _ = bd.lesion_square(mask, bg, [rust], scale=1.0)
    assert (left + right) // 2 == 150


def test_lesion_square_falls_back_to_nearest_lesion_and_labels_in_box() -> None:
    bg, leaf, rust, miner = (229, 226, 221), (67, 101, 6), (226, 200, 31), (102, 74, 0)
    mask = np.zeros((100, 400, 3), dtype=np.uint8)
    mask[...] = bg
    mask[30:70, 10:390] = leaf
    mask[45:50, 15:20] = rust  # two lesions far apart: the median lands between them
    mask[45:50, 380:385] = rust
    mask[60:62, 30:32] = miner
    box = bd.lesion_square(mask, bg, [rust], scale=1.0)
    assert bd.labels_in_box(mask, box, {"rust": rust})
    assert bd.labels_in_box(mask, (0, 0, 5, 5), {"rust": rust, "miner": miner}) == []
