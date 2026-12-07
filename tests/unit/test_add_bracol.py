"""BRACOL merge helpers on a tiny fake BRACOL folder."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("cv2")

from data.add_bracol import load_bracol, nearest, process  # noqa: E402


def _img(path, color, size=(64, 32)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


@pytest.fixture
def bracol(tmp_path):
    src = tmp_path / "dataset"
    src.mkdir()
    labels = pd.DataFrame(
        {"id": [1, 2, 3], "predominant_stress": [4, 0, 5], "miner": [1, 0, 0], "rust": [0, 0, 0],
         "phoma": [0, 0, 0], "cercospora": [1, 0, 0], "severity": [1, 0, 0]}
    )  # fmt: skip
    labels.to_csv(src / "dataset-full.csv", index=False)
    for i, c in [(1, (200, 50, 50)), (2, (50, 200, 50)), (3, (50, 50, 200))]:
        _img(src / "leaf" / f"{i}.jpg", c)
    _img(src / "symptom" / "train" / "5_cercospora" / "1_0010_0020_0030_0030.jpg", (120, 60, 30), (30, 30))
    _img(src / "symptom" / "train" / "5_cercospora" / "cerc001.jpg", (120, 60, 30), (30, 30))  # Digipathos
    _img(src / "symptom" / "test" / "1_health" / "3_0000_0000_0040_0040.jpg", (40, 160, 40), (40, 40))
    return src


def test_load_bracol_labels_and_skips_digipathos(bracol):
    leaves, sym = load_bracol(bracol)
    assert leaves["label"].tolist()[:2] == ["cercospora", "healthy"]
    assert pd.isna(leaves["label"].iloc[2])  # predominant_stress 5 = unlabeled
    assert leaves["labels_all"].tolist() == ["miner+cercospora", "healthy", "healthy"]
    assert sorted(sym["leaf_id"]) == [1, 3]  # cerc001.jpg skipped
    assert set(sym["label"]) == {"cercospora", "healthy"}


def test_process_outputs_square_224(bracol, tmp_path):
    out = process([bracol / "leaf" / "1.jpg"], tmp_path / "work")
    from io import BytesIO

    with Image.open(BytesIO(out.loc[0, "data"])) as im:
        assert im.size == (224, 224)
    assert len(out.loc[0, "phash_d8"]) == 16


def test_nearest_hamming():
    idx, d = nearest(pd.Series(["000000000000000f"]), pd.Series(["ffffffffffffffff", "0000000000000007"]))
    assert idx.tolist() == [1] and d.tolist() == [1]
    assert isinstance(d, np.ndarray)
