"""Near-duplicate regrouping and re-split (no torch: features are given, or the pair cache is used)."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")

from data import regroup as rg  # noqa: E402

MIN = {"tile": 12, "crop": 30, "whole_leaf": 25}


def _texture(seed: int, size: int = 320) -> np.ndarray:
    """Random shapes: plenty of ORB corners, and two seeds give unrelated scenes."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 90, np.uint8)
    for _ in range(60):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x, y = (int(v) for v in rng.integers(0, size, 2))
        if rng.random() < 0.5:
            w, h = (int(v) for v in rng.integers(8, 40, 2))
            cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(4, 20)), color, -1)
    return img


def _save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, quality=95)
    return path


def test_match_inliers_same_scene_vs_different(tmp_path):
    base = _texture(1)
    a = _save(tmp_path / "a.jpg", cv2.resize(base[20:280, 30:290], (224, 224)))
    # shifted, zoomed and recoloured copy of the same scene (the JMuBEN augmentation pattern)
    shifted = cv2.resize(base[40:260, 50:270], (224, 224))
    recoloured = np.clip(shifted.astype(int) * [1.2, 0.9, 1.0] + 15, 0, 255).astype(np.uint8)
    b = _save(tmp_path / "b.jpg", recoloured)
    c = _save(tmp_path / "c.jpg", cv2.resize(_texture(2)[20:280, 30:290], (224, 224)))
    ka, kb, kc = (rg.orb_keypoints(p) for p in (a, b, c))
    assert rg.match_inliers(ka, kb) >= 30
    assert rg.match_inliers(ka, kc) < 12


def test_candidate_pairs_are_unique_and_nearest():
    f = np.array([[1, 0], [0.99, 0.14], [0, 1], [0.1, 0.99]], dtype=np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    pairs = rg.candidate_pairs(f, k=1, block=3)
    assert set(zip(pairs.i, pairs.j, strict=True)) == {(0, 1), (2, 3)}
    assert (pairs.i < pairs.j).all()
    assert rg.candidate_pairs(f[:1], k=5).empty
    # own group excluded: 0 and 1 are already one group, so each looks further away
    grouped = rg.candidate_pairs(f, k=1, groups=np.array([0, 0, 1, 2]))
    assert (0, 1) not in set(zip(grouped.i, grouped.j, strict=True))
    assert set(zip(grouped.i, grouped.j, strict=True)) >= {(2, 3)}
    assert rg.candidate_pairs(f[:2], k=1, groups=np.array([0, 0])).empty


def _meta(rows):
    df = pd.DataFrame(rows, columns=["path", "split", "label", "source", "variant", "group", "orig_relpath"])
    df.insert(df.columns.get_loc("group") + 1, "group_phash", df["group"])
    return df


def test_merged_groups_uses_stricter_threshold_and_stable_names():
    meta = _meta(
        [
            ("train/miner/t1.jpg", "train", "miner", "jmuben2", "orig", "jm-2", "J/1"),
            ("test/miner/t2.jpg", "test", "miner", "jmuben2", "orig", "jm-1", "J/2"),
            # same pHash group as t2
            ("test/miner/t3.jpg", "test", "miner", "jmuben2", "orig", "jm-1", "J/3"),
            ("train/rust/w1.jpg", "train", "rust", "bracol", "full", "br-1", "B/1"),
            ("val/rust/c1.jpg", "val", "rust", "bracol", "symptom", "br-2", "B/2"),
        ]
    )
    pairs = pd.DataFrame(
        {"a": ["t1.jpg", "c1.jpg"], "b": ["t2.jpg", "w1.jpg"], "cos": [0.9, 0.9], "inliers": [15, 28]}
    )
    g = rg.merged_groups(meta, pairs, MIN)
    assert g.tolist()[:3] == ["jm-1"] * 3  # tile pair passes 12; named after the smallest pHash group
    assert g[3] != g[4]  # crop vs whole leaf: the stricter threshold (30) applies, 28 is not enough
    assert rg.merged_groups(meta, pairs.assign(inliers=[15, 30]), MIN)[3] == "br-1"


def _split_meta():
    rows = []
    for i in range(60):  # JMuBEN groups of 2
        for k in range(2):
            rows.append(
                (f"train/miner/j{i}_{k}.jpg", "train", "miner", "jmuben2", "orig", f"jm-{i:03d}", "J")
            )
    for i in range(40):  # coffee-leaf-diseases: 30 official-train, 10 official-test leaves
        part = "test" if i >= 30 else "train"
        orig = f"c/{part}/images/{i}.jpg"
        rows.append((f"{part}/rust/c{i}.jpg", part, "rust", "cld", "full", f"cld-{i:03d}", orig))
    return _meta(rows)


def test_assign_splits_keeps_rules():
    meta = _split_meta()
    group = meta["group"].copy()
    # a train leaf that duplicates an official test leaf
    group[meta["path"] == "train/rust/c0.jpg"] = "cld-030"
    split = rg.assign_splits(meta, group)
    assert (pd.DataFrame({"g": group, "s": split}).groupby("g").s.nunique() == 1).all()
    cld = meta["source"] == "cld"
    official_test = meta["orig_relpath"].str.contains("/test/")
    assert (split[cld & official_test] == "test").all()
    assert split[meta["path"] == "train/rust/c0.jpg"].item() == "test"  # follows its duplicate
    assert set(split[cld & ~official_test & (group != "cld-030")]) <= {"train", "val"}
    jm = split[meta["source"] == "jmuben2"].value_counts(normalize=True)
    assert 0.6 < jm["train"] < 0.8 and jm["val"] > 0.08 and jm["test"] > 0.08
    assert split.equals(rg.assign_splits(meta.iloc[::-1], group.iloc[::-1]).loc[meta.index])  # order-free


def test_split_policy_rejects_unknown_source():
    with pytest.raises(ValueError):
        rg.split_policy("other", "x")


def test_main_moves_files_and_is_idempotent(tmp_path):
    root = tmp_path / "dataset"
    meta = _split_meta().drop(columns="group_phash")
    for p in meta["path"]:
        _save(root / p, np.zeros((8, 8, 3), np.uint8))
    meta.to_csv(root / "metadata.csv", index=False)
    pd.DataFrame({"a": ["j0_0.jpg"], "b": ["j1_0.jpg"], "cos": [0.95], "inliers": [40]}).to_csv(
        root / rg.PAIRS_FILE, index=False
    )  # cached pairs: no features needed
    cfg = tmp_path / "data.yaml"
    cfg.write_text("regroup:\n  min_inliers: {tile: 12, crop: 30, whole_leaf: 25}\n", encoding="utf-8")

    assert rg.main(["--dataset", str(root), "--config", str(cfg)]) == 0
    new = pd.read_csv(root / "metadata.csv")
    assert "group_phash" in new and all((root / p).exists() for p in new["path"])
    g = new.set_index(rg.file_names(new))["group"]
    assert g["j0_0.jpg"] == g["j1_0.jpg"] == g["j1_1.jpg"] == "jm-000"
    assert (new.groupby("group").split.nunique() == 1).all()
    assert rg.main(["--dataset", str(root), "--config", str(cfg)]) == 0  # second run: nothing changes
    assert pd.read_csv(root / "metadata.csv").equals(new)


def test_move_files_refuses_to_overwrite(tmp_path):
    for name in ("a/x.jpg", "b/x.jpg"):
        _save(tmp_path / name, np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(FileExistsError):
        rg.move_files(tmp_path, pd.Series(["a/x.jpg"]), pd.Series(["b/x.jpg"]))
    assert (tmp_path / "a/x.jpg").exists()
