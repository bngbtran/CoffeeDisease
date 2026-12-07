from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("pandas")

from PIL import Image  # noqa: E402

from data import eda  # noqa: E402


def _gradient(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.add.outer(np.arange(64), np.arange(64)).astype(np.float32)
    return (base + rng.normal(0, 3, base.shape)).clip(0, 255).astype(np.uint8)


def test_phash_dihedral_is_flip_and_rotation_invariant() -> None:
    g = _gradient()
    ref = eda.phash_dihedral(g)
    for variant in (g[:, ::-1], g[::-1, :], np.rot90(g), np.rot90(g, 3)):
        assert eda.phash_dihedral(np.ascontiguousarray(variant)) == ref
    # the plain hash is not invariant
    assert eda.phash(np.ascontiguousarray(g[:, ::-1])) != eda.phash(g)


def test_near_duplicate_groups() -> None:
    hashes = ["0000000000000000", "0000000000000003", "ffffffffffffffff", "000000000000000f"]
    groups = eda.near_duplicate_groups(hashes, max_distance=2)
    assert groups[0] == groups[1]  # distance 2
    assert groups[2] != groups[0]
    # single linkage: 3 is within 2 of hash 1 (0x3 vs 0xf -> 2 bits)
    assert groups[3] == groups[0]
    assert len(set(eda.near_duplicate_groups(hashes, max_distance=0))) == 4


def test_read_mask_palette_handles_bom(tmp_path: Path) -> None:
    p = tmp_path / "mask_colors.csv"
    p.write_text("﻿channels,background,leaf\nred,1,2\ngreen,3,4\nblue,5,6\n", encoding="utf-8")
    assert eda.read_mask_palette(p) == {"background": (1, 3, 5), "leaf": (2, 4, 6)}


def test_mask_stats_fractions(tmp_path: Path) -> None:
    palette = {"background": (0, 0, 0), "leaf": (0, 255, 0)}
    arr = np.zeros((10, 10, 4), dtype=np.uint8)
    arr[..., 3] = 255
    arr[:5, :, 1] = 255  # top half leaf
    arr[0, 0] = (9, 9, 9, 255)  # one unknown pixel
    p = tmp_path / "m.png"
    Image.fromarray(arr, "RGBA").save(p)
    s = eda.mask_stats(p, palette)
    assert s["px_leaf"] == pytest.approx(0.49)
    assert s["px_background"] == pytest.approx(0.50)
    assert s["px_unmatched"] == pytest.approx(0.01)
    assert eda.mask_stats(tmp_path / "missing.png", palette) == {"mask_exists": False}


def test_image_stats_flags_corrupt_file(tmp_path: Path) -> None:
    good = tmp_path / "ok.jpg"
    Image.fromarray(_gradient()).convert("RGB").save(good)
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(good.read_bytes()[:200])
    s = eda.image_stats(good)
    assert not s["corrupt"] and s["width"] == 64 and len(s["phash_d8"]) == 16
    assert eda.image_stats(bad)["corrupt"]
