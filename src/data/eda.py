"""Exploratory data analysis helpers for the raw image datasets.

Used by ``notebooks/01_eda.ipynb`` and ``data.build_dataset``. Read-only with respect to the raw data.
Heavy per-image work (decode, hashes, quality metrics) runs in a process pool and is cached to
``reports/eda/`` so the notebook re-runs quickly.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image

QUALITY_MAX_SIDE = 512  # quality metrics are computed on images downscaled to this max side
MASK_CLASSES = ("background", "leaf", "miner", "rust", "phoma")


# --------------------------------------------------------------------------- config / listing


def load_config(path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_label_csv(path: Path) -> pd.DataFrame:
    # utf-8-sig strips the BOM some of the raw CSVs carry.
    return pd.read_csv(path, encoding="utf-8-sig")


def read_mask_palette(path: Path) -> dict[str, tuple[int, int, int]]:
    """Parse ``mask_colors.csv`` (rows = channel, columns = class) into ``{class: (r, g, b)}``."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["channels"]: r for r in csv.DictReader(f)}
    classes = [c for c in rows["red"] if c != "channels"]
    return {c: (int(rows["red"][c]), int(rows["green"][c]), int(rows["blue"][c])) for c in classes}


def list_images(cfg: dict[str, Any], root: Path | None = None) -> pd.DataFrame:
    """One row per raw image with dataset, origin, split, raw class and canonical label(s)."""
    root = Path(root or cfg["raw_root"])
    exts = {e.lower() for e in cfg["image_exts"]}
    rows: list[dict[str, Any]] = []

    jm = cfg["sources"]["jmuben"]
    for folder, meta in jm["folders"].items():
        for p in sorted((root / jm["path"] / folder).iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                rows.append(
                    {
                        "dataset": "jmuben",
                        "origin": meta["origin"],
                        "split": "all",
                        "class_raw": folder,
                        "label": meta["label"],
                        "relpath": p.relative_to(root).as_posix(),
                    }
                )

    cl = cfg["sources"]["coffee_leaf_diseases"]
    label_cols = cl["label_columns"]
    for split, meta in cl["splits"].items():
        labels = read_label_csv(root / meta["labels"]).set_index("id")
        img_dir = root / cl["path"] / meta["images"]
        for p in sorted(img_dir.iterdir(), key=lambda q: (len(q.stem), q.stem)):
            if not (p.is_file() and p.suffix.lower() in exts):
                continue
            image_id = int(p.stem) if p.stem.isdigit() else None
            row: dict[str, Any] = {
                "dataset": "coffee_leaf_diseases",
                "origin": "Kaggle coffee-leaf-diseases",
                "split": split,
                "class_raw": None,
                "label": None,
                "relpath": p.relative_to(root).as_posix(),
                "image_id": image_id,
                "mask_relpath": (root / cl["path"] / meta["masks"] / f"{p.stem}.png")
                .relative_to(root)
                .as_posix(),
                "in_label_csv": image_id in labels.index,
            }
            if image_id in labels.index:
                flags = labels.loc[image_id, label_cols].astype(int)
                for c in label_cols:
                    row[c] = int(flags[c])
                active = [c for c in label_cols if flags[c] == 1]
                row["n_labels"] = len(active)
                row["label"] = "+".join(active) if active else "healthy"
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- per-image metrics


def _phash_small(small: np.ndarray) -> int:
    import cv2

    low = cv2.dct(np.ascontiguousarray(small))[:8, :8]
    bits = (low > np.median(low)).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _small_gray(gray: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)


def phash(gray: np.ndarray) -> int:
    """64-bit perceptual hash (DCT of a 32x32 grayscale, top-left 8x8 vs its median)."""
    return _phash_small(_small_gray(gray))


def phash_dihedral(gray: np.ndarray) -> int:
    """Flip/rotation-invariant pHash: the minimum pHash over the 8 dihedral transforms.

    Augmented copies made by flipping or rotating by 90 degrees get the same value, which plain
    pHash does not detect.
    """
    small = _small_gray(gray)
    variants = [np.rot90(m, k) for m in (small, small[:, ::-1]) for k in range(4)]
    return min(_phash_small(v) for v in variants)


def image_stats(path: str | Path) -> dict[str, Any]:
    """Decode one image and return format, geometry, hashes and simple quality metrics."""
    import cv2

    path = Path(path)
    out: dict[str, Any] = {"file_bytes": path.stat().st_size, "corrupt": False, "error": None}
    data = path.read_bytes()
    out["md5"] = hashlib.md5(data).hexdigest()  # noqa: S324 - used for dedup, not security
    try:
        with Image.open(path) as im:
            out.update(format=im.format, mode=im.mode, width=im.width, height=im.height)
            out["has_exif"] = bool(im.getexif())
            im.load()  # forces full decode -> catches truncated files
            rgb = im.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - any decode failure marks the file corrupt
        out.update(corrupt=True, error=f"{type(exc).__name__}: {exc}")
        return out

    scale = QUALITY_MAX_SIDE / max(rgb.size)
    if scale < 1:
        rgb = rgb.resize((round(rgb.width * scale), round(rgb.height * scale)), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    out["brightness"] = float(gray.mean())
    out["contrast"] = float(gray.std())
    out["blur_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    out["mean_r"], out["mean_g"], out["mean_b"] = (float(v) for v in arr.reshape(-1, 3).mean(axis=0))
    out["phash"] = f"{phash(gray):016x}"
    out["phash_d8"] = f"{phash_dihedral(gray):016x}"
    return out


def mask_stats(path: str | Path, palette: dict[str, tuple[int, int, int]]) -> dict[str, Any]:
    """Pixel fraction of each palette class in a mask, plus pixels matching no palette colour."""
    path = Path(path)
    out: dict[str, Any] = {"mask_exists": path.exists()}
    if not path.exists():
        return out
    with Image.open(path) as im:
        out["mask_mode"] = im.mode
        out["mask_width"], out["mask_height"] = im.size
        arr = np.asarray(im.convert("RGBA"))
    rgb = arr[..., :3].reshape(-1, 3)
    total = rgb.shape[0]
    matched = np.zeros(total, dtype=bool)
    for name, color in palette.items():
        hit = np.all(rgb == np.array(color, dtype=np.uint8), axis=1)
        matched |= hit
        out[f"px_{name}"] = float(hit.mean())
    out["px_unmatched"] = float(1 - matched.mean()) if total else 0.0
    out["alpha_min"] = int(arr[..., 3].min())
    return out


def _stats_job(args: tuple[str, str | None, dict[str, tuple[int, int, int]] | None]) -> dict[str, Any]:
    img, mask, palette = args
    out = image_stats(img)
    if mask is not None and palette is not None:
        out.update(mask_stats(mask, palette))
    return out


def scan(
    images: pd.DataFrame,
    root: Path,
    palette: dict[str, tuple[int, int, int]] | None = None,
    workers: int | None = None,
    chunksize: int = 64,
) -> pd.DataFrame:
    """Compute ``image_stats`` (and ``mask_stats`` where a mask exists) for every row."""
    masks = images["mask_relpath"] if "mask_relpath" in images else pd.Series([None] * len(images))
    jobs = [
        (
            str(root / rel),
            (str(root / m) if isinstance(m, str) else None),
            palette if isinstance(m, str) else None,
        )
        for rel, m in zip(images["relpath"], masks, strict=True)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stats = list(pool.map(_stats_job, jobs, chunksize=chunksize))
    return pd.concat([images.reset_index(drop=True), pd.DataFrame(stats)], axis=1)


def load_or_scan(
    images: pd.DataFrame,
    root: Path,
    cache: Path,
    palette: dict[str, tuple[int, int, int]] | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    if cache.exists() and not refresh:
        cached = pd.read_csv(cache, dtype={"phash": str, "phash_d8": str, "md5": str}, low_memory=False)
        same_files = len(cached) == len(images) and set(cached["relpath"]) == set(images["relpath"])
        if same_files and "phash_d8" in cached:
            return cached
    df = scan(images, root, palette)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


# --------------------------------------------------------------------------- duplicates


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.bitwise_count(a[:, None] ^ b[None, :]).astype(np.uint8)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return int(root)

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def near_duplicate_groups(hashes: Sequence[str], max_distance: int = 4, block: int = 512) -> np.ndarray:
    """Group images whose pHash Hamming distance is <= ``max_distance`` (single linkage).

    Returns a group id per input (the smallest index in the group).
    """
    h = np.array([int(x, 16) for x in hashes], dtype=np.uint64)
    n = len(h)
    uf = _UnionFind(n)
    for start in range(0, n, block):
        blk = h[start : start + block]
        d = hamming_matrix(blk, h[start:])
        ii, jj = np.nonzero(d <= max_distance)
        for i, j in zip(ii, jj, strict=True):
            gi, gj = start + i, start + j
            if gi < gj:
                uf.union(int(gi), int(gj))
    return np.array([uf.find(i) for i in range(n)])


def exact_duplicates(df: pd.DataFrame, key: str = "md5") -> pd.DataFrame:
    """Rows whose ``key`` appears more than once, sorted so duplicates sit together."""
    dup = df[df.duplicated(key, keep=False)]
    return dup.sort_values([key, "relpath"])
