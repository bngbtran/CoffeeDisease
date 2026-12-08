"""Merge the near-duplicates that pHash misses, then re-split ``dataset/`` by the merged groups.

The build groups exact and flipped/rotated copies with pHash (Hamming <= 4), but JMuBEN/JMuBEN2 also ship
shifted, zoomed and recoloured copies of the same photo. Those copies landed in different splits: 94% of the
JMuBEN2 and 40% of the JMuBEN test images showed the same scene as a train image, so the test scores of those
sources measured memory rather than generalisation (8/12/2026 audit, see dataset/README.md).

Steps:

1. Candidates: for every image, its ``neighbours`` most similar images *outside its current group* by cosine
   similarity of ImageNet features (torchvision EfficientNet-B0, averaged over flips). Needs torch
   (``--extra vision``). Excluding the own group matters: a JMuBEN2 scene has up to ~100 copies and a
   coffee-leaf-diseases leaf 8, which would otherwise fill every candidate slot. Steps 1-3 repeat
   (``max_rounds``) until a round merges nothing new.
2. Verification: ORB keypoints + RANSAC homography. A pair shows the same scene when its geometric inliers
   reach ``min_inliers`` of the stricter of its two image types: ``tile`` (JMuBEN close-ups), ``crop``
   (lesion crops of coffee-leaf-diseases / BRACOL: different lesions on plain leaf tissue still match a
   little) or ``whole_leaf`` (whole leaves on paper, where the leaf outline alone produces matches).
   Thresholds were chosen so that pairs with different labels (almost surely different scenes) stay below
   them, then checked by eye (configs/data.yaml).
3. Groups: union-find over the pHash groups and the verified pairs. The pHash group is kept as
   ``group_phash``; a merged group is named after its smallest pHash group.
4. Splits: the build rules applied to the merged groups, stratified by label, seed 42. JMuBEN/JMuBEN2
   70/15/15; coffee-leaf-diseases keeps its official test set and splits its train set 85/15 (train/val);
   BRACOL 70/15/15. A group holding an official coffee-leaf-diseases test image goes to test.
5. Files whose split changed are moved; ``metadata.csv`` and ``near_duplicates.csv`` are rewritten.

``near_duplicates.csv`` stores every verified candidate pair (file names, cosine, inliers), so re-running does
not recompute anything; ``--refresh`` recomputes it (do so after changing the thresholds, since the candidates
of later rounds depend on them). The result depends only on ``group_phash`` and that file, so running the
step twice changes nothing.

CLI::

    python -m data.regroup [--dataset dataset] [--dry-run] [--refresh]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from data import eda
from data.build_dataset import CLD_TRAIN_VAL_RATIOS, JMUBEN_RATIOS, SEED, SPLITS, stratified_group_split

PAIRS_FILE = "near_duplicates.csv"
DEFAULTS: dict[str, Any] = {
    "neighbours": 10,
    "max_rounds": 5,
    "keep_inliers": 8,
    "min_inliers": {"tile": 12, "crop": 30, "whole_leaf": 25},
}
IMAGE_TYPES = {"orig": "tile", "full": "whole_leaf"}  # other variants (crop, symptom) -> "crop"
POLICIES: dict[str, tuple[float, float, float]] = {
    "jmuben": JMUBEN_RATIOS,
    "cld_train": CLD_TRAIN_VAL_RATIOS,
    "bracol": (0.70, 0.15, 0.15),
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FEATURE_SIZE = 224
ORB_SIDE = 448  # images are upsampled before ORB: 224 px tiles give too few keypoints


# --------------------------------------------------------------------------- candidates


def image_type(variant: str) -> str:
    return IMAGE_TYPES.get(variant, "crop")


def image_features(paths: list[Path], batch_size: int = 64) -> np.ndarray:
    """L2-normalised ImageNet features (EfficientNet-B0, global average pool), summed over flips."""
    import torch
    from torchvision import models

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = models.efficientnet_b0(weights="IMAGENET1K_V1").features.eval().to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            arrs = []
            for p in paths[start : start + batch_size]:
                with Image.open(p) as im:
                    arrs.append(np.asarray(im.convert("RGB").resize((FEATURE_SIZE, FEATURE_SIZE))))
            x = torch.from_numpy(np.stack(arrs)).to(device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            f = sum(net(v).mean(dim=(2, 3)) for v in (x, x.flip(3), x.flip(2)))
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1280), dtype=np.float32)


def candidate_pairs(
    features: np.ndarray, k: int, groups: np.ndarray | None = None, block: int = 1024
) -> pd.DataFrame:
    """Each row's ``k`` most similar rows outside its own group (cosine; ``groups=None``: any other row).

    Returns columns ``i < j`` and ``cos``, one row per pair.
    """
    n = len(features)
    k = min(k, n - 1)
    empty = pd.DataFrame(
        {"i": pd.Series(dtype=int), "j": pd.Series(dtype=int), "cos": pd.Series(dtype=float)}
    )
    if k <= 0:
        return empty
    groups = np.arange(n) if groups is None else np.asarray(groups)
    rows = []
    for start in range(0, n, block):
        idx = np.arange(start, min(start + block, n))
        sim = features[idx] @ features.T
        sim[groups[idx][:, None] == groups[None, :]] = -np.inf  # self and own group
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        for r, i in enumerate(idx):
            rows += [(min(i, j), max(i, j), float(sim[r, j])) for j in top[r] if np.isfinite(sim[r, j])]
    if not rows:
        return empty
    df = pd.DataFrame(rows, columns=["i", "j", "cos"]).drop_duplicates(["i", "j"])
    return df.sort_values(["i", "j"]).reset_index(drop=True)


# --------------------------------------------------------------------------- verification


def orb_keypoints(path: Path) -> tuple[Any, Any]:
    import cv2

    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot decode {path}")
    scale = ORB_SIDE / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return cv2.ORB_create(1500).detectAndCompute(gray, None)


def match_inliers(a: tuple[Any, Any], b: tuple[Any, Any], ratio: float = 0.75, reproj: float = 6.0) -> int:
    """Number of ORB matches (Lowe ratio test) consistent with one RANSAC homography."""
    import cv2

    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    good = [
        m[0]
        for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
        if len(m) == 2 and m[0].distance < ratio * m[1].distance
    ]
    if len(good) < 8:
        return 0
    src = np.array([ka[m.queryIdx].pt for m in good], dtype=np.float32)
    dst = np.array([kb[m.trainIdx].pt for m in good], dtype=np.float32)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, reproj)
    return int(mask.sum()) if mask is not None else 0


def _verify_job(job: tuple[Path, list[Path]]) -> list[int]:
    a, bs = job
    ka = orb_keypoints(a)
    return [match_inliers(ka, orb_keypoints(b)) for b in bs]


def verify_pairs(paths: list[Path], pairs: pd.DataFrame, workers: int | None = None) -> np.ndarray:
    """Inlier count for every pair (``pairs`` sorted by i, j as returned by ``candidate_pairs``)."""
    jobs = [(paths[i], [paths[j] for j in part["j"]]) for i, part in pairs.groupby("i", sort=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts = list(pool.map(_verify_job, jobs, chunksize=8))
    return np.array([c for part in counts for c in part], dtype=int)


def file_names(meta: pd.DataFrame) -> pd.Series:
    return meta["path"].str.rsplit("/", n=1).str[-1]


def _named_pairs(cand: pd.DataFrame, names: np.ndarray) -> pd.DataFrame:
    a, b = names[cand["i"].to_numpy()], names[cand["j"].to_numpy()]
    return pd.DataFrame(
        {
            "a": np.minimum(a, b),
            "b": np.maximum(a, b),
            "cos": cand["cos"].round(4),
            "inliers": cand["inliers"],
        }
    )


def find_pairs(
    root: Path,
    meta: pd.DataFrame,
    neighbours: int,
    keep_inliers: int,
    min_inliers: dict[str, int],
    max_rounds: int = 5,
) -> pd.DataFrame:
    """Verified candidate pairs over several rounds (only pairs with ``inliers >= keep_inliers``).

    Round 1 looks outside each image's pHash group; every later round looks outside the groups merged so
    far, until a round finds no new candidate pair.
    """
    meta = with_group_phash(meta)
    paths = [root / p for p in meta["path"]]
    names = file_names(meta).to_numpy()
    features = image_features(paths)
    group = meta["group_phash"]
    seen: set[tuple[int, int]] = set()
    found: list[pd.DataFrame] = []
    for rnd in range(1, max_rounds + 1):
        cand = candidate_pairs(features, neighbours, pd.factorize(group)[0])
        cand = cand[[(i, j) not in seen for i, j in zip(cand["i"], cand["j"], strict=True)]]
        if cand.empty:
            break
        seen.update(zip(cand["i"], cand["j"], strict=True))
        cand = cand.assign(inliers=verify_pairs(paths, cand))
        found.append(_named_pairs(cand, names))
        group = merged_groups(meta, pd.concat(found), min_inliers)
        print(f"round {rnd}: {len(cand)} candidate pairs verified, groups now {group.nunique()}", flush=True)
    if not found:
        return pd.DataFrame({"a": [], "b": [], "cos": [], "inliers": []})
    out = pd.concat(found)
    out = out[out["inliers"] >= keep_inliers]
    return out.sort_values(["a", "b"]).reset_index(drop=True)


# --------------------------------------------------------------------------- groups and splits


def merged_groups(meta: pd.DataFrame, pairs: pd.DataFrame, min_inliers: dict[str, int]) -> pd.Series:
    """Union of the pHash groups (``group_phash``) and the pairs that pass the inlier threshold."""
    pos = {name: i for i, name in enumerate(file_names(meta))}
    kind = meta["variant"].map(image_type).to_numpy()
    base = meta["group_phash"].to_numpy()
    uf = eda._UnionFind(len(meta))
    first: dict[str, int] = {}
    for i, g in enumerate(base):
        uf.union(first.setdefault(g, i), i)
    for a, b, n in pairs[["a", "b", "inliers"]].itertuples(index=False):
        i, j = pos.get(a), pos.get(b)
        if i is not None and j is not None and n >= max(min_inliers[kind[i]], min_inliers[kind[j]]):
            uf.union(i, j)
    roots = np.array([uf.find(i) for i in range(len(meta))])
    name = pd.Series(base).groupby(roots).min()  # deterministic: does not depend on row order
    return pd.Series(name.loc[roots].to_numpy(), index=meta.index, name="group")


def split_policy(source: str, orig_relpath: str) -> str:
    if source in ("jmuben", "jmuben2"):
        return "jmuben"
    if source == "cld":
        return "cld_test" if "/test/" in orig_relpath else "cld_train"
    if source == "bracol":
        return "bracol"
    raise ValueError(f"unknown source: {source}")


def _majority(values: pd.Series) -> str:
    counts = values.value_counts()
    return min(counts[counts == counts.max()].index)  # ties: alphabetical


def assign_splits(meta: pd.DataFrame, group: pd.Series, seed: int = SEED) -> pd.Series:
    """Split per merged group with the build rules (see module docstring)."""
    policy = pd.Series(
        [split_policy(s, r) for s, r in zip(meta["source"], meta["orig_relpath"], strict=True)],
        index=meta.index,
    )
    df = pd.DataFrame({"group": group, "label": meta["label"], "policy": policy})
    forced_test = df.groupby("group")["policy"].agg(lambda p: (p == "cld_test").any())
    group_policy = df.groupby("group")["policy"].agg(_majority)
    group_label = df.groupby("group")["label"].agg(_majority)
    split = pd.Series("test", index=meta.index, dtype=object, name="split")
    for name, ratios in POLICIES.items():
        groups = group_policy.index[(group_policy == name) & ~forced_test]
        part = df[df["group"].isin(groups)]
        if len(part):
            part = part.assign(group_label=part["group"].map(group_label))
            split.loc[part.index] = stratified_group_split(part, ratios, seed=seed, label_col="group_label")
    return split


def with_group_phash(meta: pd.DataFrame) -> pd.DataFrame:
    """Metadata with ``group_phash`` (the build's pHash group); added from ``group`` on the first run."""
    if "group_phash" in meta:
        return meta
    out = meta.copy()
    out.insert(int(out.columns.get_loc("group")) + 1, "group_phash", out["group"])
    return out


def regroup(
    meta: pd.DataFrame, pairs: pd.DataFrame, min_inliers: dict[str, int], seed: int = SEED
) -> pd.DataFrame:
    """New metadata (same row order): merged ``group``, ``split`` and ``path``."""
    new = with_group_phash(meta).copy()
    new["group"] = merged_groups(new, pairs, min_inliers)
    new["split"] = assign_splits(new, new["group"], seed)
    new["path"] = new["split"] + "/" + new["label"] + "/" + file_names(new)
    spanning = new.groupby("group")["split"].nunique()
    if (spanning > 1).any():
        raise RuntimeError(f"groups spanning several splits: {list(spanning[spanning > 1].index[:5])}")
    return new


def move_files(root: Path, old: pd.Series, new: pd.Series) -> int:
    """Move every file whose path changed. Checks all sources/targets first so nothing moves on error."""
    moves = [(root / a, root / b) for a, b in zip(old, new, strict=True) if a != b]
    missing = [str(a) for a, _ in moves if not a.exists()]
    taken = [str(b) for _, b in moves if b.exists()]
    if missing or taken:
        raise FileExistsError(f"cannot move: missing sources {missing[:3]}, existing targets {taken[:3]}")
    for a, b in moves:
        b.parent.mkdir(parents=True, exist_ok=True)
        a.rename(b)
    return len(moves)


# --------------------------------------------------------------------------- report / CLI


def leaked(meta: pd.DataFrame, group: pd.Series) -> pd.Series:
    """Rows in val/test whose group (``group``) also has a member in train under ``meta``'s split."""
    train_groups = set(group[meta["split"] == "train"])
    return meta["split"].ne("train") & group.isin(train_groups)


def summary(meta: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(meta["label"], meta["split"]).reindex(columns=list(SPLITS), fill_value=0)
    table["total"] = table.sum(axis=1)
    table.loc["total"] = table.sum()
    return table


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--refresh", action="store_true", help=f"recompute {PAIRS_FILE} (features + ORB)")
    ap.add_argument("--dry-run", action="store_true", help="print the new split; write and move nothing")
    args = ap.parse_args(argv)

    cfg = {**DEFAULTS, **(eda.load_config(args.config).get("regroup") or {})}
    meta_path, pairs_path = args.dataset / "metadata.csv", args.dataset / PAIRS_FILE
    meta = pd.read_csv(meta_path)
    if pairs_path.exists() and not args.refresh:
        pairs = pd.read_csv(pairs_path)
    else:
        pairs = find_pairs(
            args.dataset,
            meta,
            int(cfg["neighbours"]),
            int(cfg["keep_inliers"]),
            cfg["min_inliers"],
            int(cfg["max_rounds"]),
        )
    new = regroup(meta, pairs, cfg["min_inliers"])

    before = leaked(meta, new["group"])
    sizes = new.groupby("group").size()
    print(f"verified pairs stored: {len(pairs)}")
    print(f"groups: {meta['group'].nunique()} -> {len(sizes)} (largest {sizes.max()})")
    n_eval = int((meta["split"] != "train").sum())
    print(f"val/test images sharing a merged group with train (current split): {int(before.sum())}/{n_eval}")
    print(pd.crosstab(meta.loc[before, "source"], meta.loc[before, "split"]).to_string())
    print(f"files changing split: {int((new['split'] != meta['split']).sum())}")
    print(summary(new).to_string())
    if args.dry_run:
        return 0

    moved = move_files(args.dataset, meta["path"], new["path"])
    new.sort_values("path").to_csv(meta_path, index=False, lineterminator="\n")
    pairs.to_csv(pairs_path, index=False, lineterminator="\n")
    print(f"moved {moved} files; wrote {meta_path} and {pairs_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
