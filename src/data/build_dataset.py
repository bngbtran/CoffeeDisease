"""Build the single training dataset from the two raw sources.

Raw input (see ``configs/data.yaml``):
    JMuBEN/{Cerscospora,Leaf rust,Phoma,Healthy,Miner}   single-label crops, heavily duplicated
    coffee-leaf-diseases/{train,test}/{images,masks}       whole leaves, multi-label + masks

Output (ImageFolder layout, every image 224x224 RGB JPEG without EXIF)::

    <out>/train/<label>/*.jpg
    <out>/val/<label>/*.jpg
    <out>/test/<label>/*.jpg
    <out>/metadata.csv            one row per image: split, label, source, group, original file, flags

Steps (decisions recorded in dataset/README.md):
    1. Map raw class names to canonical labels.
    2. JMuBEN: keep one file per MD5 (exact duplicates removed).
    3. Group near-duplicates (flip/rotation-invariant pHash, Hamming <= 4) -> ``group``.
       All images of a group always land in the same split (no leakage).
    4. coffee-leaf-diseases: keep the official test split as test; split train into train/val by group.
       Each image is exported twice: the whole leaf (``full``, padded with the paper colour) and a square
       close-up centred on the lesions (``crop``, located with the mask; leaf centre for healthy leaves).
       Images with two diseases keep them all in ``labels_all``; ``label`` = disease with the largest
       mask area. For ``crop`` images ``labels_all`` lists only the lesions visible in the crop
       (always including ``label``).
    5. JMuBEN: stratified group split 70/15/15 (seed 42).
    6. Make square without stretching (JMuBEN non-square crops: centred square), resize to 224,
       save JPEG q=95 without EXIF.
    7. Quality flags (dark / bright / low contrast / blurry) are recorded, never used to drop images.

CLI::

    python -m data.build_dataset --raw raw --out dataset_build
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

IMAGE_SIZE = 224
JPEG_QUALITY = 95
DUP_MAX_DISTANCE = 4
SEED = 42
JMUBEN_RATIOS = (0.70, 0.15, 0.15)
CLD_TRAIN_VAL_RATIOS = (0.85, 0.15, 0.0)
CROP_MARGIN = 0.03
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- image ops


def border_color(arr: np.ndarray) -> tuple[int, int, int]:
    """Median colour of the outermost pixel ring (used to pad whole-leaf photos)."""
    ring = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    med = np.median(ring.reshape(-1, arr.shape[-1]), axis=0)
    return int(med[0]), int(med[1]), int(med[2])


def pad_to_square(img: Image.Image, mode: str = "reflect") -> Image.Image:
    """Make the image square without stretching.

    ``mode``: ``center_crop`` (keep the centred square), ``border`` (pad with the median border colour)
    or ``reflect`` (mirror padding; not used for the dataset because it creates kaleidoscope artefacts).
    """
    w, h = img.size
    if w == h:
        return img
    if mode == "center_crop":
        return img.crop(center_square((w, h)))
    arr = np.asarray(img.convert("RGB"))
    diff = abs(w - h)
    before, after = diff // 2, diff - diff // 2
    pad = ((before, after), (0, 0), (0, 0)) if h < w else ((0, 0), (before, after), (0, 0))
    if mode == "reflect" and min(w, h) > max(before, after):
        out = np.pad(arr, pad, mode="reflect")
    elif mode == "reflect":
        out = np.pad(arr, pad, mode="symmetric")
    elif mode == "border":
        color = border_color(arr)
        out = np.stack([np.pad(arr[..., c], pad[:2], constant_values=color[c]) for c in range(3)], axis=-1)
    else:
        raise ValueError(f"unknown pad mode: {mode}")
    return Image.fromarray(out.astype(np.uint8))


def leaf_bbox(mask_rgb: np.ndarray, background: tuple[int, int, int], margin: float = CROP_MARGIN) -> tuple:
    """Bounding box (left, top, right, bottom) of all non-background mask pixels, plus a margin."""
    fg = np.any(mask_rgb != np.array(background, dtype=mask_rgb.dtype), axis=-1)
    ys, xs = np.nonzero(fg)
    h, w = fg.shape
    if len(xs) == 0:
        return 0, 0, w, h
    mx, my = int(w * margin), int(h * margin)
    return max(0, xs.min() - mx), max(0, ys.min() - my), min(w, xs.max() + 1 + mx), min(h, ys.max() + 1 + my)


def center_square(size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Largest centred square box (left, top, right, bottom) for an image of ``size`` (w, h)."""
    w, h = size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return left, top, left + side, top + side


def lesion_square(
    mask_rgb: np.ndarray,
    background: tuple[int, int, int],
    lesion_colors: list[tuple[int, int, int]],
    scale: float = 1.1,
) -> tuple[int, int, int, int]:
    """Square close-up box centred on the lesions (median lesion pixel), or on the leaf if healthy.

    The side is the leaf's bounding-box height times ``scale`` (clamped to the image), so the crop
    looks like a field close-up rather than a thin whole leaf.
    """
    h, w = mask_rgb.shape[:2]
    left, top, right, bottom = leaf_bbox(mask_rgb, background, margin=0.0)
    side = int(min(h, w, max(32, (bottom - top) * scale)))
    lesion = np.zeros((h, w), dtype=bool)
    for color in lesion_colors:
        lesion |= np.all(mask_rgb == np.array(color, dtype=mask_rgb.dtype), axis=-1)
    ys, xs = np.nonzero(lesion)
    if len(xs):
        cx, cy = int(np.median(xs)), int(np.median(ys))
    else:
        cx, cy = (left + right) // 2, (top + bottom) // 2

    def box_at(x: int, y: int) -> tuple[int, int, int, int]:
        x0 = min(max(0, x - side // 2), w - side)
        y0 = min(max(0, y - side // 2), h - side)
        return x0, y0, x0 + side, y0 + side

    box = box_at(cx, cy)
    if len(xs) and not lesion[box[1] : box[3], box[0] : box[2]].any():
        # the median fell between scattered lesions: centre on the lesion pixel nearest to it
        i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        box = box_at(int(xs[i]), int(ys[i]))
    return box


def labels_in_box(
    mask_rgb: np.ndarray, box: tuple[int, int, int, int], lesion_colors: dict[str, tuple[int, int, int]]
) -> list[str]:
    """Lesion labels that have at least one mask pixel inside ``box``."""
    sub = mask_rgb[box[1] : box[3], box[0] : box[2]]
    return [
        name
        for name, c in lesion_colors.items()
        if np.all(sub == np.array(c, dtype=sub.dtype), axis=-1).any()
    ]


def finish(img: Image.Image, pad_mode: str) -> Image.Image:
    img = pad_to_square(img.convert("RGB"), pad_mode)
    return img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)


def _export_job(job: dict[str, Any]) -> str | None:
    """Write one output image. For ``crop`` returns the lesion labels visible in the crop."""
    src, dst = Path(job["src"]), Path(job["dst"])
    visible: str | None = None
    with Image.open(src) as im:
        im = im.convert("RGB")
        if job["variant"] == "crop":
            colors = {k: tuple(v) for k, v in job["lesion_colors"].items()}
            with Image.open(job["mask"]) as m:
                mask = np.asarray(m.convert("RGB"))
            target = [colors[job["label"]]] if job["label"] in colors else []
            box = lesion_square(mask, tuple(job["background"]), target)
            visible = "+".join(labels_in_box(mask, box, colors)) or "healthy"
            im = im.crop(box)
        out = finish(im, job["pad_mode"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, "JPEG", quality=JPEG_QUALITY)  # no exif= argument -> EXIF dropped
    return visible


# --------------------------------------------------------------------------- labels / groups / splits


def primary_label(row: pd.Series, label_cols: list[str]) -> tuple[str, str]:
    """(label, labels_all) for a multi-label row; ties/zero area fall back to column order."""
    active = [c for c in label_cols if row.get(c) == 1]
    if not active:
        return "healthy", "healthy"
    best = max(active, key=lambda c: (row.get(f"px_{c}", 0.0), -label_cols.index(c)))
    return best, "+".join(active)


def assign_groups(df: pd.DataFrame, prefix: str, max_distance: int = DUP_MAX_DISTANCE) -> pd.Series:
    uniq = df["phash_d8"].unique().tolist()
    gid = dict(zip(uniq, eda.near_duplicate_groups(uniq, max_distance=max_distance), strict=True))
    return df["phash_d8"].map(lambda h: f"{prefix}-{gid[h]:05d}")


def stratified_group_split(
    df: pd.DataFrame,
    ratios: tuple[float, float, float],
    seed: int = SEED,
    label_col: str = "label",
    group_col: str = "group",
) -> pd.Series:
    """Assign each group to train/val/test so that each label's image counts follow ``ratios``.

    Groups are shuffled per label and greedily given to the split furthest below its target.
    A group never spans two splits.
    """
    rng = np.random.default_rng(seed)
    split_of: dict[str, str] = {}
    for _, part in df.groupby(label_col, sort=True):
        sizes = part.groupby(group_col).size()
        order = sizes.index.to_numpy().copy()
        rng.shuffle(order)
        total = sizes.sum()
        filled = dict.fromkeys(SPLITS, 0)
        for g in order:
            deficit = {s: ratios[i] * total - filled[s] for i, s in enumerate(SPLITS) if ratios[i] > 0}
            target = max(deficit, key=lambda s: deficit[s])
            split_of[g] = target
            filled[target] += int(sizes[g])
    return df[group_col].map(split_of)


def quality_flags(stats: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Same thresholds as the EDA notebook: 1st / 99th percentile of the reference set."""
    th = {
        "too_dark": reference.brightness.quantile(0.01),
        "too_bright": reference.brightness.quantile(0.99),
        "low_contrast": reference.contrast.quantile(0.01),
        "blurry": reference.blur_var.quantile(0.01),
    }
    return pd.DataFrame(
        {
            "flag_too_dark": stats.brightness < th["too_dark"],
            "flag_too_bright": stats.brightness > th["too_bright"],
            "flag_low_contrast": stats.contrast < th["low_contrast"],
            "flag_blurry": stats.blur_var < th["blurry"],
        },
        index=stats.index,
    )


# --------------------------------------------------------------------------- plan + export


def plan(cfg: dict[str, Any], raw: Path, stats_cache: Path) -> pd.DataFrame:
    """Return one row per output image (before export)."""
    cld_cfg = cfg["sources"]["coffee_leaf_diseases"]
    palette = eda.read_mask_palette(raw / cld_cfg["mask_colors"])
    stats = eda.load_or_scan(eda.list_images(cfg, raw), raw, stats_cache, palette)

    # ---- JMuBEN / JMuBEN2
    jm = stats[stats.dataset == "jmuben"].sort_values("relpath").copy()
    jm["group"] = assign_groups(jm, "jm")  # computed on all files, before dedup
    jm = jm.drop_duplicates("md5", keep="first").copy()
    jm["split"] = stratified_group_split(jm, JMUBEN_RATIOS)
    jm = jm.join(quality_flags(jm, jm))
    jm = jm.assign(
        source=jm.origin.str.lower(),
        variant="orig",
        labels_all=jm.label,
        pad_mode="center_crop",
        mask=None,
        out_name=lambda d: d.source + "_" + d.md5.str[:12] + ".jpg",
    )

    # ---- coffee-leaf-diseases
    cl = stats[stats.dataset == "coffee_leaf_diseases"].copy()
    labels = cl.apply(lambda r: primary_label(r, cld_cfg["label_columns"]), axis=1, result_type="expand")
    cl["label"], cl["labels_all"] = labels[0], labels[1]
    cl["group"] = assign_groups(cl, "cld")
    is_train = cl["split"].eq("train")  # official split from the raw folders
    cl.loc[~is_train, "split"] = "test"
    cl.loc[is_train, "split"] = stratified_group_split(cl[is_train], CLD_TRAIN_VAL_RATIOS)
    for f in ("flag_too_dark", "flag_too_bright", "flag_low_contrast", "flag_blurry"):
        cl[f] = False
    cl["source"] = "cld"
    cl["pad_mode"] = "border"
    cl["mask"] = cl.mask_relpath.map(lambda p: str(raw / p))
    variants = []
    for variant in ("full", "crop"):
        v = cl.copy()
        v["variant"] = variant
        v["out_name"] = (
            "cld_" + v.relpath.str.extract(r"/(train|test)/")[0] + "_" + v.image_id.astype(int).astype(str)
        ) + f"_{variant}.jpg"
        variants.append(v)
    cl_all = pd.concat(variants, ignore_index=True)

    cols = [
        "split", "label", "labels_all", "source", "variant", "group", "relpath", "md5", "width", "height",
        "flag_too_dark", "flag_too_bright", "flag_low_contrast", "flag_blurry",
        "pad_mode", "mask", "out_name",
    ]  # fmt: skip
    out = pd.concat([jm[cols], cl_all[cols]], ignore_index=True)
    out["background"] = [palette["background"]] * len(out)
    out["lesion_colors"] = [{c: palette[c] for c in cld_cfg["label_columns"]}] * len(out)
    out["path"] = out.split + "/" + out.label + "/" + out.out_name
    if out.path.duplicated().any():
        raise RuntimeError("output file name collision")
    leak = out.groupby("group").split.nunique()
    if (leak > 1).any():
        raise RuntimeError(f"groups spanning several splits: {list(leak[leak > 1].index[:5])}")
    return out


def export(rows: pd.DataFrame, raw: Path, out: Path, workers: int | None = None) -> pd.DataFrame:
    jobs = [
        {
            "src": str(raw / r.relpath),
            "dst": str(out / r.path),
            "variant": r.variant,
            "mask": r.mask,
            "background": r.background,
            "pad_mode": r.pad_mode,
            "lesion_colors": r.lesion_colors,
            "label": r.label,
        }
        for r in rows.itertuples()
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        visible = list(pool.map(_export_job, jobs, chunksize=32))
    rows = rows.copy()
    is_crop = rows.variant.eq("crop").to_numpy()
    rows.loc[is_crop, "labels_all"] = [v for v, c in zip(visible, is_crop, strict=True) if c]
    lost = rows[is_crop & ~rows.apply(lambda r: r.label in r.labels_all.split("+"), axis=1).to_numpy()]
    if len(lost):
        raise RuntimeError(f"{len(lost)} crops lost their primary lesion, e.g. {lost.path.iloc[0]}")
    meta = rows.drop(columns=["pad_mode", "mask", "out_name", "background", "lesion_colors"]).rename(
        columns={"relpath": "orig_relpath", "md5": "orig_md5", "width": "orig_width", "height": "orig_height"}
    )
    meta = meta[["path"] + [c for c in meta.columns if c != "path"]].sort_values("path")
    meta.to_csv(out / "metadata.csv", index=False, lineterminator="\n")  # LF: identical after git checkout
    return meta


def summary(meta: pd.DataFrame) -> pd.DataFrame:
    table = meta.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
    table = table.reindex(columns=list(SPLITS), fill_value=0)
    table["total"] = table.sum(axis=1)
    table.loc["total"] = table.sum()
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the merged 224x224 training dataset")
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("dataset_build"))
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--stats-cache", type=Path, default=Path("reports/eda/image_stats.csv.gz"))
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    rows = plan(eda.load_config(args.config), args.raw, args.stats_cache)
    meta = export(rows, args.raw, args.out)
    print(summary(meta).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
