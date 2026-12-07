"""Add the BRACOL dataset (whole Arabica leaves + symptom crops) to the existing ``dataset/``.

Why: the merged dataset had only 322 Cercospora images, all extreme JMuBEN close-ups, so whole-leaf photos of
Cercospora were classified as Phoma (the only class with whole leaves showing small round spots).
BRACOL has 147 whole leaves and 378 symptom crops of Cercospora.

The raw sources of the original build were deleted, so BRACOL is merged *incrementally*:

1. Every BRACOL image is processed exactly like coffee-leaf-diseases (border-pad to square, resize 224).
2. pHash (flip/rotation invariant) is compared with every image already in ``dataset/``. A BRACOL leaf within
   Hamming distance 4 of an existing image joins that image's group and split, so near-duplicates never
   cross train/val/test (coffee-leaf-diseases appears to be derived from BRACOL).
3. Other leaves are split 70/15/15 by group, stratified by label (seed 42).
4. Symptom crops follow the split of the leaf they were cut from (file name ``<leaf id>_x_y_w_h.jpg``).
   Crops named ``bmin*/cerc*/ferr*/phom*`` in the authors' repo come from Digipathos (Embrapa), not BRACOL,
   and are skipped (different, unverified licence).

Usage::

    python -m data.add_bracol --src raw/bracol/src/lara2018-master/classification/dataset [--dry-run]

Source: Krohling, Esgario, Ventura (2019) BRACOL, Mendeley Data, doi:10.17632/yy2k5y8mxg.1, CC BY 4.0
(images taken from the authors' repository github.com/esgario/lara2018).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from data import eda
from data.build_dataset import (
    DUP_MAX_DISTANCE,
    JPEG_QUALITY,
    SEED,
    finish,
    quality_flags,
    stratified_group_split,
)

STRESS = {0: "healthy", 1: "miner", 2: "rust", 3: "phoma", 4: "cercospora"}  # 5 = unlabeled in BRACOL
SYMPTOM_DIRS = {"1_health": "healthy", "2_miner": "miner", "3_rust": "rust", "4_phoma": "phoma",
                "5_cercospora": "cercospora"}  # fmt: skip
RATIOS = (0.70, 0.15, 0.15)
SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}  # a group linked to several splits keeps the strictest


def _encode(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def _stats_of_bytes(data: bytes, tmp: Path) -> dict[str, Any]:
    tmp.write_bytes(data)
    return eda.image_stats(tmp)


def load_bracol(src: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    leaves = pd.read_csv(src / "dataset-full.csv")
    active_cols = ["miner", "rust", "phoma", "cercospora"]
    leaves["label"] = leaves["predominant_stress"].map(STRESS)
    leaves["labels_all"] = leaves[active_cols].apply(
        lambda r: "+".join(c for c in active_cols if r[c] == 1) or "healthy", axis=1
    )
    leaves["file"] = leaves["id"].map(lambda i: src / "leaf" / f"{i}.jpg")
    sym = []
    for split_dir in sorted((src / "symptom").iterdir()):
        for cls_dir in sorted(split_dir.iterdir()):
            for f in sorted(cls_dir.glob("*.jpg")):
                if not f.stem[0].isdigit():
                    continue  # bmin*/cerc*/ferr*/phom*: Digipathos (Embrapa), not BRACOL
                sym.append(
                    {"file": f, "label": SYMPTOM_DIRS[cls_dir.name], "leaf_id": int(f.stem.split("_")[0])}
                )
    return leaves, pd.DataFrame(sym)


def process(files: list[Path], workdir: Path) -> pd.DataFrame:
    """Border-pad + resize each file; return encoded bytes, source md5/size and image stats."""
    workdir.mkdir(parents=True, exist_ok=True)

    def job(i_f: tuple[int, Path]) -> dict[str, Any]:
        i, f = i_f
        raw = f.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            data = _encode(finish(im.convert("RGB"), "border"))
        st = _stats_of_bytes(data, workdir / f"{i}.jpg")
        return {"data": data, "orig_md5": hashlib.md5(raw).hexdigest(), "orig_width": w, "orig_height": h,  # noqa: S324
                **{k: st[k] for k in ("brightness", "contrast", "blur_var", "phash_d8")}}  # fmt: skip

    with ThreadPoolExecutor(8) as ex:
        return pd.DataFrame(list(ex.map(job, enumerate(files))))


def existing_hashes(dataset: Path, meta: pd.DataFrame) -> pd.DataFrame:
    def job(p: str) -> dict[str, Any]:
        st = eda.image_stats(dataset / p)
        return {k: st[k] for k in ("brightness", "contrast", "blur_var", "phash_d8")}

    with ThreadPoolExecutor(8) as ex:
        return pd.DataFrame(list(ex.map(job, meta["path"])), index=meta.index)


def nearest(new_hashes: pd.Series, old_hashes: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([int(x, 16) for x in new_hashes], dtype=np.uint64)
    b = np.array([int(x, 16) for x in old_hashes], dtype=np.uint64)
    d = eda.hamming_matrix(a, b)
    return d.argmin(axis=1), d.min(axis=1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True, help="BRACOL classification/dataset folder")
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--work", type=Path, default=Path("raw/bracol/work"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    meta_path = args.dataset / "metadata.csv"
    meta = pd.read_csv(meta_path)
    if (meta["source"] == "bracol").any():
        print("BRACOL already merged into", meta_path, file=sys.stderr)
        return 1

    leaves, sym = load_bracol(args.src)
    print(f"BRACOL: {len(leaves)} leaves ({leaves.label.notna().sum()} labeled), {len(sym)} symptom crops")
    old = existing_hashes(args.dataset, meta)
    lp = process(list(leaves["file"]), args.work / "leaf")
    leaves = pd.concat([leaves.reset_index(drop=True), lp], axis=1)

    # 1) links to images already in the dataset
    idx, dist = nearest(leaves["phash_d8"], old["phash_d8"])
    linked = dist <= DUP_MAX_DISTANCE
    leaves["linked_group"] = np.where(linked, meta["group"].to_numpy()[idx], None)
    leaves["linked_split"] = np.where(linked, meta["split"].to_numpy()[idx], None)
    leaves["linked_source"] = np.where(linked, meta["source"].to_numpy()[idx], None)
    by_source = pd.Series(leaves.loc[linked, "linked_source"]).value_counts().to_dict()
    print(f"leaves near-duplicate of an existing image: {linked.sum()} (by source: {by_source})")

    # 2) groups among BRACOL leaves; a BRACOL group touching existing groups inherits the strictest split
    gid = eda.near_duplicate_groups(leaves["phash_d8"].tolist(), max_distance=DUP_MAX_DISTANCE)
    leaves["group"] = [f"br-{g:05d}" for g in gid]
    inherited: dict[str, str] = {}
    for g, part in leaves[linked].groupby("group"):
        inherited[g] = min(part["linked_split"], key=SPLIT_PRIORITY.__getitem__)
    # 3) the rest: stratified group split (unlabeled leaves take part so their symptom crops get a split)
    free = leaves[~leaves["group"].isin(inherited)].copy()
    free["label_for_split"] = free["label"].fillna("unlabeled")
    split = stratified_group_split(free, RATIOS, seed=SEED, label_col="label_for_split")
    leaves["split"] = leaves["group"].map(inherited).astype(object)
    leaves.loc[free.index, "split"] = split
    # keep the dataset's group id when the leaf duplicates an existing image (so groups stay comparable)
    leaves["group"] = np.where(linked, leaves["linked_group"], leaves["group"])

    # 4) symptom crops follow their leaf
    sym = sym.merge(leaves[["id", "split", "group"]], left_on="leaf_id", right_on="id", how="left")
    missing = sym["split"].isna().sum()
    if missing:
        print(f"symptom crops without a matching leaf (dropped): {missing}")
        sym = sym[sym["split"].notna()].reset_index(drop=True)
    sp = process(list(sym["file"]), args.work / "symptom")
    sym = pd.concat([sym.reset_index(drop=True), sp], axis=1)

    out_leaves = leaves[leaves["label"].notna()].copy()
    out_leaves["variant"] = "full"
    out_leaves["name"] = out_leaves["id"].map(lambda i: f"bracol_leaf{i:04d}.jpg")
    out_leaves["orig_relpath"] = out_leaves["id"].map(lambda i: f"BRACOL/leaf/{i}.jpg")
    sym["variant"] = "symptom"
    sym["labels_all"] = sym["label"]
    sym["name"] = sym["file"].map(lambda f: f"bracol_sym_{f.stem}.jpg")
    sym["orig_relpath"] = sym["file"].map(
        lambda f: f"BRACOL/symptom/{f.parent.parent.name}/{f.parent.name}/{f.name}"
    )
    new = pd.concat([out_leaves, sym], ignore_index=True)
    new["source"] = "bracol"
    new["path"] = new["split"] + "/" + new["label"] + "/" + new["name"]
    flags = quality_flags(new[["brightness", "contrast", "blur_var"]], old)
    new = pd.concat([new, flags], axis=1)

    print("new images by split/label:")
    print(pd.crosstab(new["label"], [new["split"], new["variant"]]))
    if args.dry_run:
        return 0

    for p, data in zip(new["path"], new["data"], strict=True):
        dst = args.dataset / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    merged = pd.concat([meta, new[meta.columns]], ignore_index=True).sort_values(["split", "label", "path"])
    merged.to_csv(meta_path, index=False, lineterminator="\n")
    print(f"wrote {len(new)} images; metadata now {len(merged)} rows -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
