"""Cut every whole leaf of the dataset out of its background, as the leaf segmenter does at serving time.

    python -m vision.leaf_masks [--out .cache/leaf_masked] [--limit N]

At serving time the leaf segmenter finds each leaf in a photo and ``crop_leaf`` paints everything around it
one flat colour (``FILL_RGB``). This module prepares the same view of the training images, so the classifier
learns on what it will be shown.

Only whole leaves photographed on paper (``variant`` in ``WHOLE_LEAF_VARIANTS``: coffee-leaf-diseases
and BRACOL ``full``) are cut out. Their mask comes from ``background.leaf_mask``, reliable on plain paper.
The YOLO segmenter is not used here: it was trained on field photos (BRACOT) and its masks on studio photos
are poor. Close-ups (JMuBEN, BRACOL symptoms, ``crop``) have no background to remove; at serving time a
leaf that fills the frame is not cut out either (``leaves_to_classify``).

The cut-out leaf (mask box + 5 % margin, background ``FILL_RGB``) is padded to a square and written to
``<out>/<path>`` at the dataset's size. ``<out>/index.csv`` lists every image: ``path, masked, leaf_frac``.
``vision.train`` reads it when ``train.leaf_mask`` > 0. The cache is derived data (gitignored); ``dataset/``
itself is never touched.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from vision.background import WHOLE_LEAF_VARIANTS, leaf_mask
from vision.detector import LeafBox, crop_leaf
from vision.inference import to_square

CACHE_DIR = Path(".cache/leaf_masked")


def load_index(cache_dir: str | Path = CACHE_DIR) -> dict[str, Path]:
    """``dataset path -> masked copy`` for the images that have one (empty if there is no cache)."""
    cache_dir = Path(cache_dir)
    index = cache_dir / "index.csv"
    if not index.exists():
        return {}
    df = pd.read_csv(index)
    return {p: cache_dir / p for p in df.loc[df["masked"], "path"]}


def cut_out(img: Image.Image) -> tuple[Image.Image, float] | None:
    """The leaf on a flat ``FILL_RGB`` background, square, same size; None if the mask cannot be trusted."""
    mask = leaf_mask(np.asarray(img.convert("RGB")))
    if mask is None:
        return None
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    box = LeafBox(x0, y0, x1, y1, 1.0, mask[y0:y1, x0:x1])
    return to_square(crop_leaf(img, box)).resize(img.size, Image.Resampling.BILINEAR), float(mask.mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Masked leaf crops of the dataset (training cache)")
    ap.add_argument("--metadata", type=Path, default=Path("dataset/metadata.csv"))
    ap.add_argument("--root", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=CACHE_DIR)
    ap.add_argument("--limit", type=int, default=None, help="only N images (try-out)")
    args = ap.parse_args(argv)

    meta = pd.read_csv(args.metadata)
    if args.limit:
        meta = meta.sample(min(args.limit, len(meta)), random_state=0)
    rows, t0 = [], time.time()
    for n, (rel, variant) in enumerate(zip(meta["path"], meta["variant"], strict=True), start=1):
        row = {"path": rel, "masked": False, "leaf_frac": 0.0}
        if variant in WHOLE_LEAF_VARIANTS:
            with Image.open(args.root / rel) as im:
                done = cut_out(im.convert("RGB"))
            if done is not None:
                out = args.out / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                done[0].save(out, quality=95)
                row.update(masked=True, leaf_frac=round(done[1], 4))
        rows.append(row)
        if n % 2000 == 0:
            print(f"{n}/{len(meta)} ({time.time() - t0:.0f}s)", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "index.csv", index=False)
    summary = df.merge(meta[["path", "split", "source", "variant"]], on="path")
    print(summary.groupby(["source", "variant", "split"])["masked"].mean().round(3).unstack().to_string())
    print(f"masked {int(df['masked'].sum())}/{len(df)} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
