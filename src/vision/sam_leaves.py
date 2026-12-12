"""Find every leaf in a photo: the YOLO leaf segmenter first, then SAM 2 for the leaves it misses.

The YOLO11n-seg segmenter (``detector.LeafSegmenter``) is fast and its masks are clean, but it was trained on
whole coffee trees (BRACOT) and misses many leaves on seedlings, dense foliage or close-ups. SAM 2 ("segment
anything", ``models/sam/sam2.1_t.pt``, Apache-2.0) separates any object it is pointed at, but does not know
what a leaf is. Together:

1. YOLO leaves are kept as they are.
2. Points are laid on a grid over the plant-coloured pixels (green / yellow, see ``plant_mask``) that no leaf
   covers yet. SAM 2 turns each point into one mask. The image is encoded once; points are sent in batches,
   and points already covered by an accepted mask are dropped before the next batch.
3. A SAM mask is accepted as a leaf when SAM is confident, it is mostly plant-coloured, it has a leaf-like
   size, and it does not overlap a leaf already found.

SAM needs ``torch`` + ``ultralytics`` (in the ``msa`` environment). Without them, or without the weights, the
app falls back to the YOLO segmenter alone (``load_leaf_finder``).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from vision.detector import LeafBox, LeafSegmenter, load_detector, reading_order

log = logging.getLogger(__name__)
SAM_WEIGHTS = "sam2.1_t.pt"
MAX_SIDE = 1024  # SAM works at 1024 px; larger photos are reduced first


def plant_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels that look like leaf tissue: green to yellow hue, some colour, not black."""
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(axis=2), x.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    delta = np.maximum(mx - mn, 1e-6)
    hue = (
        np.where(mx == r, ((g - b) / delta) % 6, np.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4))
        / 6
    )
    return (hue > 0.10) & (hue < 0.45) & (sat > 0.15) & (mx > 0.08)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared pixels over the smaller mask (1 = one mask lies inside the other)."""
    return float((a & b).sum()) / max(1, min(int(a.sum()), int(b.sum())))


def to_box(mask: np.ndarray, score: float) -> LeafBox | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return LeafBox(x0, y0, x1, y1, float(score), mask[y0:y1, x0:x1].copy())


def full_mask(b: LeafBox, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), bool)
    if b.mask is not None:
        m[b.y0 : b.y1, b.x0 : b.x1] = b.mask
    else:
        m[b.y0 : b.y1, b.x0 : b.x1] = True
    return m


class LeafFinder:
    """``detect(img) -> list[LeafBox]`` (same interface as ``LeafSegmenter``), masks included."""

    def __init__(
        self,
        segmenter: LeafSegmenter | None,
        sam_path: str | Path,
        grid: int = 16,
        batch: int = 48,
        min_score: float = 0.75,
        min_plant: float = 0.6,
        min_area_frac: float = 0.002,
        max_area_frac: float = 0.35,
        max_overlap: float = 0.3,
        max_leaves: int = 40,
    ) -> None:
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never pip-install anything at serving time
        os.environ.setdefault("YOLO_OFFLINE", "true")
        from ultralytics.models.sam import SAM2Predictor

        self.segmenter = segmenter
        overrides = {"conf": 0.0, "task": "segment", "mode": "predict", "imgsz": 1024}
        overrides |= {"model": str(sam_path), "save": False, "verbose": False}
        self.predictor = SAM2Predictor(overrides=overrides)
        self.grid, self.batch = grid, batch
        self.min_score, self.min_plant = min_score, min_plant
        self.min_area_frac, self.max_area_frac = min_area_frac, max_area_frac
        self.max_overlap, self.max_leaves = max_overlap, max_leaves

    def detect(self, img: Image.Image) -> list[LeafBox]:
        t0 = time.perf_counter()
        w0, h0 = img.size
        scale = min(1.0, MAX_SIDE / max(w0, h0))
        im = img.convert("RGB")
        if scale < 1:
            im = im.resize((round(w0 * scale), round(h0 * scale)), Image.Resampling.BILINEAR)
        rgb = np.asarray(im)
        h, w = rgb.shape[:2]
        plant = plant_mask(rgb)

        found: list[tuple[np.ndarray, float]] = []
        if self.segmenter is not None:
            found = [(full_mask(b, h, w), b.score) for b in self.segmenter.detect(im)]
        covered = np.zeros((h, w), bool)
        for m, _ in found:
            covered |= m

        step = max(8, min(w, h) // self.grid)
        points = [(x, y) for y in range(step // 2, h, step) for x in range(step // 2, w, step) if plant[y, x]]
        self.predictor.set_image(rgb[:, :, ::-1].copy())  # BGR, as ultralytics expects
        try:
            while points and len(found) < self.max_leaves:
                todo = [p for p in points if not covered[p[1], p[0]]]
                if not todo:
                    break
                # spread each batch over the image: every k-th remaining point
                k = max(1, len(todo) // self.batch)
                batch, points = (
                    todo[::k][: self.batch],
                    [p for p in todo if p not in set(todo[::k][: self.batch])],
                )
                res = self.predictor(points=[[list(p)] for p in batch], labels=[[1] for _ in batch])[0]
                if res.masks is None:
                    continue
                masks = res.masks.data.cpu().numpy().astype(bool)
                scores = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.ones(len(masks))
                for m, s in sorted(zip(masks, scores, strict=False), key=lambda t: -float(t[1])):
                    area = m.mean()
                    if s < self.min_score or not (self.min_area_frac <= area <= self.max_area_frac):
                        continue
                    if plant[m].mean() < self.min_plant:
                        continue
                    if any(overlap(m, f) >= self.max_overlap for f, _ in found):
                        continue
                    found.append((m, float(s)))
                    covered |= m
        finally:
            self.predictor.reset_image()

        leaves = []
        for m, s in found[: self.max_leaves]:
            if scale < 1:  # back to the size of the photo that was sent
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w0, h0))) >= 128
            b = to_box(m, s)
            if b is not None and b.x1 - b.x0 >= 8 and b.y1 - b.y0 >= 8:
                leaves.append(b)
        log.info("leaf finder: %d leaves in %.1fs", len(leaves), time.perf_counter() - t0)
        return reading_order(leaves, h0)


def load_leaf_finder(
    segmenter_dir: str | Path = "models/segmenter", sam_dir: str | Path | None = None
) -> LeafFinder | LeafSegmenter | None:
    """YOLO + SAM 2 when the SAM weights and ultralytics are there; else YOLO alone; else None (one leaf).

    ``sam_dir`` defaults to ``$SAM_MODEL_DIR`` or ``models/sam``; ``SAM_MODEL_DIR=none`` turns SAM off.
    """
    segmenter = load_detector(segmenter_dir)
    sam_dir = sam_dir or os.getenv("SAM_MODEL_DIR", "models/sam")
    if str(sam_dir).lower() in ("", "none", "off"):
        return segmenter
    sam_path = Path(sam_dir) / SAM_WEIGHTS
    if not sam_path.exists():
        log.info("no SAM weights at %s: leaves are found by the YOLO segmenter alone", sam_path)
        return segmenter
    try:
        return LeafFinder(segmenter, sam_path)
    except ImportError:
        log.warning("SAM weights found but ultralytics/torch is missing: YOLO segmenter alone")
        return segmenter
