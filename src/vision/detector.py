"""Leaf detector (ONNX Runtime): finds each leaf in a photo so every leaf can be diagnosed separately.

The model is OWLv2 (zero-shot, text query "a leaf") exported by ``scripts/export_leaf_detector.py``.
No leaf-box training data exists yet, so this is a zero-shot detector; see docs/model-card.md for limits.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

log = logging.getLogger(__name__)
DETECTOR_FILES = ("leaf_detector.json", "leaf_detector.int8.onnx")


@dataclass(frozen=True)
class LeafBox:
    x0: int
    y0: int
    x1: int
    y1: int
    score: float

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)


def iou(a: LeafBox, b: LeafBox) -> float:
    ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    return inter / max(1, a.area + b.area - inter)


def contained(inner: LeafBox, outer: LeafBox, frac: float = 0.85) -> bool:
    ix = max(0, min(inner.x1, outer.x1) - max(inner.x0, outer.x0))
    iy = max(0, min(inner.y1, outer.y1) - max(inner.y0, outer.y0))
    return ix * iy >= frac * max(1, inner.area)


def nms(boxes: list[LeafBox], iou_threshold: float = 0.3) -> list[LeafBox]:
    """Greedy IoU NMS (highest score first)."""
    kept: list[LeafBox] = []
    for b in sorted(boxes, key=lambda b: -b.score):
        if all(iou(b, k) < iou_threshold for k in kept):
            kept.append(b)
    return kept


def select_leaves(boxes: list[LeafBox], image_area: int, dominant_frac: float = 0.6) -> list[LeafBox]:
    """Turn NMS output into one box per leaf.

    - A box covering most of the image means a close-up of one leaf (the training-data style): return only
      that box, so the caller classifies the whole image as before (parts of the leaf are not "leaves").
    - A box that contains two or more other boxes is a group of leaves, not a leaf: drop it.
    """
    dominant = [b for b in boxes if b.area >= dominant_frac * image_area]
    if dominant:
        return [max(dominant, key=lambda b: b.score)]
    return [b for b in boxes if sum(contained(o, b) for o in boxes if o is not b) < 2]


class LeafDetector:
    def __init__(
        self,
        model_dir: str | Path = "models/detector",
        score_threshold: float = 0.15,
        min_area_frac: float = 0.02,
        max_leaves: int = 12,
    ) -> None:
        model_dir = Path(model_dir)
        onnx = model_dir / "leaf_detector.int8.onnx"
        if not onnx.exists():
            onnx = model_dir / "leaf_detector.onnx"
        self.meta = json.loads((model_dir / "leaf_detector.json").read_text(encoding="utf-8"))
        self.session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        self.size = int(self.meta["image_size"])
        self.mean = np.array(self.meta["mean"], dtype=np.float32)
        self.std = np.array(self.meta["std"], dtype=np.float32)
        self.score_threshold = score_threshold
        self.min_area_frac = min_area_frac
        self.max_leaves = max_leaves

    def preprocess(self, img: Image.Image) -> np.ndarray:
        """OWLv2 preprocessing: pad bottom/right to a square with grey (0.5), resize, normalise."""
        w, h = img.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (128, 128, 128))
        canvas.paste(img.convert("RGB"), (0, 0))
        arr = (
            np.asarray(canvas.resize((self.size, self.size), Image.Resampling.BILINEAR), dtype=np.float32)
            / 255.0
        )
        arr = (arr - self.mean) / self.std
        return arr.transpose(2, 0, 1)[None].astype(np.float32)

    def detect(self, img: Image.Image) -> list[LeafBox]:
        w, h = img.size
        side = max(w, h)
        scores, boxes, _ = self.session.run(None, {"pixel_values": self.preprocess(img)})
        scores, boxes = scores[0], boxes[0]
        out = []
        for i in np.nonzero(scores >= self.score_threshold)[0]:
            cx, cy, bw, bh = (boxes[i] * side).tolist()
            b = LeafBox(
                x0=int(max(0, cx - bw / 2)), y0=int(max(0, cy - bh / 2)),
                x1=int(min(w, cx + bw / 2)), y1=int(min(h, cy + bh / 2)), score=float(scores[i]),
            )  # fmt: skip
            if b.area >= self.min_area_frac * w * h:
                out.append(b)
        kept = select_leaves(nms(out), w * h)[: self.max_leaves]
        return sorted(
            kept, key=lambda b: (b.y0 // max(1, h // 4), b.x0)
        )  # reading order: rows, then left to right


def crop_leaf(img: Image.Image, box: LeafBox, margin: float = 0.05) -> Image.Image:
    w, h = img.size
    mx, my = int((box.x1 - box.x0) * margin), int((box.y1 - box.y0) * margin)
    return img.crop((max(0, box.x0 - mx), max(0, box.y0 - my), min(w, box.x1 + mx), min(h, box.y1 + my)))


def load_detector(model_dir: str | Path = "models/detector") -> LeafDetector | None:
    """The leaf detector is optional: without it every photo is diagnosed as one leaf."""
    model_dir = Path(model_dir)
    if not (model_dir / "leaf_detector.json").exists():
        log.info("no leaf detector in %s: multi-leaf photos are diagnosed as one image", model_dir)
        return None
    return LeafDetector(model_dir)
