"""Leaf segmenter (ONNX Runtime): finds each leaf in a photo, with its mask, so every leaf is diagnosed alone.

The model is a YOLO11n-seg instance segmenter with a single class ``leaf``, trained on BRACOT (whole coffee
trees photographed in the field, CC BY 4.0) in the CoffeeLeaf-AI project and exported to ONNX by
``scripts/export_leaf_segmenter.py``. Only numpy + Pillow + onnxruntime are needed to run it.

Each leaf is cut out with its mask and everything around it is painted one flat colour (``FILL_RGB``), the
same way the training images are prepared (``python -m vision.leaf_masks``). The classifier then never sees
the background, so it cannot use it as a shortcut ("garden background => Phoma").
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

log = logging.getLogger(__name__)
DETECTOR_FILES = ("leaf_segmenter.json", "leaf_segmenter.onnx")
FILL_RGB = (124, 116, 104)  # flat background colour around a cut-out leaf (train and serve)
WHOLE_IMAGE_FRAC = 0.9  # a leaf mask this large means a close-up: the photo itself is the leaf


@dataclass(frozen=True)
class LeafBox:
    x0: int
    y0: int
    x1: int
    y1: int
    score: float
    # boolean mask of the box region (shape y1-y0 x x1-x0); None for a plain box
    mask: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)

    @property
    def leaf_area(self) -> int:
        """Pixels of the leaf itself (the mask), or the box area without a mask."""
        return int(self.mask.sum()) if self.mask is not None else self.area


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


def reading_order(boxes: list[LeafBox], height: int) -> list[LeafBox]:
    """Rows (quarters of the image height), then left to right: the numbers drawn on the photo."""
    return sorted(boxes, key=lambda b: (b.y0 // max(1, height // 4), b.x0))


def letterbox(img: Image.Image, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping the aspect ratio and pad to ``size`` x ``size`` with grey (YOLO preprocessing)."""
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR), (px, py))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, r, (px, py)


class LeafSegmenter:
    def __init__(
        self,
        model_dir: str | Path = "models/segmenter",
        conf: float | None = None,
        iou_threshold: float = 0.7,
        min_area_frac: float = 0.01,
        max_leaves: int = 12,
    ) -> None:
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "leaf_segmenter.json").read_text(encoding="utf-8"))
        self.session = ort.InferenceSession(
            str(model_dir / "leaf_segmenter.onnx"), providers=["CPUExecutionProvider"]
        )
        self.size = int(self.meta["image_size"])
        self.conf = float(conf if conf is not None else self.meta.get("conf", 0.25))
        self.iou_threshold = iou_threshold
        self.min_area_frac = min_area_frac
        self.max_leaves = max_leaves

    def detect(self, img: Image.Image) -> list[LeafBox]:
        w, h = img.size
        x, r, (px, py) = letterbox(img, self.size)
        pred, protos = self.session.run(None, {"images": x})
        pred = pred[0].T  # (anchors, 4 box + 1 score + 32 mask coefficients)
        pred = pred[pred[:, 4] >= self.conf]
        if not len(pred):
            return []
        cx, cy, bw, bh, score = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3], pred[:, 4]
        corners = zip(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, score, strict=True)
        cand = [LeafBox(int(a), int(b), int(c), int(d), float(s)) for a, b, c, d, s in corners]
        kept = {id(b) for b in nms(cand, self.iou_threshold)}  # boxes in letterbox pixels
        chosen = [(i, b) for i, b in enumerate(cand) if id(b) in kept][: self.max_leaves]

        _, mh, mw = protos[0].shape
        proto = protos[0].reshape(len(protos[0]), -1)
        ys, xs = np.ogrid[:mh, :mw]
        sx, sy = mw / self.size, mh / self.size
        leaves = []
        for i, b in chosen:
            m = (1 / (1 + np.exp(-(pred[i, 5:] @ proto)))).reshape(mh, mw)
            # zero outside the box (in mask space), as YOLO does
            m = m * ((xs >= b.x0 * sx) & (xs < b.x1 * sx) & (ys >= b.y0 * sy) & (ys < b.y1 * sy))
            full = Image.fromarray((m * 255).astype(np.uint8))
            full = full.resize((self.size, self.size), Image.Resampling.BILINEAR)
            full = full.crop((px, py, self.size - px, self.size - py))
            full = full.resize((w, h), Image.Resampling.BILINEAR)
            x0, y0 = max(0, int((b.x0 - px) / r)), max(0, int((b.y0 - py) / r))  # box in image pixels
            x1, y1 = min(w, int((b.x1 - px) / r) + 1), min(h, int((b.y1 - py) / r) + 1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            mask = np.asarray(full.crop((x0, y0, x1, y1))) >= 128
            if mask.sum() < self.min_area_frac * w * h:
                continue
            leaves.append(LeafBox(x0, y0, x1, y1, b.score, mask))
        return reading_order(leaves, h)


# Old name, kept for callers: they only need ``detect(img) -> list[LeafBox]``.
LeafDetector = LeafSegmenter


def leaves_to_classify(leaves: list[LeafBox], image_area: int) -> list[LeafBox]:
    """No leaf, or one leaf filling the frame (a close-up), means: classify the whole photo instead."""
    if not leaves or max(lf.leaf_area for lf in leaves) >= WHOLE_IMAGE_FRAC * image_area:
        return []
    return leaves


def crop_leaf(
    img: Image.Image, box: LeafBox, margin: float = 0.05, fill: tuple[int, int, int] | None = FILL_RGB
) -> Image.Image:
    """The box plus a small margin; with a mask and ``fill``, everything but the leaf is painted ``fill``."""
    w, h = img.size
    mx, my = int((box.x1 - box.x0) * margin), int((box.y1 - box.y0) * margin)
    cx0, cy0 = max(0, box.x0 - mx), max(0, box.y0 - my)
    cx1, cy1 = min(w, box.x1 + mx), min(h, box.y1 + my)
    crop = img.crop((cx0, cy0, cx1, cy1))
    if box.mask is None or fill is None:
        return crop
    m = Image.new("L", crop.size, 0)
    m.paste(Image.fromarray(box.mask.astype(np.uint8) * 255), (box.x0 - cx0, box.y0 - cy0))
    return Image.composite(crop, Image.new("RGB", crop.size, fill), m)


def load_detector(model_dir: str | Path = "models/segmenter") -> LeafSegmenter | None:
    """The leaf segmenter is optional: without it every photo is diagnosed as one leaf."""
    model_dir = Path(model_dir)
    if not (model_dir / "leaf_segmenter.json").exists():
        log.info("no leaf segmenter in %s: every photo is diagnosed as one leaf", model_dir)
        return None
    return LeafSegmenter(model_dir)
