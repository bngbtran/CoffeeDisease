"""ONNX Runtime inference: calibrated prediction, OOD flag, CAM heatmap and per-leaf diagnosis."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from vision import metrics as M
from vision.detector import LeafBox, LeafDetector, crop_leaf
from vision.schemas import DiseasePrediction, LabelScore, LeafPrediction

MIN_SIDE = 32


class InvalidImageError(ValueError):
    """The bytes are not a decodable image (or the image is too small)."""


def load_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise InvalidImageError(f"cannot decode image: {exc}") from exc
    if min(img.size) < MIN_SIDE:
        raise InvalidImageError(f"image too small: {img.size}")
    return img


def to_square(img: Image.Image) -> Image.Image:
    """Pad to square with the median border colour (same idea as the dataset builder), no stretching."""
    w, h = img.size
    if w == h:
        return img
    arr = np.asarray(img)
    ring = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    color = tuple(int(c) for c in np.median(ring, axis=0))
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), color)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def jet(x: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB (jet colormap) without matplotlib."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


class VisionPredictor:
    def __init__(
        self,
        model_dir: str | Path = "models/vision",
        confidence_threshold: float | None = None,
        detector: LeafDetector | None = None,
    ) -> None:
        model_dir = Path(model_dir)
        self.meta: dict[str, Any] = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.labels: list[str] = self.meta["labels"]
        self.size: int = self.meta["image_size"]
        self.mean = np.array(self.meta["mean"], dtype=np.float32)
        self.std = np.array(self.meta["std"], dtype=np.float32)
        self.temperature = float(self.meta["temperature"])
        self.ood_threshold = float(self.meta["ood_energy_threshold"])
        self.confidence_threshold = float(confidence_threshold or self.meta["confidence_threshold"])
        self.version: str = self.meta["model_version"]
        self.cam_weights = self._fc_weights(model_dir / "model.onnx")
        self.detector = detector

    @staticmethod
    def _fc_weights(path: Path) -> np.ndarray | None:
        import onnx
        from onnx import numpy_helper

        for init in onnx.load(str(path)).graph.initializer:
            if init.name.endswith("fc.weight"):
                return numpy_helper.to_array(init)
        return None

    def preprocess(self, img: Image.Image) -> tuple[np.ndarray, Image.Image]:
        square = to_square(img).resize((self.size, self.size), Image.Resampling.BILINEAR)
        x = (np.asarray(square, dtype=np.float32) / 255.0 - self.mean) / self.std
        return x.transpose(2, 0, 1)[None].astype(np.float32), square

    def predict_batch(self, images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([self.preprocess(im)[0] for im in images])
        logits, features = self.session.run(["logits", "features"], {"input": x})
        return logits, features

    def heatmap(self, features: np.ndarray, class_idx: int, base: Image.Image) -> bytes | None:
        if self.cam_weights is None:
            return None
        cam = np.tensordot(self.cam_weights[class_idx], features, axes=(0, 0))
        cam = np.maximum(cam, 0)
        cam = cam / cam.max() if cam.max() > 0 else cam
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(base.size, Image.Resampling.BILINEAR)
        overlay = Image.fromarray(jet(np.asarray(cam_img, dtype=np.float32) / 255.0))
        blended = Image.blend(base.convert("RGB"), overlay, alpha=0.45)
        buf = io.BytesIO()
        blended.save(buf, "PNG")
        return buf.getvalue()

    def decide(self, logits: np.ndarray) -> tuple[str, float, list[LabelScore], bool, int]:
        """Calibrated decision for one logit row: (label, confidence, top-3, is_ood, top class index)."""
        probs = M.softmax(logits[None], self.temperature)[0]
        is_ood = bool(float(M.energy(logits[None], self.temperature)[0]) > self.ood_threshold)
        order = np.argsort(-probs)
        top = int(order[0])
        confidence = float(probs[top])
        label = self.labels[top] if (confidence >= self.confidence_threshold and not is_ood) else "unknown"
        top_k = [LabelScore(label=self.labels[i], score=float(probs[i])) for i in order[:3]]
        return label, confidence, top_k, is_ood, top

    def predict(
        self, data: bytes, include_heatmap: bool = True, detect_leaves: bool = False
    ) -> DiseasePrediction:
        img = load_image(data)
        boxes = self.detector.detect(img) if (detect_leaves and self.detector is not None) else []
        if len(boxes) >= 2:
            return self.predict_leaves(img, boxes, include_heatmap)
        x, square = self.preprocess(img)
        logits, features = self.session.run(["logits", "features"], {"input": x})
        label, confidence, top_k, is_ood, top = self.decide(logits[0])
        return DiseasePrediction(
            label=label,
            confidence=confidence,
            top_k=top_k,
            is_ood=is_ood,
            heatmap_png=self.heatmap(features[0], top, square) if include_heatmap and not is_ood else None,
            model_version=self.version,
            image_size=img.size,
        )

    def predict_leaves(
        self, img: Image.Image, boxes: list[LeafBox], include_heatmap: bool
    ) -> DiseasePrediction:
        """Classify every detected leaf; the overall result is the most important leaf (see main_leaf)."""
        crops = [crop_leaf(img, b) for b in boxes]
        logits, features = self.predict_batch(crops)
        leaves, tops = [], []
        for b, row in zip(boxes, logits, strict=True):
            label, confidence, top_k, is_ood, top = self.decide(row)
            tops.append(top)
            leaves.append(LeafPrediction(
                box=(b.x0, b.y0, b.x1, b.y1), detector_score=min(1.0, b.score), label=label,
                confidence=confidence, top_k=top_k, is_ood=is_ood,
            ))  # fmt: skip
        i = main_leaf(leaves)
        main = leaves[i]
        heat = None
        if include_heatmap and not main.is_ood:
            heat = self.heatmap(features[i], tops[i], self.preprocess(crops[i])[1])
        return DiseasePrediction(
            label=main.label,
            confidence=main.confidence,
            top_k=main.top_k,
            is_ood=all(leaf.is_ood for leaf in leaves),
            heatmap_png=heat,
            model_version=self.version,
            leaves=leaves,
            image_size=img.size,
        )


def main_leaf(leaves: list[LeafPrediction]) -> int:
    """Leaf the overall answer is about: a diseased leaf first, then a healthy one; by confidence."""

    def rank(i: int) -> tuple[int, float]:
        leaf = leaves[i]
        tier = 0 if leaf.label not in ("healthy", "unknown") else (1 if leaf.label == "healthy" else 2)
        return (tier, -leaf.confidence)

    return min(range(len(leaves)), key=rank)
