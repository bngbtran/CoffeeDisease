"""Export a zero-shot leaf detector (OWLv2, fixed text query) to ONNX for torch-free serving.

OWLv2 detects objects described by text. The text side is computed once here for fixed queries, so the
exported graph takes only an image and returns, per candidate box, a "leaf" score and the box.

Usage:
  python scripts/export_leaf_detector.py [--model google/owlv2-base-patch16-ensemble] [--out models/detector]
Writes leaf_detector.onnx (fp32), leaf_detector.int8.onnx (served) and leaf_detector.json.
Requires torch + transformers (training env only; serving needs onnxruntime).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor

QUERIES = ["a photo of a leaf", "a leaf", "a coffee leaf"]


class LeafDetector(torch.nn.Module):
    def __init__(self, model: Owlv2ForObjectDetection, query_embeds: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("query_embeds", query_embeds)  # (1, Q, D)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.model.image_embedder(pixel_values=pixel_values)[0]  # (1, h, w, D)
        b, h, w, d = feature_map.shape
        image_feats = feature_map.reshape(b, h * w, d)
        boxes = self.model.box_predictor(image_feats, feature_map)  # (1, N, 4) cx, cy, w, h in [0, 1]
        logits, _ = self.model.class_predictor(image_feats, self.query_embeds)  # (1, N, Q)
        objectness = self.model.objectness_predictor(image_feats)  # (1, N)
        scores = torch.sigmoid(logits).max(dim=-1).values  # best query per box
        return scores, boxes, torch.sigmoid(objectness)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--out", type=Path, default=Path("models/detector"))
    args = ap.parse_args()

    proc = Owlv2Processor.from_pretrained(args.model)
    model = Owlv2ForObjectDetection.from_pretrained(args.model).eval()
    with torch.no_grad():
        text = proc(text=[QUERIES], return_tensors="pt")
        query_embeds = model.owlv2.get_text_features(
            input_ids=text["input_ids"], attention_mask=text["attention_mask"]
        )
        query_embeds = query_embeds / query_embeds.norm(dim=-1, keepdim=True)
    det = LeafDetector(model, query_embeds[None]).eval()
    size = proc.image_processor.size["height"]
    dummy = torch.zeros(1, 3, size, size)
    args.out.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out / "leaf_detector.onnx"
    with torch.no_grad():
        torch.onnx.export(
            det, (dummy,), str(onnx_path), input_names=["pixel_values"],
            output_names=["scores", "boxes", "objectness"], opset_version=17, dynamo=False,
        )  # fmt: skip
    ip = proc.image_processor
    meta = {
        "source_model": args.model,
        "queries": QUERIES,
        "image_size": size,
        "mean": list(ip.image_mean),
        "std": list(ip.image_std),
        "pad_value": 0.5,  # OWLv2 pads the image to a square with grey before resizing
        "box_format": "cxcywh_normalized_to_padded_square",
    }
    (args.out / "leaf_detector.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.0f} MB)")
    # int8 weights: 4x smaller and ~40% faster on CPU; this is the file the API loads first
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = args.out / "leaf_detector.int8.onnx"
    quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
    print(f"wrote {int8_path} ({int8_path.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
