"""Benchmark the exported vision model: latency, abstention on the test set, OOD sanity checks.

Usage: PYTHONPATH=src python scripts/benchmark_vision.py [--model-dir DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from vision.inference import VisionPredictor


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def synthetic_ood(rng: np.random.Generator) -> dict[str, bytes]:
    """Images that are clearly not coffee leaves; the model should abstain (unknown / OOD) on these."""
    noise = Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
    flat_gray = Image.new("RGB", (224, 224), (128, 128, 128))
    flat_blue = Image.new("RGB", (224, 224), (30, 60, 200))
    stripes = np.zeros((224, 224, 3), dtype=np.uint8)
    stripes[:, ::16] = 255
    gradient = np.tile(np.linspace(0, 255, 224, dtype=np.uint8)[None, :, None], (224, 1, 3))
    return {
        "noise": png_bytes(noise),
        "flat_gray": png_bytes(flat_gray),
        "flat_blue": png_bytes(flat_blue),
        "stripes": png_bytes(Image.fromarray(stripes)),
        "gradient": png_bytes(Image.fromarray(gradient)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/vision")
    ap.add_argument("--metadata", default="dataset/metadata.csv")
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--out", default="reports/vision/benchmark.json")
    args = ap.parse_args()

    pred = VisionPredictor(args.model_dir)
    rng = np.random.default_rng(0)
    test = pd.read_csv(args.metadata)
    test = test[test["split"] == "test"].reset_index(drop=True)
    sample_bytes = (Path(args.root) / test.loc[0, "path"]).read_bytes()

    # latency of the full predict() path (decode + preprocess + ONNX + CAM heatmap), batch 1
    for _ in range(5):
        pred.predict(sample_bytes)
    lat = {}
    for heat in (False, True):
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            pred.predict(sample_bytes, include_heatmap=heat)
            ts.append((time.perf_counter() - t0) * 1000)
        lat["with_heatmap" if heat else "no_heatmap"] = {
            "p50_ms": float(np.percentile(ts, 50)),
            "p95_ms": float(np.percentile(ts, 95)),
        }

    # served behaviour on the test set: abstention rate and accuracy on answered images
    labels, answered, correct, ood = [], 0, 0, 0
    for row in test.itertuples():
        p = pred.predict((Path(args.root) / row.path).read_bytes(), include_heatmap=False)
        labels.append(p.label)
        ood += int(p.is_ood)
        if p.label != "unknown":
            answered += 1
            correct += int(p.label == row.label)
    n = len(test)
    serving = {
        "n": n,
        "coverage": answered / n,
        "abstain_rate": 1 - answered / n,
        "ood_rate": ood / n,
        "selective_accuracy": correct / answered if answered else None,
        "by_source_coverage": {
            s: float(np.mean([labels[i] != "unknown" for i in idx]))
            for s, idx in test.groupby("source").indices.items()
        },
    }

    synth = {}
    for name, data in synthetic_ood(rng).items():
        p = pred.predict(data, include_heatmap=False)
        synth[name] = {"label": p.label, "confidence": round(p.confidence, 4), "is_ood": p.is_ood}
    synth_abstain = float(np.mean([v["label"] == "unknown" for v in synth.values()]))

    result = {
        "model_version": pred.meta["model_version"],
        "latency": lat,
        "serving_test": serving,
        "synthetic_ood": synth,
        "synthetic_ood_abstain_rate": synth_abstain,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
