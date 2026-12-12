"""Field test: a few real garden photos, scored the way the app answers them.

The regular test set comes from the same sources as train (leaves on white paper, JMuBEN close-ups), so it
says nothing about photos taken in a garden. This set does, even though it is tiny. Labels are in
datasets/field_test/labels.csv (see the README there).

Usage: PYTHONPATH=src python -m vision.field_eval [--model-dir DIR] [--out reports/vision/field_test.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

UNSURE = "unsure"  # nobody can tell the disease from the photo: reported, not scored
UNKNOWN = "unknown"  # not one of the 5 classes (e.g. a yellow, starved leaf): the model should abstain


def accepted(expected: str, accept: str | float) -> set[str]:
    """Labels counted as correct: the expected one plus the `accept` list (a leaf can have two diseases)."""
    extra = accept.split(";") if isinstance(accept, str) and accept else []
    return {expected, *(a.strip() for a in extra)}


def outcome(expected: str, ok: set[str], predicted: str) -> str | None:
    """correct | abstain | wrong; None when the truth itself is unsure."""
    if expected == UNSURE:
        return None
    if expected == UNKNOWN:
        return "correct" if predicted == UNKNOWN else "wrong"
    if predicted == UNKNOWN:
        return "abstain"
    return "correct" if predicted in ok else "wrong"


def evaluate(
    predictor: Any, folder: Path, labels: pd.DataFrame, detect_leaves: bool = True
) -> dict[str, Any]:
    images = []
    for r in labels.itertuples():
        data = (folder / "images" / r.file).read_bytes()
        if hashlib.md5(data).hexdigest() != r.md5:
            raise ValueError(f"{r.file} differs from the image the label was written for (md5)")
        p = predictor.predict(data, include_heatmap=False, detect_leaves=detect_leaves)
        images.append(
            {
                "file": r.file,
                "expected": r.expected,
                "predicted": p.label,
                "confidence": round(float(p.confidence), 4),
                "is_ood": bool(p.is_ood),
                "top_k": {s.label: round(float(s.score), 4) for s in p.top_k},
                "leaves": len(p.leaves or []),
                "also_present": list(getattr(p, "also_present", [])),
                "outcome": outcome(r.expected, accepted(r.expected, r.accept), p.label),
            }
        )
    scored = [i["outcome"] for i in images if i["outcome"] is not None]
    return {
        "n": len(images),
        "n_scored": len(scored),
        **{k: scored.count(k) for k in ("correct", "abstain", "wrong")},
        "labels_confirmed": int((labels["confirmed"] == "yes").sum()),
        "images": images,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score the model on the field photos in datasets/field_test")
    ap.add_argument("--model-dir", default="models/vision")
    ap.add_argument("--dir", type=Path, default=Path("datasets/field_test"))
    ap.add_argument("--out", type=Path, default=Path("reports/vision/field_test.json"))
    ap.add_argument("--no-detector", action="store_true", help="classify every photo as one leaf")
    args = ap.parse_args(argv)

    labels = pd.read_csv(args.dir / "labels.csv")
    missing = [f for f in labels["file"] if not (args.dir / "images" / f).exists()]
    if missing:
        print(f"{len(missing)} images missing in {args.dir / 'images'}: see the README there")
        return 1

    from vision.inference import VisionPredictor
    from vision.sam_leaves import load_leaf_finder

    detector = None if args.no_detector else load_leaf_finder()
    predictor = VisionPredictor(args.model_dir, detector=detector)
    result = {
        "model_version": predictor.version,
        "detector": detector is not None,
        **evaluate(predictor, args.dir, labels, detect_leaves=detector is not None),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for i in result["images"]:
        top = " ".join(f"{k}={v:.2f}" for k, v in i["top_k"].items())
        verdict = i["outcome"] or "-"
        print(f"{i['file']}  {i['expected']:<10} -> {i['predicted']:<10} {verdict:<8} [{top}]")
    print(
        f"scored {result['n_scored']}/{result['n']}: correct {result['correct']},"
        f" abstain {result['abstain']}, wrong {result['wrong']}"
        f" (labels confirmed: {result['labels_confirmed']}/{result['n']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
