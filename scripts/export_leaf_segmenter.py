"""Export the YOLO11n-seg leaf segmenter (``.pt``) to ONNX for torch-free serving -> models/segmenter.

The weights come from the CoffeeLeaf-AI project (``deployment/leaf_segmenter.pt``): YOLO11n-seg with one class
``leaf``, trained on BRACOT (Krohling et al., Mendeley Data doi:10.17632/pmkbyjpf6k.1, CC BY 4.0). Exporting
needs ``ultralytics`` once (``pip install ultralytics``); serving needs only onnxruntime
(src/vision/detector.py).

  python scripts/export_leaf_segmenter.py --weights path/to/leaf_segmenter.pt [--out models/segmenter]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

IMAGE_SIZE = 640


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True, help="YOLO11n-seg leaf segmenter .pt")
    ap.add_argument("--out", type=Path, default=Path("models/segmenter"))
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never pip-install anything behind our back
    from ultralytics import YOLO

    args.out.mkdir(parents=True, exist_ok=True)
    pt = args.out / "leaf_segmenter.pt"
    if args.weights.resolve() != pt.resolve():
        shutil.copy2(args.weights, pt)
    onnx_path = Path(
        YOLO(str(pt)).export(format="onnx", imgsz=IMAGE_SIZE, simplify=False, dynamic=False, opset=17)
    )
    if onnx_path.resolve() != (args.out / "leaf_segmenter.onnx").resolve():
        shutil.move(onnx_path, args.out / "leaf_segmenter.onnx")
    meta = {
        "source": "CoffeeLeaf-AI deployment/leaf_segmenter.pt (YOLO11n-seg, class 'leaf')",
        "trained_on": "BRACOT, Krohling et al., Mendeley Data doi:10.17632/pmkbyjpf6k.1 (CC BY 4.0)",
        "metrics": {"val_map50_95": 0.814, "test_map50_95": 0.857, "test_recall": 0.853},
        "license_note": "weights produced with Ultralytics YOLO (AGPL-3.0)",
        "image_size": IMAGE_SIZE,
        "conf": args.conf,
    }
    (args.out / "leaf_segmenter.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {args.out}/leaf_segmenter.onnx and leaf_segmenter.json")


if __name__ == "__main__":
    main()
