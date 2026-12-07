"""Train, calibrate, evaluate and export the leaf-disease classifier.

    python -m vision.train [--config configs/vision.yaml] [--epochs N]

Outputs (``serving.model_dir``, default ``models/vision/``):
    model.pt          best checkpoint (state_dict)
    model.onnx        exported network, outputs ``logits`` and ``features`` (for CAM)
    model_meta.json   version, labels, temperature, thresholds, metrics
Metrics, params and artifacts are also logged to MLflow (``mlflow.tracking_uri``).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from vision import metrics as M
from vision.config import IMAGENET_MEAN, IMAGENET_STD, load_config
from vision.model import CamClassifier, build_model, set_backbone_trainable


class LeafDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, root: Path, labels: list[str], transform: T.Compose) -> None:
        self.paths = [root / p for p in frame["path"]]
        self.targets = [labels.index(lbl) for lbl in frame["label"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB")), self.targets[i]


def build_transforms(size: int, jitter: float) -> tuple[T.Compose, T.Compose]:
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train = T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(jitter, jitter, jitter, 0.05),
            T.ToTensor(),
            norm,
        ]
    )
    evaluation = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    return train, evaluation


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_logits(model: CamClassifier, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, ys = [], []
    for x, y in loader:
        logits, _ = model(x)
        out.append(logits.numpy())
        ys.append(y.numpy())
    return np.concatenate(out), np.concatenate(ys)


def class_weights(targets: list[int], n: int) -> torch.Tensor:
    counts = np.bincount(targets, minlength=n).astype(float)
    w = counts.sum() / (n * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer, scheduler=None) -> float:  # noqa: ANN001
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def export_onnx(model: CamClassifier, path: Path, size: int) -> None:
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["logits", "features"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def evaluate_split(
    logits: np.ndarray, y: np.ndarray, frame: pd.DataFrame, labels: list[str], temperature: float
) -> dict[str, Any]:
    probs = M.softmax(logits, temperature)
    pred = probs.argmax(axis=1)
    report = M.classification_report(y, pred, labels)
    report["ece"] = M.expected_calibration_error(probs, y)
    report["by_source"] = {}
    for source in sorted(frame["source"].unique()):
        m = (frame["source"] == source).to_numpy()
        r = M.classification_report(y[m], pred[m], labels)
        report["by_source"][source] = {
            "n": int(m.sum()),
            "accuracy": r["accuracy"],
            "macro_f1": r["macro_f1"],
        }
    return report


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description="Train the coffee leaf classifier")
    parser.add_argument("--config", type=Path, default=Path("configs/vision.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="use only N images per split (smoke test)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    tc, labels, size = cfg["train"], cfg["labels"], cfg["image_size"]
    epochs = args.epochs or tc["epochs"]
    seed_everything(tc["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))

    root = Path(cfg["data"]["root"])
    meta = pd.read_csv(cfg["data"]["metadata"])
    frames = {s: meta[meta.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if args.limit:
        frames = {
            s: f.sample(min(args.limit, len(f)), random_state=0).reset_index(drop=True)
            for s, f in frames.items()
        }
    t_train, t_eval = build_transforms(size, tc["color_jitter"])
    ds = {s: LeafDataset(f, root, labels, t_train if s == "train" else t_eval) for s, f in frames.items()}
    loaders = {
        s: DataLoader(
            d,
            batch_size=tc["batch_size"],
            shuffle=(s == "train"),
            num_workers=tc["num_workers"],
            persistent_workers=tc["num_workers"] > 0,
        )
        for s, d in ds.items()
    }

    model = build_model(cfg["model"]["arch"], len(labels), cfg["model"]["pretrained"])
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(ds["train"].targets, len(labels)), label_smoothing=tc["label_smoothing"]
    )

    import mlflow

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    out_dir = Path(cfg["serving"]["model_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "arch": cfg["model"]["arch"],
                "epochs": epochs,
                "image_size": size,
                **tc,
                "n_train": len(ds["train"]),
                "n_val": len(ds["val"]),
                "n_test": len(ds["test"]),
            }
        )
        best_f1, best_epoch, bad = -1.0, -1, 0
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            if epoch == 1:
                set_backbone_trainable(model, False)
                opt = torch.optim.AdamW(
                    model.fc.parameters(), lr=tc["lr_head"], weight_decay=tc["weight_decay"]
                )
                sched = None
            elif epoch == 2:
                set_backbone_trainable(model, True)
                opt = torch.optim.AdamW(
                    model.parameters(), lr=tc["lr_finetune"], weight_decay=tc["weight_decay"]
                )
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=max(1, (epochs - 1) * len(loaders["train"]))
                )
            loss = train_one_epoch(model, loaders["train"], criterion, opt, sched)
            vl, vy = predict_logits(model, loaders["val"])
            vr = M.classification_report(vy, vl.argmax(1), labels)
            dt = time.time() - t0
            print(
                f"epoch {epoch}/{epochs} loss={loss:.4f} val_acc={vr['accuracy']:.4f} "
                f"val_macro_f1={vr['macro_f1']:.4f} ({dt:.0f}s)",
                flush=True,
            )
            mlflow.log_metrics(
                {
                    "train_loss": loss,
                    "val_accuracy": vr["accuracy"],
                    "val_macro_f1": vr["macro_f1"],
                    "epoch_seconds": dt,
                },
                step=epoch,
            )
            if vr["macro_f1"] > best_f1:
                best_f1, best_epoch, bad = vr["macro_f1"], epoch, 0
                torch.save(model.state_dict(), out_dir / "model.pt")
            else:
                bad += 1
                if bad >= tc["patience"]:
                    print(f"early stopping at epoch {epoch}", flush=True)
                    break

        model.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True))
        vl, vy = predict_logits(model, loaders["val"])
        temperature = M.fit_temperature(vl, vy)
        ood_threshold = float(np.quantile(M.energy(vl, temperature), cfg["serving"]["ood_quantile"]))
        tl, ty = predict_logits(model, loaders["test"])
        val_report = evaluate_split(vl, vy, frames["val"], labels, temperature)
        test_report = evaluate_split(tl, ty, frames["test"], labels, temperature)
        test_report["ece_uncalibrated"] = M.expected_calibration_error(M.softmax(tl, 1.0), ty)

        version = f"{cfg['model']['arch']}-{datetime.now():%Y%m%d}-{run.info.run_id[:8]}"
        export_onnx(model, out_dir / "model.onnx", size)
        meta_out = {
            "model_version": version,
            "arch": cfg["model"]["arch"],
            "labels": labels,
            "image_size": size,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "temperature": temperature,
            "ood_energy_threshold": ood_threshold,
            "confidence_threshold": cfg["serving"]["confidence_threshold"],
            "best_epoch": best_epoch,
            "mlflow_run_id": run.info.run_id,
            "val": val_report,
            "test": test_report,
        }
        (out_dir / "model_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        mlflow.log_metrics(
            {
                "test_accuracy": test_report["accuracy"],
                "test_macro_f1": test_report["macro_f1"],
                "test_ece": test_report["ece"],
                "temperature": temperature,
                "best_epoch": best_epoch,
                **{f"test_macro_f1_{s}": r["macro_f1"] for s, r in test_report["by_source"].items()},
            }
        )
        mlflow.log_artifact(str(out_dir / "model_meta.json"))
        mlflow.log_artifact(str(out_dir / "model.onnx"))
        mlflow.set_tag("model_version", version)
        print(
            json.dumps(
                {
                    "version": version,
                    "temperature": temperature,
                    "test_accuracy": test_report["accuracy"],
                    "test_macro_f1": test_report["macro_f1"],
                    "test_ece": test_report["ece"],
                    "by_source": test_report["by_source"],
                },
                indent=2,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
