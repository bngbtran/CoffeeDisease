"""Train, calibrate, evaluate and export the leaf-disease classifier.

    python -m vision.train [--config configs/vision.yaml] [--epochs N] [--out-dir DIR]
                           [--leaf-mask P] [--multilabel]

``--leaf-mask P`` (``train.leaf_mask``): whole leaves on paper are shown cut out of their background (flat
``FILL_RGB``, cache built by ``python -m vision.leaf_masks``) with probability P in training, and always in
val/test, which is how the leaf segmenter presents a leaf at serving time.
``--multilabel`` (``train.multilabel``): one sigmoid per class trained on ``labels_all`` (a leaf can carry two
diseases), instead of a softmax over ``label``.

Outputs (``--out-dir``, else ``serving.model_dir`` = ``models/vision/``; a ``--limit`` smoke test
writes to ``models/smoke/`` so it never replaces the model committed in git):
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
from vision.background import WHOLE_LEAF_VARIANTS, BackgroundSwap
from vision.config import IMAGENET_MEAN, IMAGENET_STD, load_config
from vision.leaf_masks import load_index
from vision.model import CamClassifier, build_model, set_backbone_trainable


class LeafDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        root: Path,
        labels: list[str],
        transform: T.Compose,
        swap: BackgroundSwap | None = None,
        swap_p: float = 0.0,
        masked: dict[str, Path] | None = None,
        mask_p: float = 0.0,
    ) -> None:
        self.rel = list(frame["path"])
        self.paths = [root / p for p in self.rel]
        self.targets = [labels.index(lbl) for lbl in frame["label"]]
        labels_all = frame["labels_all"] if "labels_all" in frame else frame["label"]
        self.multi = M.multi_hot(list(labels_all), labels)
        # cut-out copy of the leaf on a flat background (vision/leaf_masks.py), used with probability mask_p
        self.masked = [(masked or {}).get(p) for p in self.rel]
        self.mask_p = mask_p
        self.transform = transform
        # whole leaves on paper may be moved into a garden-like scene (src/vision/background.py)
        self.swap, self.swap_p = swap, swap_p
        variant = frame["variant"] if "variant" in frame else pd.Series("", index=frame.index)
        self.whole_leaf = variant.isin(WHOLE_LEAF_VARIANTS).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        # torch's RNG is seeded per DataLoader worker and epoch; numpy's is not
        rng = np.random.default_rng(int(torch.randint(0, 2**62, ()).item()))
        use_mask = self.masked[i] is not None and (self.mask_p >= 1 or rng.random() < self.mask_p)
        with Image.open(self.masked[i] if use_mask else self.paths[i]) as im:
            img = im.convert("RGB")
        if not use_mask and self.swap is not None and self.whole_leaf[i] and rng.random() < self.swap_p:
            img = self.swap(img, self.rel[i], rng)
        return self.transform(img), self.targets[i], torch.from_numpy(self.multi[i])


class SmoothBCE(nn.Module):
    """BCE-with-logits on multi-hot targets pulled towards 0.5 by ``smoothing`` (as label smoothing does)."""

    def __init__(self, pos_weight: torch.Tensor, smoothing: float = 0.0) -> None:
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.loss(logits, targets * (1 - self.smoothing) + self.smoothing / 2)


def pos_weights(multi: np.ndarray, cap: float = 4.0) -> torch.Tensor:
    """sqrt(negatives / positives) per class, capped: rare classes count more without exploding."""
    pos = multi.sum(axis=0)
    w = np.sqrt((len(multi) - pos) / np.maximum(pos, 1))
    return torch.tensor(np.clip(w, 1.0, cap), dtype=torch.float32)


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


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


@torch.no_grad()
def predict_logits(
    model: CamClassifier, loader: DataLoader, device: torch.device | None = None
) -> tuple[np.ndarray, np.ndarray]:
    device = device or torch.device("cpu")
    model.eval()
    out, ys = [], []
    for x, y, *_ in loader:
        logits, _ = model(x.to(device, non_blocking=True))
        out.append(logits.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(out), np.concatenate(ys)


def cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    """Plain cross-entropy (no label smoothing, no class weights): comparable across epochs and splits."""
    return float(nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y).long()))


def class_weights(targets: list[int], n: int) -> torch.Tensor:
    counts = np.bincount(targets, minlength=n).astype(float)
    w = counts.sum() / (n * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def train_one_epoch(  # noqa: PLR0913
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any = None,
    device: torch.device | None = None,
    multilabel: bool = False,
) -> float:
    device = device or torch.device("cpu")
    model.train()
    total, n = 0.0, 0
    for x, y, multi in loader:
        target = multi if multilabel else y
        x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, target)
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
    logits: np.ndarray,
    y: np.ndarray,
    frame: pd.DataFrame,
    labels: list[str],
    temperature: float,
    head: str = "softmax",
) -> dict[str, Any]:
    probs = M.probabilities(logits, temperature, head)
    pred = probs.argmax(axis=1)
    report = M.classification_report(y, pred, labels)
    report["ece"] = M.expected_calibration_error(probs, y)
    labels_all = frame["labels_all"] if "labels_all" in frame else frame["label"]
    report["multilabel"] = M.multilabel_report(probs, M.multi_hot(list(labels_all), labels), labels)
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


SMOKE_DIR = Path("models/smoke")  # gitignored, unlike models/vision*/


def output_dir(cfg: dict[str, Any], out_dir: Path | None, limit: int | None) -> Path:
    """Where to write the model: explicit ``--out-dir``, else the smoke dir for ``--limit``, else serving."""
    if out_dir is not None:
        return out_dir
    return SMOKE_DIR if limit else Path(cfg["serving"]["model_dir"])


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description="Train the coffee leaf classifier")
    parser.add_argument("--config", type=Path, default=Path("configs/vision.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="use only N images per split (smoke test)")
    parser.add_argument("--device", default="auto", help="auto (cuda if available) | cpu | cuda")
    parser.add_argument(
        "--out-dir", type=Path, default=None, help=f"default: serving.model_dir, or {SMOKE_DIR} with --limit"
    )
    parser.add_argument("--leaf-mask", type=float, default=None, help="override train.leaf_mask (0..1)")
    parser.add_argument("--multilabel", action="store_true", help="override train.multilabel = true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    tc, labels, size = cfg["train"], cfg["labels"], cfg["image_size"]
    if args.leaf_mask is not None:
        tc["leaf_mask"] = args.leaf_mask
    if args.multilabel:
        tc["multilabel"] = True
    mask_p, multilabel = float(tc.get("leaf_mask", 0.0)), bool(tc.get("multilabel", False))
    head = "multilabel" if multilabel else "softmax"
    masked = load_index() if mask_p > 0 else {}
    if mask_p > 0 and not masked:
        print("train.leaf_mask > 0 but no cache: run  python -m vision.leaf_masks", file=sys.stderr)
        return 2
    epochs = args.epochs or tc["epochs"]
    seed_everything(tc["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = pick_device(args.device)
    print(f"device: {device}", flush=True)

    root = Path(cfg["data"]["root"])
    meta = pd.read_csv(cfg["data"]["metadata"])
    frames = {s: meta[meta.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if args.limit:
        frames = {
            s: f.sample(min(args.limit, len(f)), random_state=0).reset_index(drop=True)
            for s, f in frames.items()
        }
    t_train, t_eval = build_transforms(size, tc["color_jitter"])
    swap_p = float(tc.get("background_swap", 0.0))
    swap = None
    if swap_p > 0:
        tr = frames["train"]
        clutter = tr.loc[
            (tr["label"] == "healthy") & tr["variant"].isin(WHOLE_LEAF_VARIANTS), "path"
        ].tolist()
        swap = BackgroundSwap(root, clutter)
    # val/test (and train_eval) show whole leaves cut out, as the leaf segmenter serves them
    eval_p = 1.0 if mask_p > 0 else 0.0
    ds = {
        s: LeafDataset(f, root, labels, t_train, swap, swap_p, masked, mask_p)
        if s == "train"
        else LeafDataset(f, root, labels, t_eval, masked=masked, mask_p=eval_p)
        for s, f in frames.items()
    }
    # the train images again, without augmentation: train-vs-val/test gap of the final model (overfitting)
    ds["train_eval"] = LeafDataset(frames["train"], root, labels, t_eval, masked=masked, mask_p=eval_p)
    if mask_p > 0:  # the photos as they are (no cut-out): what a client without the segmenter sends
        ds["test_unmasked"] = LeafDataset(frames["test"], root, labels, t_eval)
    loaders = {
        s: DataLoader(
            d,
            batch_size=tc["batch_size"],
            shuffle=(s == "train"),
            num_workers=tc["num_workers"],
            persistent_workers=tc["num_workers"] > 0 and s != "train_eval",
            pin_memory=device.type == "cuda",
        )
        for s, d in ds.items()
    }

    model = build_model(cfg["model"]["arch"], len(labels), cfg["model"]["pretrained"]).to(device)
    if multilabel:
        criterion: nn.Module = SmoothBCE(pos_weights(ds["train"].multi).to(device), tc["label_smoothing"])
    else:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights(ds["train"].targets, len(labels)).to(device),
            label_smoothing=tc["label_smoothing"],
        )

    import mlflow

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    out_dir = output_dir(cfg, args.out_dir, args.limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"output: {out_dir}", flush=True)

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "arch": cfg["model"]["arch"],
                "epochs": epochs,
                "image_size": size,
                **tc,
                "device": device.type,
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
            loss = train_one_epoch(model, loaders["train"], criterion, opt, sched, device, multilabel)
            vl, vy = predict_logits(model, loaders["val"], device)
            vr = M.classification_report(vy, vl.argmax(1), labels)
            val_loss = cross_entropy(vl, vy)
            dt = time.time() - t0
            print(
                f"epoch {epoch}/{epochs} loss={loss:.4f} val_loss={val_loss:.4f} "
                f"val_acc={vr['accuracy']:.4f} "
                f"val_macro_f1={vr['macro_f1']:.4f} ({dt:.0f}s)",
                flush=True,
            )
            mlflow.log_metrics(
                {
                    "train_loss": loss,
                    "val_loss": val_loss,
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

        model.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True, map_location=device))
        vl, vy = predict_logits(model, loaders["val"], device)
        if multilabel:
            temperature = M.fit_temperature_sigmoid(vl, ds["val"].multi)
        else:
            temperature = M.fit_temperature(vl, vy)
        ood_scores = M.ood_score(vl, temperature, head)
        ood_threshold = float(np.quantile(ood_scores, cfg["serving"]["ood_quantile"]))
        tl, ty = predict_logits(model, loaders["test"], device)
        rl, ry = predict_logits(model, loaders["train_eval"], device)
        val_report = evaluate_split(vl, vy, frames["val"], labels, temperature, head)
        test_report = evaluate_split(tl, ty, frames["test"], labels, temperature, head)
        test_report["ece_uncalibrated"] = M.expected_calibration_error(M.probabilities(tl, 1.0, head), ty)
        train_report = evaluate_split(rl, ry, frames["train"], labels, temperature, head)
        if "test_unmasked" in loaders:
            ul, uy = predict_logits(model, loaders["test_unmasked"], device)
            test_report["unmasked"] = evaluate_split(ul, uy, frames["test"], labels, temperature, head)
        for report, (lg, yy) in ((train_report, (rl, ry)), (val_report, (vl, vy)), (test_report, (tl, ty))):
            report["loss"] = cross_entropy(lg, yy)

        version = f"{cfg['model']['arch']}-{datetime.now():%Y%m%d}-{run.info.run_id[:8]}"
        export_onnx(model.cpu(), out_dir / "model.onnx", size)
        meta_out = {
            "model_version": version,
            "arch": cfg["model"]["arch"],
            "labels": labels,
            "image_size": size,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "head": head,
            "leaf_mask": mask_p,
            "temperature": temperature,
            "ood_energy_threshold": ood_threshold,
            "confidence_threshold": cfg["serving"]["confidence_threshold"],
            "best_epoch": best_epoch,
            "mlflow_run_id": run.info.run_id,
            "train": train_report,
            "val": val_report,
            "test": test_report,
        }
        (out_dir / "model_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        mlflow.log_metrics(
            {
                "train_eval_accuracy": train_report["accuracy"],
                "train_eval_macro_f1": train_report["macro_f1"],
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
                    "train_eval_accuracy": train_report["accuracy"],
                    "val_accuracy": val_report["accuracy"],
                    "test_accuracy": test_report["accuracy"],
                    "loss_train_val_test": [train_report["loss"], val_report["loss"], test_report["loss"]],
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
