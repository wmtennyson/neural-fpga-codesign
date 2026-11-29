"""Train the Conv1D heartbeat classifier on MIT-BIH and evaluate it.

Usage (from the repo root, with the venv active):
    python src/train.py                       # default settings
    python src/train.py --epochs 30 --class-weights

Outputs:
    models/ecg_cnn.pt              trained weights + model config
    results/train_metrics.json     accuracy, macro-F1, per-class report, confusion matrix
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from data import CLASS_NAMES, load_split
from model import ECGNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-model", default="models/ecg_cnn.pt")
    p.add_argument("--out-metrics", default="results/train_metrics.json")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--class-weights", action="store_true",
                   help="Weight the loss by inverse sqrt class frequency (helps rare classes)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def predict(model, X, batch_size=1024):
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        logits = model(torch.from_numpy(X[i:i + batch_size]))
        preds.append(logits.argmax(dim=1).numpy())
    return np.concatenate(preds)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- data ----
    X_train_full, y_train_full = load_split(args.data_dir, "train")
    X_test, y_test = load_split(args.data_dir, "test")
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=args.val_frac,
        stratify=y_train_full, random_state=args.seed)
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES))
    print(f"train {len(y_train)}  val {len(y_val)}  test {len(y_test)}")
    print("train class counts:", dict(zip(CLASS_NAMES, counts.tolist())))

    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                        batch_size=args.batch_size, shuffle=True)

    # ---- model ----
    model = ECGNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params}")

    weight = None
    if args.class_weights:
        w = 1.0 / np.sqrt(np.maximum(counts, 1))
        weight = torch.tensor(w / w.mean(), dtype=torch.float32)
        print("class weights:", np.round(weight.numpy(), 3).tolist())
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # ---- train, keeping the epoch with the best validation macro-F1 ----
    best_f1, best_state, best_epoch = -1.0, None, -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total_loss = time.time(), 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(yb)
        sched.step()

        val_pred = predict(model, X_val)
        val_acc = accuracy_score(y_val, val_pred)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        print(f"epoch {epoch:3d}  loss {total_loss / len(y_train):.4f}  "
              f"val acc {val_acc:.4f}  val macro-F1 {val_f1:.4f}  ({time.time() - t0:.1f}s)")
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"best epoch: {best_epoch} (val macro-F1 {best_f1:.4f})")

    # ---- test ----
    test_pred = predict(model, X_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred, average="macro")
    report = classification_report(y_test, test_pred, target_names=CLASS_NAMES,
                                   digits=4, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, test_pred, labels=range(len(CLASS_NAMES)))
    print(f"\nTEST accuracy {test_acc:.4f}  macro-F1 {test_f1:.4f}")
    print(classification_report(y_test, test_pred, target_names=CLASS_NAMES,
                                digits=4, zero_division=0))
    print("confusion matrix (rows = true, cols = predicted):")
    print(cm)

    # ---- save ----
    Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config}, args.out_model)
    Path(args.out_metrics).parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "args": vars(args),
        "n_params": n_params,
        "best_epoch": best_epoch,
        "val_macro_f1": best_f1,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "per_class": report,
        "confusion_matrix": cm.tolist(),
        "torch_version": torch.__version__,
    }
    with open(args.out_metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nsaved model to {args.out_model} and metrics to {args.out_metrics}")


if __name__ == "__main__":
    main()
