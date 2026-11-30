"""Accuracy-only scan of fixed-point precisions (no synthesis), to find bit widths that work.

Usage (WSL, repo root, venv active):
    python src/precision_scan.py                  # all test beats (~10-15 s per precision)
    python src/precision_scan.py --n-test 5000    # faster

Writes results/precision_scan.csv (one row per precision) and prints a table.
"<W,I>" means W total bits, I integer bits (incl. sign). AP_SAT = clip at the max value
instead of wrapping around on overflow; AP_RND = round instead of truncate.
"""

import argparse
import csv
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

import hls4ml

from data import load_split
from model import ECGNet

PRECISIONS = [
    "ap_fixed<16,6>",
    "ap_fixed<14,6>", "ap_fixed<12,6>", "ap_fixed<10,6>", "ap_fixed<8,6>",
    "ap_fixed<12,7>", "ap_fixed<10,7>",
    "ap_fixed<12,5>", "ap_fixed<10,5>", "ap_fixed<8,5>",
    "ap_fixed<12,4>", "ap_fixed<8,3>",
    "ap_fixed<12,4,AP_RND,AP_SAT>", "ap_fixed<10,5,AP_RND,AP_SAT>",
    "ap_fixed<8,4,AP_RND,AP_SAT>", "ap_fixed<8,3,AP_RND,AP_SAT>",
]
BALANCED_RF = {"conv1": 7, "conv2": 40, "fc1": 160, "fc2": 32}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ecg_cnn_cw.pt")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--n-test", type=int, default=0)
    p.add_argument("--precisions", nargs="*", default=PRECISIONS)
    p.add_argument("--out", default="results/precision_scan.csv")
    args = p.parse_args()

    ckpt = torch.load(args.model, map_location="cpu")
    model = ECGNet(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    X, y = load_split(args.data_dir, "test")
    if args.n_test:
        X, y = X[:args.n_test], y[:args.n_test]
    with torch.no_grad():
        torch_pred = model(torch.from_numpy(X)).numpy().argmax(1)
    X_cl = np.ascontiguousarray(X.transpose(0, 2, 1))
    torch_acc = accuracy_score(y, torch_pred)

    rows, tmp_root = [], Path(tempfile.mkdtemp(prefix="precision_scan_"))
    for i, prec in enumerate(args.precisions):
        cfg = hls4ml.utils.config_from_pytorch_model(
            model, input_shape=(1, 187), granularity="name", backend="Vitis",
            default_precision=prec, default_reuse_factor=32, channels_last_conversion="internal")
        cfg["Model"]["Strategy"] = "Resource"
        for name, layer in cfg["LayerName"].items():
            layer["Strategy"] = "Resource"
            if name in BALANCED_RF:
                layer["ReuseFactor"] = BALANCED_RF[name]
        hm = hls4ml.converters.convert_from_pytorch_model(
            model, hls_config=cfg, output_dir=str(tmp_root / f"p{i}"), backend="Vitis",
            io_type="io_stream", part="xc7a100tcsg324-1")
        hm.compile()
        pred = np.asarray(hm.predict(X_cl)).reshape(len(y), -1).argmax(1)
        row = {"precision": prec,
               "accuracy": round(accuracy_score(y, pred), 4),
               "macro_f1": round(f1_score(y, pred, average="macro"), 4),
               "agreement": round(float((pred == torch_pred).mean()), 4)}
        rows.append(row)
        print(f">>> {prec:32s} acc {row['accuracy']:.4f}  macro-F1 {row['macro_f1']:.4f}  "
              f"agree {100 * row['agreement']:.2f}%", flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nPyTorch float32 accuracy: {torch_acc:.4f}  (n = {len(y)})")
    print(f"{'precision':32s} {'acc':>7s} {'F1':>7s} {'agree':>8s}")
    for r in rows:
        print(f"{r['precision']:32s} {r['accuracy']:7.4f} {r['macro_f1']:7.4f} {100 * r['agreement']:7.2f}%")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
