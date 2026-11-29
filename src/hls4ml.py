"""Convert the trained PyTorch model with hls4ml and check its accuracy in C simulation.

This step needs only g++ (no Vitis). It writes an hls4ml/Vitis HLS project folder that
the synthesis step will use later.

Usage (from the repo root, venv active):
    python src/convert_hls4ml.py
    python src/convert_hls4ml.py --model models/ecg_cnn_cw.pt --precision "ap_fixed<12,4>" --tag p12_4
    python src/convert_hls4ml.py --model models/ecg_cnn_cw.pt --tag cw --no-eval   # no dataset needed

Outputs:
    hls4ml_prj_<tag>/                 hls4ml project (Vitis HLS sources + build scripts)
    results/hls4ml_eval_<tag>.json    PyTorch vs. hls4ml accuracy, F1, agreement
    results/runs.csv                  one row appended per run
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score

import hls4ml

from data import CLASS_NAMES, load_split
from model import ECGNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ecg_cnn.pt")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--precision", default="ap_fixed<16,6>",
                   help="Default fixed-point type for weights/activations")
    p.add_argument("--reuse-factor", type=int, default=32,
                   help="Higher = fewer multipliers (DSPs) but more clock cycles")
    p.add_argument("--strategy", default="Resource", choices=["Latency", "Resource"])
    p.add_argument("--part", default="xc7a100tcsg324-1")
    p.add_argument("--clock-ns", type=float, default=10.0, help="Target clock period (10 ns = 100 MHz)")
    p.add_argument("--tag", default="baseline", help="Name for this run (used in folder/file names)")
    p.add_argument("--n-test", type=int, default=0, help="Evaluate on first N test beats (0 = all)")
    p.add_argument("--no-eval", action="store_true",
                   help="Only build the hls4ml project from the checkpoint (no dataset needed)")
    return p.parse_args()


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "recall_per_class": dict(zip(CLASS_NAMES, recall_score(
            y_true, y_pred, average=None, labels=range(len(CLASS_NAMES)), zero_division=0).round(4).tolist())),
    }


def main():
    args = parse_args()
    out_dir = f"hls4ml_prj_{args.tag}"

    # ---- load trained PyTorch model ----
    ckpt = torch.load(args.model, map_location="cpu")
    model = ECGNet(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # ---- hls4ml config ----
    config = hls4ml.utils.config_from_pytorch_model(
        model, input_shape=(1, 187), granularity="name", backend="Vitis",
        default_precision=args.precision, default_reuse_factor=args.reuse_factor)
    config["Model"]["Strategy"] = args.strategy
    for layer in config["LayerName"].values():
        layer["Strategy"] = args.strategy
    print(json.dumps({k: config[k] for k in ("Model", "LayerName")}, indent=2, default=str))

    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, output_dir=out_dir, backend="Vitis",
        io_type="io_stream", part=args.part, clock_period=args.clock_ns)

    t0 = time.time()
    hls_model.compile()  # writes the project and builds the C-simulation library
    print(f"compiled in {time.time() - t0:.1f}s -> {out_dir}/")

    if args.no_eval:
        print("--no-eval: skipping accuracy evaluation (project is ready for synthesis)")
        return

    # ---- evaluate: PyTorch (float) vs. hls4ml (fixed point) ----
    X, y = load_split(args.data_dir, "test")
    if args.n_test:
        X, y = X[:args.n_test], y[:args.n_test]

    with torch.no_grad():
        torch_logits = model(torch.from_numpy(X)).numpy()

    # hls4ml with io_stream expects channels-last: (N, 187, 1) instead of PyTorch's (N, 1, 187)
    X_cl = np.ascontiguousarray(X.transpose(0, 2, 1))
    t0 = time.time()
    hls_logits = np.asarray(hls_model.predict(X_cl)).reshape(torch_logits.shape)
    print(f"C-simulation of {len(X)} beats took {time.time() - t0:.1f}s")

    torch_pred, hls_pred = torch_logits.argmax(1), hls_logits.argmax(1)
    result = {
        "tag": args.tag,
        "model": args.model,
        "precision": args.precision,
        "reuse_factor": args.reuse_factor,
        "strategy": args.strategy,
        "part": args.part,
        "clock_ns": args.clock_ns,
        "n_test": int(len(y)),
        "pytorch": metrics(y, torch_pred),
        "hls4ml": metrics(y, hls_pred),
        "prediction_agreement": float((torch_pred == hls_pred).mean()),
        "max_abs_logit_diff": float(np.abs(torch_logits - hls_logits).max()),
        "hls4ml_version": hls4ml.__version__,
    }

    print("\n=== PyTorch (float32) vs. hls4ml (" + args.precision + ") ===")
    print(f"accuracy   {result['pytorch']['accuracy']:.4f}  vs  {result['hls4ml']['accuracy']:.4f}")
    print(f"macro-F1   {result['pytorch']['macro_f1']:.4f}  vs  {result['hls4ml']['macro_f1']:.4f}")
    print(f"same prediction on {100 * result['prediction_agreement']:.2f}% of beats")
    print(f"max |logit difference| = {result['max_abs_logit_diff']:.4f}")
    print("per-class recall (hls4ml):", result["hls4ml"]["recall_per_class"])

    # ---- save ----
    Path("results").mkdir(exist_ok=True)
    with open(f"results/hls4ml_eval_{args.tag}.json", "w") as f:
        json.dump(result, f, indent=2)

    row = {
        "tag": args.tag, "model": args.model, "precision": args.precision,
        "reuse_factor": args.reuse_factor, "strategy": args.strategy, "part": args.part,
        "clock_ns": args.clock_ns,
        "torch_acc": round(result["pytorch"]["accuracy"], 4),
        "hls_acc": round(result["hls4ml"]["accuracy"], 4),
        "torch_macro_f1": round(result["pytorch"]["macro_f1"], 4),
        "hls_macro_f1": round(result["hls4ml"]["macro_f1"], 4),
        "agreement": round(result["prediction_agreement"], 4),
        # filled in after synthesis:
        "latency_cycles": "", "ii": "", "dsp": "", "lut": "", "ff": "", "bram": "", "power_w": "",
    }
    runs = Path("results/runs.csv")
    new_file = not runs.exists()
    with open(runs, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"\nsaved results/hls4ml_eval_{args.tag}.json and appended to results/runs.csv")


if __name__ == "__main__":
    main()