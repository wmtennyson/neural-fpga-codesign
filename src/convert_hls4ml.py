"""Convert the trained PyTorch model with hls4ml and check its accuracy in C simulation.

This step needs only g++ (no Vitis). It writes an hls4ml/Vitis HLS project folder that is
ready to synthesize on Windows with:  vitis-run --tcl build_prj.tcl --mode hls

Usage (from the repo root, venv active):
    python src/convert_hls4ml.py --model models/ecg_cnn_cw.pt --tag cw
    python src/convert_hls4ml.py --model models/ecg_cnn_cw.pt --precision "ap_fixed<12,4>" --tag p12_4
    python src/convert_hls4ml.py --model models/ecg_cnn_cw.pt --layer-rf conv1=7 fc1=160 --tag rf_mix
    python src/convert_hls4ml.py --model models/ecg_cnn_cw.pt --tag cw --no-eval   # no dataset needed

Outputs:
    <out-root>/hls4ml_prj_<tag>/             hls4ml project, set up for synthesis + power report
    <out-root>/hls4ml_prj_<tag>/run_info.json  settings, actual per-layer reuse factors, accuracy
    results/hls4ml_eval_<tag>.json           same information, kept in the repo
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score

import hls4ml

from data import CLASS_NAMES, load_split
from model import ECGNet

# Build options for Windows synthesis: HLS synthesis + Vivado synthesis, no simulation steps.
BUILD_OPT_TCL = """array set opt {
    reset      0
    csim       0
    synth      1
    cosim      0
    validation 0
    export     0
    vsynth     1
    fifo_opt   0
}
"""

# Replaces hls4ml's default vivado_synth.tcl:
#  - out-of-context synthesis: measures the accelerator alone (no I/O pins / I/O power)
#  - clock defined right after synthesis, before optimization and power analysis
#  - reset held inactive for the power estimate (otherwise Vivado assumes it toggles)
#  - utilization, timing and power reports
VIVADO_SYNTH_TCL = """set tcldir [file dirname [info script]]
source [file join $tcldir project.tcl]

add_files ${project_name}_prj/solution1/syn/verilog
synth_design -top ${project_name} -part $part -mode out_of_context
create_clock -period $clock_period -name ap_clk [get_ports ap_clk]

foreach p [get_ports -quiet ap_rst] { set_switching_activity -static_probability 0 -signal_rate 0 $p }
foreach p [get_ports -quiet ap_rst_n] { set_switching_activity -static_probability 1 -signal_rate 0 $p }

opt_design -retarget -propconst -sweep -bram_power_opt -shift_register_opt
report_utilization -file vivado_synth.rpt
report_timing_summary -file vivado_timing.rpt
report_power -file vivado_power.rpt
"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ecg_cnn_cw.pt")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--precision", default="ap_fixed<16,6>",
                   help="Default fixed-point type for weights/activations")
    p.add_argument("--reuse-factor", type=int, default=32,
                   help="Default reuse factor. Higher = fewer multipliers (DSPs) but more clock cycles")
    p.add_argument("--layer-rf", nargs="*", default=[], metavar="LAYER=RF",
                   help="Per-layer reuse factors, e.g. conv1=7 conv2=40 fc1=160")
    p.add_argument("--strategy", default="Resource", choices=["Latency", "Resource"])
    p.add_argument("--channels-last", default="internal", choices=["internal", "full"],
                   help="internal: the FPGA receives one ECG sample per clock (16-bit stream, no input "
                        "transpose). full: hls4ml adds an input transpose and a 187-wide input bus")
    p.add_argument("--part", default="xc7a100tcsg324-1")
    p.add_argument("--clock-ns", type=float, default=10.0, help="Target clock period (10 ns = 100 MHz)")
    p.add_argument("--tag", default="cw", help="Name for this run (used in folder/file names)")
    p.add_argument("--out-root", default=".", help="Folder to put hls4ml_prj_<tag>/ in")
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
    out_dir = Path(args.out_root) / f"hls4ml_prj_{args.tag}"

    # ---- load trained PyTorch model ----
    ckpt = torch.load(args.model, map_location="cpu")
    model = ECGNet(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # ---- hls4ml config ----
    config = hls4ml.utils.config_from_pytorch_model(
        model, input_shape=(1, 187), granularity="name", backend="Vitis",
        default_precision=args.precision, default_reuse_factor=args.reuse_factor,
        channels_last_conversion=args.channels_last)
    config["Model"]["Strategy"] = args.strategy
    for layer in config["LayerName"].values():
        layer["Strategy"] = args.strategy

    requested_rf = {}
    for item in args.layer_rf:
        name, rf = item.split("=")
        if name not in config["LayerName"]:
            raise ValueError(f"Unknown layer '{name}'. Layers: {list(config['LayerName'])}")
        config["LayerName"][name]["ReuseFactor"] = int(rf)
        requested_rf[name] = int(rf)

    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, output_dir=str(out_dir), backend="Vitis",
        io_type="io_stream", part=args.part, clock_period=args.clock_ns)

    t0 = time.time()
    hls_model.compile()  # writes the project and builds the C-simulation library
    print(f"compiled in {time.time() - t0:.1f}s -> {out_dir}/")

    # Reuse factors hls4ml actually used (it silently adjusts invalid values)
    actual_rf = {}
    for layer in hls_model.get_layers():
        rf = layer.get_attr("reuse_factor")
        if rf is not None and layer.name in ("conv1", "conv2", "fc1", "fc2"):
            actual_rf[layer.name] = int(rf)
    print("reuse factors actually used:", actual_rf)

    # Set the project up for Windows synthesis + power report
    (out_dir / "build_opt.tcl").write_text(BUILD_OPT_TCL)
    (out_dir / "vivado_synth.tcl").write_text(VIVADO_SYNTH_TCL)

    info = {
        "tag": args.tag,
        "model": args.model,
        "precision": args.precision,
        "default_reuse_factor": args.reuse_factor,
        "requested_layer_rf": requested_rf,
        "actual_layer_rf": actual_rf,
        "strategy": args.strategy,
        "channels_last": args.channels_last,
        "part": args.part,
        "clock_ns": args.clock_ns,
        "hls4ml_version": hls4ml.__version__,
    }

    if not args.no_eval:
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
        info.update({
            "n_test": int(len(y)),
            "pytorch": metrics(y, torch_pred),
            "hls4ml": metrics(y, hls_pred),
            "prediction_agreement": float((torch_pred == hls_pred).mean()),
            "max_abs_logit_diff": float(np.abs(torch_logits - hls_logits).max()),
        })
        print("\n=== PyTorch (float32) vs. hls4ml (" + args.precision + ") ===")
        print(f"accuracy   {info['pytorch']['accuracy']:.4f}  vs  {info['hls4ml']['accuracy']:.4f}")
        print(f"macro-F1   {info['pytorch']['macro_f1']:.4f}  vs  {info['hls4ml']['macro_f1']:.4f}")
        print(f"same prediction on {100 * info['prediction_agreement']:.2f}% of beats")
        print(f"max |logit difference| = {info['max_abs_logit_diff']:.4f}")
        print("per-class recall (hls4ml):", info["hls4ml"]["recall_per_class"])
    else:
        print("--no-eval: skipped accuracy evaluation")

    # ---- save ----
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/hls4ml_eval_{args.tag}.json").write_text(json.dumps(info, indent=2))
    print(f"\nproject ready for synthesis: {out_dir}/")
    print(f"saved {out_dir}/run_info.json and results/hls4ml_eval_{args.tag}.json")


if __name__ == "__main__":
    main()
