"""Generate a set of hls4ml projects (precision x per-layer reuse factor) for synthesis.

Run in WSL from the repo root (venv active):
    python src/sweep.py                      # all configs below, with accuracy evaluation
    python src/sweep.py --no-eval            # without dataset (accuracy columns left empty)

Then copy the sweep folder to Windows and run sweep/run_all.bat (see that file), and finally:
    python src/parse_reports.py /mnt/c/hls/sweep
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Each config: tag, precision, per-layer reuse factors.
# Layer sizes (multiplications per output position): conv1 56, conv2 640, fc1 5120, fc2 160.
# A layer with RF r uses about (multiplications / r) multipliers and about r cycles per output.
CONFIGS = [
    # same reuse factors as the first synthesis run (global 32, adjusted by hls4ml)
    ("p16_rfdefault", "ap_fixed<16,6>", {"conv1": 28, "conv2": 40, "fc1": 32, "fc2": 32}),
    # co-design: conv1 is the latency bottleneck but has few multiplications -> low RF;
    #            fc1 has most multiplications but runs once per beat -> high RF
    ("p16_balanced", "ap_fixed<16,6>", {"conv1": 7, "conv2": 40, "fc1": 160, "fc2": 32}),
    ("p16_fast", "ap_fixed<16,6>", {"conv1": 1, "conv2": 8, "fc1": 160, "fc2": 32}),
    ("p16_lowdsp", "ap_fixed<16,6>", {"conv1": 7, "conv2": 80, "fc1": 640, "fc2": 160}),
    # precision sweep at the balanced reuse factors
    ("p12_balanced", "ap_fixed<12,4>", {"conv1": 7, "conv2": 40, "fc1": 160, "fc2": 32}),
    ("p8_balanced", "ap_fixed<8,3>", {"conv1": 7, "conv2": 40, "fc1": 160, "fc2": 32}),
]

RUN_ALL_BAT = r"""@echo off
rem Runs Vitis HLS + Vivado synthesis for every hls4ml_prj_* folder next to this file.
rem Folders that already have vivado_power.rpt are skipped, so you can rerun after a failure.
rem Edit XILINX_ROOT if Vitis/Vivado are installed somewhere else.
setlocal enabledelayedexpansion
set XILINX_ROOT=C:\Desktop\2025.1
call "%XILINX_ROOT%\Vitis\settings64.bat"
call "%XILINX_ROOT%\Vivado\settings64.bat"

for /d %%D in ("%~dp0hls4ml_prj_*") do (
    if exist "%%D\vivado_power.rpt" (
        echo [!TIME!] %%~nxD: already done, skipping
    ) else (
        echo [!TIME!] %%~nxD: starting
        pushd "%%D"
        vitis-run --tcl build_prj.tcl --mode hls > build_windows.log 2>&1
        if exist vivado_power.rpt (echo [!TIME!] %%~nxD: done) else (echo [!TIME!] %%~nxD: FAILED, see %%D\build_windows.log)
        popd
    )
)
echo All runs finished.
pause
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ecg_cnn_cw.pt")
    p.add_argument("--out-root", default="sweep")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--only", nargs="*", help="Only generate these tags")
    p.add_argument("--add", nargs=2, action="append", default=[], metavar=("TAG", "PRECISION"),
                   help='Extra config with the balanced reuse factors, e.g. --add p10_6 "ap_fixed<10,6>"')
    args = p.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(exist_ok=True)
    convert = Path(__file__).with_name("convert_hls4ml.py")

    balanced = {"conv1": 7, "conv2": 40, "fc1": 160, "fc2": 32}
    configs = CONFIGS + [(tag, prec, balanced) for tag, prec in args.add]
    for tag, precision, rfs in configs:
        if args.only and tag not in args.only:
            continue
        print(f"\n===== {tag}: {precision} {rfs} =====", flush=True)
        cmd = [sys.executable, str(convert), "--model", args.model, "--tag", tag,
               "--out-root", str(out_root), "--precision", precision,
               "--layer-rf", *[f"{k}={v}" for k, v in rfs.items()]]
        if args.no_eval:
            cmd.append("--no-eval")
        subprocess.run(cmd, check=True)

    (out_root / "run_all.bat").write_text(RUN_ALL_BAT.replace("\n", "\r\n"))
    print(f"\nGenerated projects in {out_root}/ and {out_root}/run_all.bat")
    print("Next: copy to Windows, e.g.  cp -r sweep /mnt/c/hls/  then double-click C:\\hls\\sweep\\run_all.bat")


if __name__ == "__main__":
    main()
