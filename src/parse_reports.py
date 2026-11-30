"""Read Vitis HLS / Vivado reports from synthesized hls4ml projects into results/runs.csv.

Usage (WSL, from the repo root):
    python src/parse_reports.py /mnt/c/hls/sweep                 # every hls4ml_prj_* in that folder
    python src/parse_reports.py /mnt/c/hls/hls4ml_prj_cw         # a single project

For each project it reads:
    run_info.json                                         settings + accuracy (from convert_hls4ml.py)
    myproject_prj/solution1/syn/report/myproject_csynth.rpt   HLS latency, interval, estimated clock
    vivado_synth.rpt                                      LUT / FF / BRAM / DSP after Vivado synthesis
    vivado_timing.rpt                                     worst negative slack (WNS)
    vivado_power.rpt                                      total / dynamic / static power
and writes one row per project to results/runs.csv (the file is rewritten each time).

Energy per inference = power x latency (single beat). Power is Vivado's post-synthesis,
vectorless estimate (default switching activity): report it as an estimate.
"""

import argparse
import csv
import json
import re
from pathlib import Path


def _num(s):
    s = s.strip().replace("<", "")
    try:
        return float(s) if "." in s else int(s)
    except ValueError:
        return None


def parse_csynth(path):
    text = path.read_text(errors="ignore")
    out = {}
    m = re.search(r"\|ap_clk\s*\|\s*([\d.]+)\s*ns\|\s*([\d.]+)\s*ns\|", text)
    if m:
        out["hls_target_clock_ns"], out["hls_est_clock_ns"] = float(m.group(1)), float(m.group(2))
    lat = text.split("+ Latency:")[1] if "+ Latency:" in text else ""
    m = re.search(r"\|\s*(\d+)\|\s*(\d+)\|[^|]*\|[^|]*\|\s*(\d+)\|\s*(\d+)\|", lat)
    if m:
        out["latency_cycles_min"], out["latency_cycles_max"] = int(m.group(1)), int(m.group(2))
        out["interval_min"], out["interval_max"] = int(m.group(3)), int(m.group(4))
    util = text.split("Utilization Estimates")[1] if "Utilization Estimates" in text else ""
    m = re.search(r"\|Total\s*\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|", util)
    if m:
        out["hls_bram18k"], out["hls_dsp"], out["hls_ff"], out["hls_lut"] = map(int, m.groups())
    return out


def parse_vivado_util(path):
    out = {}
    for line in path.read_text(errors="ignore").splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 3:
            continue
        name, used = cells[1], cells[2]
        if name.startswith("Slice LUTs") and "lut" not in out:
            out["lut"] = _num(used)
        elif name == "Slice Registers":
            out["ff"] = _num(used)
        elif name == "Block RAM Tile":
            out["bram_tiles"] = _num(used)
        elif name == "DSPs":
            out["dsp"] = _num(used)
    return out


def parse_timing(path):
    lines = path.read_text(errors="ignore").splitlines()
    for i, line in enumerate(lines):
        if "WNS(ns)" in line and i + 2 < len(lines):
            vals = lines[i + 2].split()
            try:
                return {"wns_ns": float(vals[0])}
            except (ValueError, IndexError):
                return {}
    return {}


def parse_power(path):
    out = {}
    keys = {"Total On-Chip Power (W)": "power_total_w", "Dynamic (W)": "power_dynamic_w",
            "Device Static (W)": "power_static_w", "Confidence Level": "power_confidence"}
    for line in path.read_text(errors="ignore").splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) >= 3 and cells[1] in keys and keys[cells[1]] not in out:
            out[keys[cells[1]]] = cells[2] if cells[1] == "Confidence Level" else _num(cells[2])
    return out


def parse_project(prj):
    row = {"project": prj.name}
    info_file = prj / "run_info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        row.update({
            "tag": info.get("tag"), "precision": info.get("precision"),
            "channels_last": info.get("channels_last", "full"),
            **{f"rf_{k}": v for k, v in info.get("actual_layer_rf", {}).items()},
            "clock_ns": info.get("clock_ns"),
            "hls_acc": info.get("hls4ml", {}).get("accuracy"),
            "hls_macro_f1": info.get("hls4ml", {}).get("macro_f1"),
            "torch_acc": info.get("pytorch", {}).get("accuracy"),
            "agreement": info.get("prediction_agreement"),
        })
    csynth = prj / "myproject_prj" / "solution1" / "syn" / "report" / "myproject_csynth.rpt"
    for path, fn in [(csynth, parse_csynth), (prj / "vivado_synth.rpt", parse_vivado_util),
                     (prj / "vivado_timing.rpt", parse_timing), (prj / "vivado_power.rpt", parse_power)]:
        if path.exists():
            row.update(fn(path))

    clock = row.get("clock_ns") or row.get("hls_target_clock_ns") or 10.0
    if "latency_cycles_max" in row:
        row["latency_us"] = round(row["latency_cycles_max"] * clock / 1000, 3)
        row["interval_us"] = round(row["interval_max"] * clock / 1000, 3)
        if "wns_ns" in row:
            achieved = clock - min(row["wns_ns"], 0.0)  # slower clock if timing is not met
            row["fmax_mhz"] = round(1000 / achieved, 1)
            row["latency_us_at_fmax"] = round(row["latency_cycles_max"] * achieved / 1000, 3)
        if "power_total_w" in row:
            # W x us = uJ
            row["energy_uj_total"] = round(row["power_total_w"] * row["latency_us"], 3)
            row["energy_uj_dynamic"] = round(row["power_dynamic_w"] * row["latency_us"], 3)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="Project folders, or folders containing hls4ml_prj_* projects")
    p.add_argument("--out", default="results/runs.csv")
    args = p.parse_args()

    projects = []
    for path in map(Path, args.paths):
        if (path / "project.tcl").exists():
            projects.append(path)
        else:
            projects += sorted(d for d in path.glob("hls4ml_prj_*") if d.is_dir())
    if not projects:
        raise SystemExit("No hls4ml projects found.")

    rows = [parse_project(prj) for prj in projects]
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    show = ["project", "precision", "rf_conv1", "rf_conv2", "rf_fc1", "hls_acc", "dsp", "lut",
            "bram_tiles", "latency_us", "wns_ns", "power_total_w", "energy_uj_total"]
    print(" | ".join(show))
    for r in rows:
        print(" | ".join(str(r.get(k, "")) for k in show))
    print(f"\nwrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
