# Neural FPGA Co-Design

**From a PyTorch model to a specialized FPGA inference datapath.**

Neural FPGA Co-Design investigates how model structure, numerical precision, and hardware parallelism affect the cost of neural-network inference. The project develops a reproducible path from a compact neural network to HLS-generated hardware, then evaluates numerical fidelity, latency, resource use, and energy against a CPU implementation of the same network.

General-purpose processors offer flexibility, while specialized hardware can reduce the overhead of data movement, instruction execution, and unnecessary numerical precision. This project tests where those benefits appear in practice and documents the engineering work needed to get from a model to hardware.

**Status:** Initial implementation and experiment framework. FPGA synthesis, RTL co-simulation, and power characterization are pending. Performance and efficiency improvements are research questions, not established results.

## Research questions

- How much accuracy is retained as weights and activations move from floating point to fixed point?
- How does arithmetic reuse trade DSP and LUT utilization against latency and initiation interval?
- Which steps and unsupported operations prevent straightforward PyTorch-to-FPGA deployment?
- Under a stated measurement boundary, how does estimated FPGA energy per inference compare with CPU energy?

## Initial experiment

| Component | Baseline |
| --- | --- |
| Workload | Three linear layers: **64 → 32 → 16 → 10**, with ReLU after the first two |
| Dataset | Handwritten digits bundled with scikit-learn; inputs normalized to [0, 1] |
| Split | Stratified train / validation / test, approximately 60% / 20% / 20% |
| Software reference | PyTorch FP32, CPU, one thread, batch size 1 |
| Hardware flow | PyTorch → hls4ml → Vitis HLS → optional Vivado implementation |
| Initial device | Zynq-7020, `xc7z020clg400-1`; configurable synthesis target |
| Initial arithmetic | `ap_fixed<16,6>`, reuse factor 1, `Latency` strategy |
| Clock target | 10 ns / 100 MHz; achieved timing must be checked |
| Model size | 2,778 parameters; 2,720 MACs per sample, excluding bias and ReLU |

The final layer produces logits. Classification uses argmax outside the accelerator, so the baseline does not need a hardware softmax. A Conv1D workload is a planned extension.

```mermaid
flowchart TD
    A["Train PyTorch MLP"] --> B["Checkpoint and shared test vectors"]
    B --> C["CPU inference benchmark"]
    B --> D["hls4ml fixed-point conversion"]
    D --> E["C++ numerical simulation"]
    E --> F["HLS synthesis: resources and cycles"]
    F --> G["RTL validation and power estimation"]
    C --> H["Accuracy, latency, area, and energy analysis"]
    G --> H
```

## Quick start

Use Python 3.10 or newer. Linux is the initial target environment; Windows users can run the Python workflow in WSL2. Vendor tools are installed separately.

```bash
git clone https://github.com/wmtennyson/neural-fpga-codesign.git
cd neural-fpga-codesign
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

neural-fpga train
neural-fpga benchmark --batch-size 1 --threads 1 --out artifacts/cpu-b1.json
neural-fpga benchmark --batch-size 64 --threads 1 --out artifacts/cpu-b64.json
```

Training writes the checkpoint, evaluation inputs, split indices, predictions, and metadata to `artifacts/digits/`. No external dataset download is required. Use a new `--out` directory for another training run; training and conversion refuse to overwrite an existing experiment directory.

### Generate and simulate the HLS design

```bash
python -m pip install -e '.[hls]'
neural-fpga convert --simulate --out artifacts/hls-f16-r1
```

This compiles the generated C++ model with a host C++ compiler and compares its outputs with PyTorch on the validation split. It reports output error, prediction agreement, and classification accuracy. **Host simulation time is not FPGA latency.** Numerical simulation does not produce FPGA resource or power measurements.

### Run FPGA synthesis

Install Vitis HLS and source its environment settings before running:

```bash
neural-fpga convert --simulate --synthesize --out artifacts/hls-f16-r1-synth
```

[hls4ml documents Vitis HLS 2023.1+](https://fastmachinelearning.org/hls4ml/intro/setup.html) as a synthesis prerequisite. Vitis HLS 2024.1 is the initial version to evaluate for this project; it has not yet been validated here. Check the [backend compatibility notes](https://fastmachinelearning.org/hls4ml/backend/vitis.html) before selecting a version: documented issues include dense `io_parallel` designs with the `Resource` strategy in Vitis HLS 2025.1. Vitis HLS and Vitis AI serve different roles in the toolchain.

To explore another configuration while retaining the same trained weights:

```bash
neural-fpga convert --simulate --precision 'ap_fixed<12,5>' \
  --reuse-factor 4 --strategy Resource --out artifacts/hls-f12-r4
```

Each conversion writes `experiment.json`, including configuration, checkpoint hashes, package versions, and available simulation/synthesis results. Save a dependency snapshot alongside each experiment:

```bash
python -m pip freeze > artifacts/python-environment.txt
```

## What is included

| Path | Purpose |
| --- | --- |
| [`src/neural_fpga/`](src/neural_fpga/) | MLP, training, CPU benchmark, HLS conversion, report parser |
| [`configs/mlp.json`](configs/mlp.json) | Model, training, FPGA part, precision, and scheduling settings |
| [`docs/literature-review.md`](docs/literature-review.md) | Architecture and toolchain taxonomy with primary references |
| [`docs/deployment-gap.md`](docs/deployment-gap.md) | Operator, quantization, integration, and tool compatibility barriers |
| [`docs/experiments.md`](docs/experiments.md) | Experiment matrix, validation rules, and power methodology |
| [`ROADMAP.md`](ROADMAP.md) | Implementation milestones and evidence needed to close them |
| [`results/`](results/) | Result format and publication guidance |
| [`tests/`](tests/) | Checks for synthesis-report extraction and unknown values |

## Measurement boundaries

CPU measurements include the PyTorch model call and Python dispatch; preprocessing and loading are excluded. FPGA cycle counts initially describe the synthesized compute core. Host transfers, DMA, external memory, and board-level integration need separate characterization.

FP32 CPU and fixed-point FPGA runs share the graph, weights before quantization, and inputs, but have different arithmetic. Numerical error and accuracy accompany every hardware comparison. DSP/LUT counts come from synthesis reports; FPGA power requires a separate estimate or measurement with stated assumptions. CPU TDP is not a measurement of inference power.

See the [experiment protocol](docs/experiments.md) for latency, throughput, power, and energy definitions. Unavailable values remain `null`; this repository contains no claimed FPGA performance results yet.

## Development

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

Generated model weights and vendor build products live under the ignored `artifacts/` directory. Commit compact summaries and the evidence needed to reproduce them under `results/` once the experiments have been reviewed.

The GitHub Actions workflow exercises training, CPU timing, and generated C++ execution on a CPU runner. Vendor FPGA synthesis and power analysis require a separate tool-equipped environment. Consult the workflow run before treating the software path as validated.
