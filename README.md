# Neural FPGA Co-Design

Exploring hardware–software co-design for compact neural-network inference on FPGAs.

## Overview

This project investigates how neural-network structure, numerical precision, and hardware architecture influence inference resource use and energy consumption. The planned workflow connects a small neural network to an FPGA synthesis flow and compares the resulting hardware estimates with a CPU baseline.

**Status:** Project planning. Implementation, literature review, and experiments are pending.

## Objectives

- Survey FPGA accelerators, HLS flows, dataflow architectures, and systolic arrays.
- Compare approaches by reconfigurability and synthesis flow.
- Investigate the deployment gap between a PyTorch model and an FPGA implementation, including operator-support limitations.
- Select a compact workload, such as a three-layer MLP or Conv1D block.
- Evaluate a synthesis toolchain such as hls4ml or Apache TVM/VTA.
- Report DSP and LUT utilization, estimated FPGA power, and a CPU comparison with documented assumptions.

## Repository layout

| Directory | Intended contents |
| --- | --- |
| `src/` | Model and experiment implementation |
| `configs/` | Experiment configurations |
| `docs/` | Research notes and design documentation |
| `results/` | Experiment reports and analysis |
| `tests/` | Validation |

See [ROADMAP.md](ROADMAP.md) for planned milestones.
