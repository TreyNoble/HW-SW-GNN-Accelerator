# FPGA-Based GNN Accelerator

This project investigates the acceleration of Graph Neural Network
(GNN) message-passing operations using FPGA hardware and high-level
synthesis (HLS). The primary objective is to evaluate the trade-off
between computational parallelism, execution latency, and FPGA
resource utilization.

Two primary operations are investigated:

- Neighbor feature aggregation using a compressed sparse row (CSR)
  graph representation.
- A complete message-passing pipeline consisting of aggregation,
  a dense matrix transformation, bias addition, and ReLU activation.

The accelerator is evaluated using synthetic graph inputs and a
128-target-node subset of the Cora-ML dataset.

## Hardware and Software

| Component | Specification |
|---|---|
| FPGA Board | RealDigital Boolean Board |
| FPGA | Xilinx Spartan-7 XC7S50-CSGA324-1 |
| Vitis HLS | 2026.1 |
| Vivado | 2025.2 |
| Aggregation Clock | 100 MHz |
| Full Pipeline Clock | Approximately 90 MHz |
| Feature Dimension | 16 |
| Hardware Arithmetic | Signed 32-bit integers |

## Repository Structure

```text
src/
    aggregation/
        gnn_aggregate.cpp
        gnn_aggregate.h
    matrix/
        gnn_aggregate.cpp
        gnn_aggregate.h
    cora/
        gnn_aggregate.cpp
        gnn_aggregate.h

baseline/
    aggregation.py
    matrix.py
    cora128.py

preprocessing/
    prepare_cora128.py

requirements.txt
README.md
```

## Python Environment Setup

Install the required Python dependencies from the repository root:

```bash
pip install -r requirements.txt
```

The software baselines use single-threaded CPU execution in PyTorch.

## Running the Synthetic CPU Baselines

Run the aggregation-only benchmark:

```bash
python baseline/aggregation.py
```

Run the complete message-passing benchmark:

```bash
python baseline/matrix.py
```

Both benchmarks perform 1,000 warm-up iterations followed by
10,000 timed iterations. Average execution latency, throughput,
and computed outputs are reported.

## Cora-ML Dataset Preparation

Generate the Cora-ML evaluation dataset:

```bash
python preprocessing/prepare_cora128.py
```

The preprocessing script performs the following operations:

1. Downloads and loads the Cora-ML dataset.
2. Reduces node features to 16 dimensions using truncated SVD.
3. Scales features by 100 and converts them to signed integers.
4. Selects 128 target nodes using a fixed random seed of 20261127.
5. Constructs a compact CSR representation of the target nodes
   and their neighbors.
6. Computes reference outputs using an identity weight matrix,
   zero bias, and ReLU activation.
7. Exports NumPy arrays, text files, a C header, and Vivado
   memory initialization files.

The original processed dataset contains:

| Parameter | Value |
|---|---:|
| Target Nodes | 128 |
| Required Feature Nodes | 538 |
| Neighbor Entries | 514 |
| Feature Dimension | 16 |

Generated files are stored in `cora128_data/`.

The generated dimensions should be checked against the constants
in `src/cora/gnn_aggregate.h` before synthesis.

## Running the Cora-128 CPU Baseline

After preprocessing, run:

```bash
python baseline/cora128.py
```

This benchmark performs 100 warm-up iterations and 1,000 timed
iterations, each processing all 128 target nodes.

The script verifies its results against the precomputed reference
outputs and reports batch latency, per-node latency, and throughput.

All Python commands should be executed from the repository root.

## HLS Synthesis

To synthesize an accelerator configuration:

1. Create a Vitis HLS project or HLS component.
2. Add the C++ source and corresponding header from the desired
   implementation directory.
3. Set `gnn_aggregate` as the top-level function.
4. Select the FPGA part `xc7s50csga324-1`.
5. Configure the target clock period:
   - Aggregation: 10 ns.
   - Matrix and Cora-128: 11.111 ns.
6. Configure the desired parallelism factor.
7. Run C synthesis.
8. Inspect the generated latency and resource utilization reports.
9. Export the generated RTL for implementation in Vivado.

Each implementation should be synthesized separately.

## Configuring Hardware Parallelism

### Aggregation Partitioning

The aggregation implementation distributes feature accesses
across multiple memory banks using cyclic array partitioning.

The evaluated parallelism factors are:

- 1 (baseline)
- 2
- 4
- 8

To change the parallelism factor, modify both the constant:

```cpp
#define PARALLEL_FACTOR 8
```

and the corresponding array partition directive:

```cpp
#pragma HLS ARRAY_PARTITION variable=features cyclic factor=8 dim=2
```

The lane loop is fully unrolled, with its iteration count
determined by `PARALLEL_FACTOR`.

For the factor-1 configuration, set `PARALLEL_FACTOR` to 1
and remove the cyclic array partition directive.

### Matrix Partitioning

The complete message-passing implementation partitions the
weight matrix along its input feature dimension.

The evaluated parallelism factors are:

- 1 (baseline)
- 2
- 4
- 8
- 16

Modify the parallelism constant and the weight partition directive:

```cpp
#define PARALLEL_FACTOR 8
```

```cpp
#pragma HLS ARRAY_PARTITION variable=weights cyclic factor=8 dim=2
```

For the factor-1 configuration, remove the cyclic weight
partition directive and set `PARALLEL_FACTOR` to 1.

The chunk count and lane indexing adjust automatically.

### Cora-128 Implementation

The Cora-128 implementation uses a fixed matrix partitioning
factor of 8. This configuration was selected because increasing
the factor to 16 did not provide additional latency improvement
in the original synthetic experiments.

## Experimental Results

The following cycle counts were measured during the original
hardware experiments.

### Aggregation-Only Accelerator

| Partition Factor | Latency (Cycles) |
|---|---:|
| 1 | 17 |
| 2 | 16 |
| 4 | 12 |
| 8 | 12 |

### Complete Message-Passing Accelerator

| Partition Factor | Latency (Cycles) | Speedup |
|---|---:|---:|
| 1 | 186 | 1.00x |
| 2 | 89 | 2.09x |
| 4 | 58 | 3.21x |
| 8 | 43 | 4.33x |
| 16 | 43 | 4.33x |

### Cora-128 Accelerator

The factor-8 implementation processed all 128 target nodes
in 9,489 clock cycles, corresponding to approximately 105.4
microseconds at 90 MHz.

All 2,048 output values matched the software reference during
the original FPGA verification.

## Reproducibility

This repository contains the HLS implementations, dataset
preprocessing script, and PyTorch baselines used to reproduce
the computational methodology of the project.

The synthetic aggregation and matrix HLS sources were
reconstructed from the original implementation methodology.
Their exact synthesis latency and resource utilization have
not been independently reverified.

Generated Verilog files are omitted because they can be
regenerated through Vitis HLS. The original board-level
verification wrapper and HLS testbenches are not included.

Python dependency versions are not pinned. Execution times
and synthesis results may vary depending on software versions,
hardware, and synthesis configuration.

## Author

Joseph Noble

Florida Polytechnic University

Hardware/Software Co-Design
