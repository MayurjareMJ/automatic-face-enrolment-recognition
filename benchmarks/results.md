# Performance Benchmark Report

## Hardware Specifications

| Component | Specification |
|---|---|
| CPU | 13th Gen Intel Core i5-13450HX |
| Logical CPU threads | 16 |
| RAM | 15 GiB usable, approximately 16 GB nominal |
| GPU | NVIDIA GeForce RTX 3050 |
| GPU memory | 6 GB |
| NVIDIA driver | 580.196.07 |
| Operating system | Linux x86_64 |
| Python | 3.10.12 |
| Actual inference device | CPU |

## Video Performance Results

| Video sequence | Frames | Source FPS | Processing FPS | Duration (seconds) |
|---|---:|---:|---:|---:|
| P1E_S1_C1 | 2292 | 30 | 6.523 | 351.376 |
| P1L_S1_C1 | 3558 | 30 | 5.934 | 599.613 |
| P2E_S5_C1 | 806 | 30 | 1.762 | 457.395 |
| P1L_S1_C3 | 3558 | 30 | 13.096 | 271.689 |

## Original Three-Sequence Benchmark

| Metric | Result |
|---|---|
| Total frames processed | 6656 |
| Total duration | 1408.384 seconds |
| Aggregate processing FPS | 4.726 |
| Average processing latency | 211.6 ms/frame |

## Additional Cross-View Experiment

The P1L_S1_C3 sequence achieved 13.096 FPS during an additional experiment.

This result is reported separately because it was obtained during a subsequent run with an existing identity database.

## GPU Execution Limitation

CUDA initialization was unsuccessful because the required libcublasLt.so.12 runtime library was unavailable.

The application continued using CPUExecutionProvider.

Although the generated performance.json metadata reports CUDA as the selected device, the execution logs confirm that CPU inference was actually used.

All recorded measurements in this report represent CPU execution.

## Benchmark Limitations

- No successful GPU benchmark was recorded.
- Different sequences contain different scene conditions.
- Existing database state may differ between experiments.
- Per-stage performance profiling was not performed.
- Processing FPS does not represent recognition accuracy.
- The generated performance.json file may be overwritten by subsequent runs.

## Conclusion

The measured processing throughput ranged from 1.762 FPS to 13.096 FPS across the four recorded video experiments.

The application demonstrates offline video-processing capability, with performance varying across different sequences and experimental conditions.