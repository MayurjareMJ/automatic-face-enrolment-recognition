# Testing and Performance Evaluation

**Project:** Automatic Face Enrolment and Recognition  

## 1. Testing Objective

The objective of testing is to evaluate the application's utility functions, environment preparation, video processing performance and documented limitations.

## 2. Hardware Specifications

| Component | Specification |
|---|---|
| CPU | 13th Gen Intel Core i5-13450HX |
| Logical CPU threads | 16 |
| RAM | 15 GiB usable, approximately 16 GB nominal |
| GPU | NVIDIA GeForce RTX 3050 |
| GPU memory | 6 GB |
| NVIDIA driver | 580.196.07 |
| Operating system | Linux |
| Architecture | x86_64 |
| Python | 3.10.12 |
| Actual inference device | CPU |

## 3. Unit Testing

### Test Command

```bash
python -m pytest tests/ -v
```

### Results

| Test case | Description | Status |
|---|---|---|
| test_cosine_similarity_identical | Checks similarity of identical vectors | PASSED |
| test_iou_identical_boxes | Checks intersection over union of identical boxes | PASSED |
| test_normalize_unit_length | Checks unit-length vector normalization | PASSED |

### Test Summary

| Metric | Result |
|---|---|
| Testing framework | pytest 9.2.0 |
| Tests collected | 3 |
| Tests passed | 3 |
| Tests failed | 0 |
| Utility test pass rate | 100% |
| Execution time | 0.08 seconds |

These tests validate individual mathematical utilities. They do not establish end-to-end recognition accuracy.

## 4. Environment Setup Testing

### Syntax Verification

```bash
python -m py_compile setup_project.py
```

Result: Passed.

### Environment Preparation

```bash
python setup_project.py
```

### Setup Results

| Step | Operation | Result |
|---|---|---|
| 1 | System information | PASSED |
| 2 | Python version verification | PASSED |
| 3 | Virtual environment verification | PASSED |
| 4 | Directory preparation | PASSED |
| 5 | Basic requirements format validation | PASSED |
| 6 | Testing tools installation | PASSED |
| 7 | Dependency consistency | WARNING |
| 8 | Project file verification | PASSED |

Total checks: 8

Passed: 7

Warnings: 1

### Observed Dependency Warnings

- albucore 0.0.23 requires opencv-python-headless.
- albumentations 1.4.24 requires opencv-python-headless.

The setup script completed environment preparation with warnings and preserved existing project files.

Application dependency installation and fresh-environment reproducibility have not been verified.

## 5. Test Dataset

Dataset: ChokePoint

Source: https://zenodo.org/records/815657

The dataset contains doorway video sequences specified in the assignment.

The original benchmark covers three sequences, with one additional camera-view experiment.

| Sequence | Processing status |
|---|---|
| P1E_S1_C1.mp4 | Completed |
| P1L_S1_C1.mp4 | Completed |
| P2E_S5_C1.mp4 | Completed |
| P1L_S1_C3.mp4 | Completed |

## 6. Performance Benchmark

| Video | Frames processed | Processing FPS | Duration (seconds) |
|---|---:|---:|---:|
| P1E_S1_C1 | 2292 | 6.523 | 351.376 |
| P1L_S1_C1 | 3558 | 5.934 | 599.613 |
| P2E_S5_C1 | 806 | 1.762 | 457.395 |
| Total | 6656 | 4.726 | 1408.384 |

### Aggregate Results

- Total frames processed: 6656
- Total processing duration: 1408.384 seconds
- Overall throughput: approximately 4.726 FPS
- Actual inference device: CPU

Overall throughput is calculated using total processed frames divided by total processing duration, rather than the arithmetic mean of individual video FPS values.

## 7. GPU Execution Status

An NVIDIA RTX 3050 GPU was available.

However, CUDA initialization failed because the required libcublasLt.so.12 runtime library was unavailable.

ONNX Runtime subsequently used CPU execution.

Consequently, the reported results must not be interpreted as GPU performance measurements.

## 8. Functional Validation Status

| Test area | Result |
|---|---|
| Video file processing | Completed |
| Annotated output file generation | Completed |
| Multiple video sequence processing | Completed |
| Utility functions | Passed |
| Environment preparation | Completed with warnings |
| Automatic enrolment events | Reported in execution logs |
| Recognition events | Reported in execution logs |
| Independent recognition correctness | Not verified |
| Identity consistency during crossing | Not verified |
| GPU inference | Unsuccessful |
| Fresh-environment installation | Not verified |

## 9. Generated Output Files

The following output files exist locally:

- output/P1E_S1_C1.mp4
- output/P1L_S1_C1.mp4
- output/P2E_S5_C1.mp4
- output/P1L_S1_C3.mp4

Additional development outputs are maintained in local archive directories.

The existence of annotated videos does not independently establish the correctness of their identity annotations.

Output videos and biometric databases are excluded from public distribution for privacy and licensing considerations.

## 10. Known Issues

| Issue | Current status |
|---|---|
| Missing CUDA runtime dependency | Unresolved |
| OpenCV dependency declaration mismatch | Unresolved |
| Benchmark JSON device metadata | Requires correction |
| Recognition accuracy measurement | Not established |
| Crossing and occlusion reliability | Not established |
| Complete automated dependency installation | Not implemented |
| Fresh-environment reproducibility | Not verified |

## 11. Benchmark Interpretation

The recorded benchmark runs reused previously processed video sequences and an existing database.

Therefore, these measurements demonstrate processing throughput rather than independent recognition accuracy or cold-start enrolment performance.

The three successful utility tests must also not be interpreted as a 100% application accuracy result.



## 12. Extended Camera-View Experiment

| Metric | Result |
|---|---:|
| Sequence | P1L_S1_C3 |
| Frames processed | 3558 |
| Source FPS | 30 |
| Processing FPS | 13.096 |
| Duration (seconds) | 271.689 |
| Initial database records | 53 |
| Final database records | 62 |
| New enrolments | 9 |
| Existing identity match events | 17 |
| Ambiguous attempts | 2 |
| Total identity attempts | 28 |
| Actual inference device | CPU |

### Observed failures

Potential duplicate enrolments were observed under
camera-viewpoint variation.

Reflection-related annotations were observed near
the glass entrance door.

Identity correctness during crossing has not been
independently verified.

The event counts represent application behaviour,
not recognition accuracy.

## 13. Code Coverage

| Module | Statement coverage |
|---|---:|
| config_loader.py | 0% |
| detector.py | 0% |
| identity_manager.py | 0% |
| live_inference.py | 0% |
| tracker.py | 0% |
| utils.py | 95% |
| video_processor.py | 0% |
| Overall | 3% |

| Test metric | Result |
|---|---:|
| Tests passed | 3 |
| Tests failed | 0 |
| Source statements | 684 |
| Covered statements | 21 |
| Uncovered statements | 663 |
| Execution time | 0.16 seconds |

The current tests validate mathematical utilities.
Coverage does not establish recognition accuracy.

## 14. Accuracy Evaluation Status

| Metric | Result |
|---|---|
| Detection precision | Not measured |
| Detection recall | Not measured |
| Recognition accuracy | Not independently verified |
| False Acceptance Rate | Not measured |
| False Rejection Rate | Not measured |
| Duplicate enrolment | Suspected |
| ID switches | Not independently verified |
| Reflection handling | Unresolved |
| Crossing correctness | Not independently verified |

## 15. Conclusion

The application generated annotated outputs and recorded
processing performance across four experiments.

All three mathematical utility tests passed.

Seven of eight environment checks passed, with dependency
warnings remaining.

Extended testing identified limitations involving
camera viewpoint variation and reflective surfaces.

Independent evaluation is required before claiming
reliable identity correctness.
