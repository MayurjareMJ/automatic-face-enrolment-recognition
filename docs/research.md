# Research and Development Documentation

**Project:** Automatic Face Enrolment and Recognition  

## 1. Research Objective

The objective of this project is to investigate facial analysis in video, understand pretrained computer vision models, and evaluate the engineering challenges associated with video processing and application-level state management.

The project uses existing pretrained models rather than training a neural network from scratch.

## 2. InsightFace Official Repository

InsightFace is an open-source facial analysis toolbox that provides research implementations for face detection, recognition and alignment.

Official repository:
https://github.com/deepinsight/insightface

### Repository Components

| Directory | Purpose |
|---|---|
| detection | Face detection research |
| recognition | Face representation and recognition research |
| alignment | Facial landmark estimation |
| model_zoo | Pretrained model catalogue |
| python-package | Python interfaces |
| benchmarks | Model evaluation resources |

The project declares InsightFace version 0.7.3. Features documented in newer upstream releases should not be assumed to exist in this version.

## 3. InsightFace Model Zoo

Reference:
https://github.com/deepinsight/insightface/tree/master/model_zoo

The local project contains the buffalo_l pretrained model package.

The model package includes ONNX assets associated with facial detection, facial representation, landmark estimation and attribute analysis.

No custom neural network training was performed as part of this assignment.

## 4. Technical Concepts

### SCRFD

SCRFD stands for Sample and Computation Redistribution for Efficient Face Detection.

It is a deep-learning face detection research method that addresses computational efficiency.

### ArcFace

ArcFace stands for Additive Angular Margin Loss.

It is a training objective for learning discriminative facial representations. ArcFace is a loss function rather than a complete application or network backbone.

### ResNet

ResNet is a neural network architecture that incorporates residual connections.

### ONNX Runtime

ONNX Runtime executes trained neural network models represented in ONNX format.

Its execution environment depends on available hardware and compatible runtime libraries.

### OpenCV

OpenCV provides image and video processing functionality.

It is used in the project for video input, frame processing and output generation.

## 5. Engineering Decisions

| Decision | Engineering rationale |
|---|---|
| Python | Readable code and scientific computing ecosystem |
| Pretrained models | Avoid the time and resource requirements of custom model training |
| Modular source files | Separate responsibilities and simplify maintenance |
| YAML configuration | Keep application settings separate from source code |
| JSON storage | Simple local persistence for a prototype |
| Virtual environment | Isolate Python dependencies |
| pytest | Verify individual utility functions |
| Automated setup script | Simplify environment preparation and validation |

These are engineering considerations, not experimentally demonstrated comparisons.

## 6. Alternative Approaches

The following alternatives are relevant for further study.

| Area | Approaches |
|---|---|
| Video processing | OpenCV, FFmpeg |
| Data storage | JSON, SQLite, PostgreSQL |
| Configuration | YAML, JSON, TOML |
| Testing | pytest, unittest |
| Environment preparation | Python scripts, Bash scripts |
| Model execution | ONNX Runtime, PyTorch |

No controlled comparative benchmark between these alternatives has been established.

## 7. Development Challenges

### CUDA Initialization

The NVIDIA GPU was detected, but GPU inference could not initialize because a required CUDA runtime library was unavailable.

The reported missing library was libcublasLt.so.12.

The recorded performance measurements therefore represent CPU execution.

### Dependency Consistency

The environment reported missing opencv-python-headless dependency declarations for albumentations and albucore.

The existing opencv-python installation remained available for video processing.

### Environment Reproducibility

A Python environment preparation script was implemented and tested.

Seven of its eight checks passed. The dependency consistency check reported warnings.

A complete installation in a fresh environment has not been verified.

### Benchmark Reporting

The generated benchmark metadata indicated CUDA, although the actual execution fell back to CPU.

This discrepancy must be considered when interpreting the benchmark JSON.

## 8. Experimental Findings

### Camera viewpoint variation

The P1L_S1_C3 experiment produced nine additional
enrolments after loading 53 existing database records.

This indicates potential identity fragmentation.
The exact duplicate count has not been independently
established.

Facial appearance can vary with pose, illumination,
resolution, motion blur and occlusion.

### Reflection-related detections

Unwanted annotations were observed in a reflective
glass-door region. The detector does not explicitly
distinguish physical faces from reflected appearances.

### Crowded scenes

Crowded sequences introduced partial occlusion,
overlapping annotations, uneven illumination and
reduced processing throughput.

Identity correctness during crossing remains unverified.

## 9. Research Limitations

- No custom model training was performed.
- No controlled comparison between different pretrained models was established.
- Recognition accuracy was not independently measured.
- Identity consistency during crossing and occlusion was not independently verified.
- GPU performance was not measured successfully.
- Fresh-environment reproducibility remains unverified.

## 10. Licensing and Privacy

The InsightFace repository distinguishes its software licensing from its pretrained model licensing.

The source code is released under the MIT License. The documented pretrained model restrictions include non-commercial research use.

The ChokePoint dataset is licensed under CC BY-NC 4.0 according to the assignment.

Biometric databases, surveillance videos and restricted model weights should not be distributed publicly without appropriate permissions.

Random identifiers do not make biometric records anonymous.

## 11. Future Research Scope

- Independent evaluation of recognition correctness.
- Investigation of reflection-related failures.
- Expanded software unit testing.
- Fresh-environment reproducibility.
- Accurate runtime-provider reporting.
- Controlled comparative research.

## 12. References and Further Reading

1. InsightFace Official Repository  
   https://github.com/deepinsight/insightface

2. InsightFace Model Zoo  
   https://github.com/deepinsight/insightface/tree/master/model_zoo

3. ArcFace — Additive Angular Margin Loss for Deep Face Recognition  
   https://arxiv.org/abs/1801.07698

4. SCRFD — Sample and Computation Redistribution for Efficient Face Detection  
   https://arxiv.org/abs/2105.04714

5. RetinaFace — Single-Shot Multi-Level Face Localisation in the Wild  
   https://arxiv.org/abs/1905.00641

6. Deep Residual Learning for Image Recognition  
   https://arxiv.org/abs/1512.03385

7. ONNX Runtime Documentation  
   https://onnxruntime.ai/docs/

8. OpenCV Documentation  
   https://docs.opencv.org/

9. ChokePoint Dataset — Wong et al., CVPR Workshops 2011  
   https://zenodo.org/records/815657



## 13. Conclusion

The project demonstrates the integration of pretrained
computer vision components within a modular Python
application.

The experiments highlight practical challenges involving
viewpoint variation, reflective surfaces, crowded scenes,
runtime compatibility and reproducibility.

The engineering comparisons are conceptual rather than
controlled experimental benchmarks.

Further independent evaluation is required before
drawing conclusions about recognition reliability.
