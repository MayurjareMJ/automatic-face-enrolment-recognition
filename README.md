# Automatic Face Enrolment and Recognition

Computer Vision Interview — Round 2 | Take-home / R&D assignment

## 1. Project overview

This project explores video-based face detection, tracking and identity management using a modular Python implementation. The assignment investigates automatic enrolment of previously unseen individuals, random UID assignment and recognition of returning individuals. The repository includes video processing, configurable settings, annotated output and benchmark reporting.

**Status:** End-to-end video processing has completed on four ChokePoint sequences. Identity-management events have been observed in execution logs, but independent recognition accuracy and identity consistency during crossings have not been established.

## 2. Requirements and status

| Requirement | Status |
|---|---|
| Video input | Implemented; four sequences processed |
| Continuous face detection | Implemented; detection coverage not independently measured |
| Random UID enrolment | Observed in execution logs |
| Returning identity assignment | Observed; correctness not independently verified |
| Multiple-person tracking | Implemented; crossing consistency not verified |
| Annotated video output | Generated for four sequences |
| FPS measurement | Completed on CPU |
| GPU execution | CUDA initialization failed; CPU fallback used |
| Empty-database requirement | Earlier enrolment events reported; latest benchmarks reused an existing database |
| Crossing without identity swaps | Not independently verified |

## 3. Technology stack

| Technology | Role |
|---|---|
| Python | Application implementation |
| OpenCV | Video input, annotation and output |
| InsightFace buffalo_l | Face analysis model package |
| ONNX Runtime | Model inference |
| NumPy | Numerical operations |
| SciPy | Assignment operations |
| PyYAML | Configuration |
| JSON | Local persistence and benchmark reports |
| Git / GitHub | Version control |

The observed environment uses Python 3.10.12, OpenCV 4.10.0 and ONNX Runtime GPU 1.23.2. The GPU package can fall back to CPU execution, as happened in these experiments.

## 4. Repository structure

```text
automatic-face-enrolment-recognition/
├── README.md
├── .gitignore
├── requirements.txt
├── config.yaml
├── setup_project.py
├── docs/
│   ├── research.md
│   └── test_results.md
├── main.py
├── benchmarks/
│   ├── performance.json
│   └── results.md
├── database/
│   └── .gitkeep
├── input/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── config_loader.py
│   ├── detector.py
│   ├── identity_manager.py
│   ├── tracker.py
│   ├── utils.py
│   └── video_processor.py
└── tests/
    └── test_utils.py
```

Dataset videos, model weights, generated videos, local biometric records, virtual environments and Python caches are excluded from the public repository. The local environment contains additional generated files that are not part of the tracked source tree.

## 5. Architecture and problem decomposition

The application separates video handling, detection, tracking, identity management, presentation and reporting. `main.py` is the application entry point; `config_loader.py` reads configuration; `video_processor.py` coordinates offline processing.

| Module | Responsibility |
|---|---|
| `main.py` | Entry point and argument handling |
| `config_loader.py` | Load application configuration |
| `detector.py` | Model initialization and face analysis |
| `tracker.py` | Maintain temporary track objects |
| `identity_manager.py` | Identity-related storage and operations |
| `video_processor.py` | Video processing, annotation and reporting |
| `utils.py` | Shared numerical and geometric utilities |
| `tests/test_utils.py` | Utility tests |

The separation makes it possible to inspect failures at the video, model, state-management and reporting layers independently.

### System design overview

The prototype is a modular, local Python application. It separates the application interface, configuration, computer vision components, storage, output artifacts and evaluation. This is an architectural description of the existing prototype, not a production deployment design.

| Design layer | Responsibility |
|---|---|
| Application interface | Command-line entry point and configuration |
| Processing layer | Existing video-processing and computer vision modules |
| Storage layer | Local JSON records with restricted access |
| Presentation layer | Annotated video output |
| Evaluation layer | Utility tests, benchmark reporting and documented limitations |

### High-level system architecture

```mermaid
flowchart TD
    A[Application interface] --> B[Local Python prototype]
    C[YAML configuration] --> B
    D[Authorized video input] --> B
    B --- E[Private local storage]
    B --> F[Annotated output]
    B --> G[Performance report]
    F --> H[Authorized review]
    G --> H
    I[Utility test results] --> H
    H --> J[Research findings and limitations]
```

The diagram describes component boundaries and artifacts, rather than internal biometric matching logic. The repository structure and module table above provide the corresponding source-file references.

### Application and evaluation workflow

```mermaid
flowchart TD
    A[Review environment and input availability] --> B[Existing prototype execution]
    B --> C{Execution completed?}
    C -->|No| D[Record software or environment error]
    C -->|Yes| E[Review output and benchmark artifacts]
    E --> F[Record observed failures and limitations]
    D --> G[Document findings]
    F --> G
    H[Utility tests] --> G
    G --> I[Review submission evidence]
```

Successful execution, structural data integrity and recognition correctness are separate validation categories. A successful run does not establish correct identity assignments.

### Data storage and privacy boundaries

The existing implementation uses local JSON persistence and generates annotated video and benchmark artifacts. Biometric records and identifiable footage remain private. The public repository contains source code, documentation and permitted aggregate results, rather than the private gallery or footage. JSON storage is suitable for demonstrating prototype persistence but is not a production-grade biometric storage design.

### State representation

The presentation layer distinguishes three states: UNKNOWN, ENROLLING and an assigned UID. The updated logs contain explicit enrolment and ambiguous-result events. These logs show that the relevant branches executed; they do not prove that all labels are visible for sufficient duration or that the assigned identities are correct.

## 6. R&D reasoning and engineering decisions

The assignment allows candidates to select their own implementation. The following describes the implemented design and its engineering rationale; it is not a claim that a controlled comparison of alternative models was performed.

| Design area | Implemented choice | Engineering rationale / limitation |
|---|---|---|
| Model interface | InsightFace and ONNX Runtime | Uses an established inference interface; model-specific licensing must be checked separately |
| Video handling | OpenCV | Provides a common interface for reading and writing video frames |
| Application structure | Separate Python modules | Easier to inspect and maintain than a single monolithic script |
| Configuration | YAML | Separates settings from application code |
| Persistence | Local JSON | Simple prototype storage; not a production-grade biometric storage solution |
| Presentation | Explicit state labels | Makes application status more understandable during demonstrations |
| Benchmarking | Elapsed processing time and frame counts | Measures end-to-end throughput rather than assuming source-video FPS equals processing speed |

Potential alternatives considered at a conceptual level include monolithic versus modular applications, hard-coded versus external configuration, and local JSON versus transactional storage. No quantitative comparison of alternative recognition models, trackers or databases is claimed. A controlled comparison would require a separately defined protocol and appropriate authorization.

## 7. Environment preparation and verification

The dependency manifest is provided in `requirements.txt`. The Python environment preparation script was tested on Linux x86_64 using Python 3.10.12. It checks the interpreter, creates or reuses a virtual environment, creates directories, checks requirements formatting, installs pytest and checks project files and installed dependencies. It preserves existing data.

```bash
python3.10 setup_project.py
source .venv/bin/activate
python -m pytest tests/ -v
```

Seven of eight setup checks passed; the dependency check reported warnings. The script exits with a nonzero status when dependency checks fail. It does not install all application dependencies or acquire model and dataset assets. A clean end-to-end installation is not verified. The previously supplied requirements version range for ONNX Runtime GPU (>=1.27,<1.31) did not match the measured installed version (1.23.2); the final manifest should be reviewed against the actual environment.

The following checks can be performed without processing biometric footage:

```bash
python --version
python -m pip check
python -c "import cv2; print(cv2.__version__)"
python -c "import onnxruntime as ort; print(ort.__version__)"
python -m py_compile main.py src/*.py
```

The original assignment uses video input, and the implementation exposes command-line input/output arguments alongside YAML settings. The existing utility tests are located under `tests/`. All three passed in 0.08 seconds using pytest 9.2.0 on Python 3.10.12. These tests are not end-to-end recognition validation.

This README intentionally does not distribute biometric records, model weights or instructions for deploying persistent identification on surveillance footage. Any further evaluation involving people should be conducted in an appropriately authorized, controlled setting.

## 8. How to Run the Project

This section provides instructions for new developers to set up the environment, execute the application and validate the project using terminal commands.

### 8.1 Navigate to the Project Directory

Open a terminal and navigate to the project root directory.

```bash
cd ~/Desktop/face-recognition-enrolment
```

The directory path may vary depending on where the repository has been downloaded or cloned.

Verify the project files:

```bash
pwd
ls
```

### 8.2 Environment Setup

Check the installed Python version:

```bash
python3.10 --version
```

Run the project setup script:

```bash
python3.10 setup_project.py
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify installed dependencies:

```bash
python -m pip check
```

Note: A fresh environment installation has not yet been fully validated. Review any dependency warnings.

### 8.3 Verify Python Source Files

Check the syntax of a single Python file:

```bash
python -m py_compile main.py
```

Check the syntax of an individual supporting module:

```bash
python -m py_compile src/detector.py
```

Check all Python source files:

```bash
python -m py_compile main.py src/*.py
```

### 8.4 Application Entry Point

The main.py file is the primary entry point of the application.

Display the available command-line arguments:

```bash
python main.py --help
```

The supporting Python modules inside src/ are automatically imported by the application and do not need to be executed individually.

### 8.5 Input and Output Directories

The local execution environment uses the following directories:

- dataset/videos/ : Local evaluation video files
- models/ : Model files
- output/ : Generated output videos
- database/ : Private local identity records
- benchmarks/ : Performance reports
- src/ : Application source code
- tests/ : Automated unit tests

Check available input files:

```bash
ls dataset/videos/
```

Create the output directory if it does not exist:

```bash
mkdir -p output
```

Dataset videos, model assets and private biometric records are not distributed with the public repository.

### 8.6 Offline Application Execution

Execute the application from the project root directory.

General command syntax:

```bash
python main.py --input "VIDEO_PATH" --output "OUTPUT_PATH"
```

Replace VIDEO_PATH and OUTPUT_PATH with the appropriate local file paths.

Use only authorized evaluation footage in a controlled environment.

Live inference, webcam and RTSP execution are not part of the current application entry point.

Example commands (existing local evaluation files):

```bash
python main.py --input dataset/videos/P1E_S1_C1.mp4 --output output/P1E_S1_C1.mp4
python main.py --input dataset/videos/P1L_S1_C1.mp4 --output output/P1L_S1_C1.mp4
python main.py --input dataset/videos/P2E_S5_C1.mp4 --output output/P2E_S5_C1.mp4
python main.py --input dataset/videos/P1L_S1_C3.mp4 --output output/P1L_S1_C3.mp4

python main.py --input dataset/videos/P1L_S1_C2.mp4 --output output/P1L_S1_C2.mp4
```

### 8.7 Execute Multiple Python Scripts

Multiple standalone Python scripts can be executed sequentially using the following syntax:

```bash
python script1.py && python script2.py
```

The second script executes only when the first script completes successfully.

To perform multiple project validation steps:

```bash
python -m py_compile main.py src/*.py && \
python main.py --help && \
python -m pytest tests/ -v
```

### 8.8 Module Import Verification

Verify the detector module:

```bash
python -c "from src.detector import FaceDetectorEmbedder; print('OK')"
```

Verify the configuration module:

```bash
python -c "import src.config_loader; print('OK')"
```

Verify the video processor module:

```bash
python -c "import src.video_processor; print('OK')"
```

Verify the main application import:

```bash
python -c "import main; print('Main import successful')"
```

### 8.9 Run Unit Tests

Execute all available unit tests:

```bash
python -m pytest tests/ -v
```

Execute a specific test file:

```bash
python -m pytest tests/test_utils.py -v
```

### 8.10 Generate Code Coverage

Generate a terminal coverage report:

```bash
python -m pytest tests/ --cov=src --cov-report=term-missing
```

Generate an HTML coverage report:

```bash
python -m pytest tests/ --cov=src --cov-report=html
```

### 8.11 Verify Generated Artifacts

List generated output files:

```bash
ls -lh output/
```

List benchmark reports:

```bash
ls -lh benchmarks/
```

Display the performance report:

```bash
python -m json.tool benchmarks/performance.json
```

Existing benchmark reports may be overwritten during subsequent runs. Local identity records may persist between executions.

### 8.12 Deactivate the Virtual Environment

After completing development or testing:

```bash
deactivate
```

## 9. Evaluation dataset

The assignment specifies the ChokePoint dataset:

- Dataset: https://zenodo.org/records/815657
- Attribution: Wong et al., *Patch-based Probabilistic Image Quality Assessment for Face Selection and Improved Video-based Face Recognition*, CVPR Workshops, 2011.
- Licence stated in the assignment: CC BY-NC 4.0 (non-commercial use). Verify the original dataset terms before redistribution.

The recorded experiments used four video sequences:

| Sequence | Description | Frames | Source FPS |
|---|---|---:|---:|
| P1E_S1_C1 | Entering sequence | 2,292 | 30 |
| P1L_S1_C1 | Leaving sequence | 3,558 | 30 |
| P2E_S5_C1 | Crowded sequence | 806 | 30 |
| P1L_S1_C3 | Alternative camera viewpoint | 3558 | 30 |

The inputs were reported as 800 × 600 pixels. The repository does not include the original footage or derived videos. Output demonstrations should only be shared through an authorized channel consistent with participant privacy and the applicable licence.

## 10. Results and performance

### Original three-sequence CPU benchmarks

| Sequence | Frames | Elapsed seconds | Processing FPS | Reported existing UID matches | New enrolments | Ambiguous attempts |
|---|---:|---:|---:|---:|---:|---:|
| P1E_S1_C1 | 2,292 | 351.376 | 6.523 | 28 | 0 | 0 |
| P1L_S1_C1 | 3,558 | 599.613 | 5.934 | 26 | 0 | 5 |
| P2E_S5_C1 | 806 | 457.395 | 1.762 | 33 | 0 | 0 |
| Total | 6,656 | 1,408.384 | 4.726 | 87 | 0 | 5 |

Overall throughput is calculated as total processed frames divided by total elapsed seconds. These are offline processing measurements, not real-time throughput claims.

The original repeated runs started with 53 existing database entries and ended with 53. These entries are not a verified count of unique people. The reported match counts are application events, not ground-truth accuracy measurements. The same footage had already been processed, so the runs are not independent recognition evaluations.

Earlier runs recorded new enrolments and one subsequent run recorded an explicit ENROLLING event followed by creation of a new UID. That demonstrates execution of those code paths, not correctness of the underlying identity assignments.

### Hardware and inference environment

| Component | Observed specification |
|---|---|
| Operating system | Linux, x86_64, kernel 6.8.0-149-generic |
| CPU model | 13th Gen Intel Core i5-13450HX |
| Logical CPU count | 16 |
| System RAM | 15 GiB reported by free -h (approximately 16 GB nominal, inferred) |
| GPU | NVIDIA GeForce RTX 3050 |
| GPU memory | 6 GB |
| NVIDIA driver | 580.196.07 |
| Driver-reported CUDA compatibility | 13.0 |
| ONNX Runtime GPU package | 1.23.2 |
| OpenCV | 4.10.0 |
| Actual inference device | CPU (fallback) |

CPU and RAM were confirmed using `lscpu` and `free -h`. Swap was reported as 2.0 GiB.

### Benchmark reporting caveat

The generated JSON reports the requested CUDA device and configured providers, although initialization logs explicitly show CPU fallback. The table above corrects that interpretation. The original program also uses a shared benchmark report filename, so later runs overwrite earlier reports. The aggregate table is reconstructed from the supplied terminal logs.

### Unit-test evidence

| Test | Result |
|---|---|
| `test_cosine_similarity_identical` | Passed |
| `test_iou_identical_boxes` | Passed |
| `test_normalize_unit_length` | Passed |

**3 passed, 0 failed, 0.08 seconds.** These results establish utility-level behavior only.

### Output artifacts

The supplied local directory listing and execution logs report `output/P1E_S1_C1.mp4`, `output/P1L_S1_C1.mp4`, `output/P2E_S5_C1.mp4` and `output/P1L_S1_C3.mp4`. These files are not included in the public repository. Authorized reviewer access has not been confirmed; visual correctness has not been independently verified.

### Additional camera-view experiment

| Metric | Result |
|---|---:|
| Video | P1L_S1_C3 |
| Frames processed | 3558 |
| Processing FPS | 13.096 |
| Duration (seconds) | 271.689 |
| Initial database records | 53 |
| Final database records | 62 |
| New enrolments | 9 |
| Existing identity match events | 17 |
| Ambiguous attempts | 2 |
| Actual inference device | CPU |

The experiment revealed potential duplicate enrolment under viewpoint variation. The exact number of duplicate identities has not been independently verified.

Reported match events do not establish recognition accuracy.

### Automated code coverage

- Unit tests passed: 3/3
- Overall statement coverage: 3%
- Utility module coverage: 95%
- Covered statements: 21 out of 684
- Environment preparation: 7/8 checks passed

These tests validate mathematical utilities rather than complete application correctness.

## 11. Development challenges

### CUDA initialization failure

ONNX Runtime could not load `libcublasLt.so.12`. Although the NVIDIA driver detected the RTX 3050, the runtime library was missing or inaccessible. The application continued using `CPUExecutionProvider`. No successful GPU benchmark is claimed.

### Python dependency warning

`pip check` reported that albucore 0.0.23 and albumentations 1.4.24 require `opencv-python-headless`, which was not installed. The installed GUI-enabled OpenCV package imported successfully. This packaging inconsistency remains unresolved in the observed environment.

### State attribute mismatch

An earlier run raised an `AttributeError` because the video presentation code referenced a missing track status attribute. Subsequent logs show successful completion without this exception. The final local source and pushed revision should be checked for consistency.

### Crowded-video throughput

The crowded sequence had substantially lower measured throughput than the other sequences. Per-stage profiling was not available, so the exact cause was not isolated.

### Reflection-related detections

Unwanted face annotations were observed within a reflective glass-door region. Reflection handling remains unresolved.

### Cross-view identity fragmentation

Additional UIDs were created during the C3 experiment. Correct identity assignment across viewpoints remains unverified.

## 12. Limitations and validation status

- No independently established ground-truth recognition accuracy.
- No verified count of false matches, missed detections, duplicate identities or identity switches.
- Repeated-track UID assignments do not establish whether the assignments were correct.
- The visual duration and readability of all three presentation states have not been independently inspected.
- GPU inference was not successful in the measured environment.
- The final source revision and benchmark revision have not been independently compared. The last supplied detector diff removed only a blank line.
- A clean installation and complete end-to-end reproduction have not been verified.
- The prototype is not validated for production use or consequential decisions about individuals.

## 13. Privacy and responsible use

Face embeddings and identity records can constitute sensitive biometric data even when names are replaced by random identifiers. A UID is not a guarantee of anonymity. Do not include the local identity gallery, identifiable footage, secrets or restricted model assets in a public repository. Use appropriately authorized data, limit retention and access, and avoid using unverified outputs to make decisions about people.

## 14. References

The following are relevant project references, not a claim that every publication was read or experimentally compared:

- ChokePoint dataset: https://zenodo.org/records/815657
- InsightFace project: https://github.com/deepinsight/insightface
- InsightFace Model Zoo: https://github.com/deepinsight/insightface/tree/master/model_zoo
- ArcFace: https://arxiv.org/abs/1801.07698
- SCRFD: https://arxiv.org/abs/2105.04714

## 15. Supporting documentation

- [Research and development](docs/research.md): technical background, engineering decisions and references.
- [Testing and performance](docs/test_results.md): utility tests, environment checks, measured throughput and limitations.
- [Performance benchmark report](benchmarks/results.md)
- [Benchmark JSON](benchmarks/performance.json): raw application report; see the device metadata caveat above.

The documentation links reflect the supplied local structure; their presence in the final remote revision has not been verified.

## 16. Conclusion

The project demonstrates a modular Python computer vision prototype with offline video processing, persistent storage, UID assignment, annotated outputs and performance reporting.

Four video experiments were recorded, with CPU processing throughput ranging from 1.762 to 13.096 FPS.

All three mathematical utility tests passed. Overall statement coverage was 3%, while utility module coverage was 95%.

Extended testing revealed potential duplicate enrolment, viewpoint sensitivity and reflection-related annotations.

Cross-view recognition reliability, crossing correctness, dependency consistency and fresh-environment reproducibility remain outstanding limitations.

The results demonstrate prototype functionality rather than independently established recognition accuracy.