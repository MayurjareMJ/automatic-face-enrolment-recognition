# Automatic Face Enrolment & Recognition in Video

CPU-first take-home implementation: detect faces, extract face embeddings, associate detections across frames, automatically enrol unknown identities, and reuse the same UID when an enrolled face returns.

## 1. Pipeline

1. **Detection + alignment:** InsightFace `FaceAnalysis` with SCRFD. InsightFace returns face bounding boxes, landmarks, detection confidence, and aligned recognition features.
2. **Embedding:** ArcFace-style 512-dimensional normalized face embeddings from the selected InsightFace model pack.
3. **Short-term association:** Hungarian assignment over an appearance + IoU cost. Appearance helps when people cross; IoU/motion helps across adjacent frames.
4. **Long-term identity:** An identity gallery stores normalized prototype embeddings and a limited number of samples. A new track is compared with the gallery using cosine similarity.
5. **Automatic enrolment:** after a track has enough observations, a non-match receives a random `UID-XXXXXX`. A match reuses the existing UID.
6. **Output:** annotated MP4, JSON identity database, and a JSON performance report.

**Track IDs and person UIDs are different.** A track ID is temporary and belongs to a continuous video track. A UID is the persistent identity returned by face recognition.

## 2. R&D choices and trade-offs

| Option | Advantage | Limitation | Decision |
|---|---|---|---|
| Haar cascades | Very fast, simple | Weak under pose/lighting changes; no robust face representation | Not selected |
| SCRFD | Modern face detector, landmarks, ONNX deployment | CPU speed depends on input size | Selected through InsightFace |
| RetinaFace | Strong face detection and landmarks | Can be heavier depending on model | Alternative |
| ArcFace embeddings | Recognition as feature comparison; no classifier retraining for each new person | Threshold depends on data, camera and image quality | Selected |
| IoU-only tracking | Cheap | ID switches when people cross or overlap | Not sufficient alone |
| Appearance + IoU association | Combines face appearance with local motion/overlap | Can still fail on tiny/occluded faces | Selected |
| Face gallery matching | Re-identifies after a track disappears | Similar-looking faces and poor images can cause false matches | Selected, threshold must be validated |

### CPU decision

The project supports ONNX Runtime CUDA and CPU execution providers. On the Lenovo LOQ with RTX 3050 6 GB and NVIDIA driver reporting CUDA 13.0, use the CUDA 13-compatible ONNX Runtime GPU package (1.27+ with cuDNN 9). The driver-reported CUDA version is not proof that the CUDA toolkit is installed; the pip CUDA/cuDNN extras supply runtime libraries. Start with `--device auto --det-size 640`; benchmark `320` as a speed alternative. Do not claim real-time performance until the measured report supports it.

### Identity threshold

The default cosine threshold (`0.42`) is only an initial experimental value, not a universal ArcFace threshold. Calibrate it on representative ChokePoint clips:
- Collect genuine pairs (same person, different frames/sequences).
- Collect impostor pairs (different people).
- Plot/inspect similarity distributions.
- Select a threshold that balances false matches and missed re-identifications.
- Record the chosen threshold and validation method here.

## 3. Requirements

- Python 3.10 recommended
- NVIDIA GPU recommended for CUDA execution; CPU fallback is supported
- FFmpeg recommended for converting ChokePoint image sequences to video
- Internet for the first model download, unless model files are already cached

## 4. Setup

### Linux

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd face-recognition-enrolment

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements install `onnxruntime-gpu` with its CUDA/cuDNN runtime extras. Do not install `onnxruntime` and `onnxruntime-gpu` together in the same environment. The NVIDIA driver is required; a full CUDA toolkit installation is not necessarily required for this pip-based setup.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements install `onnxruntime-gpu` with its CUDA/cuDNN runtime extras. Do not install `onnxruntime` and `onnxruntime-gpu` together in the same environment. The NVIDIA driver is required; a full CUDA toolkit installation is not necessarily required for this pip-based setup.

The first run downloads the InsightFace model pack into the local InsightFace model cache. Allow time for this download.

## 5. Run

Start with a short test clip:

```bash
python main.py --input input/test.mp4 --output output/test_annotated.mp4 --device auto
```

Run a full video and record installed RAM:

```bash
python main.py \
  --input input/P1E_S1_C1.mp4 \
  --output output/P1E_S1_C1_annotated.mp4 \
  --ram-gb 16
```

Compare GPU and CPU execution:

```bash
python main.py --input input/test.mp4 --device cuda --output output/test_gpu.mp4
python main.py --input input/test.mp4 --device cpu --output output/test_cpu.mp4
python main.py --input input/test.mp4 --device cuda --det-size 320 --output output/test_gpu_320.mp4
```

The benchmark JSON records the selected inference device and ONNX providers.

For a clean experiment, move or delete `database/identities.json` before starting. Otherwise, the system intentionally reuses identities from earlier runs. Use separate database files when evaluating separate experiments.

## 6. ChokePoint dataset

Dataset: https://zenodo.org/records/815657

Example download commands:

```bash
BASE=https://zenodo.org/records/815657/files
wget -O P1E_S1.tar.xz "$BASE/P1E_S1.tar.xz?download=1"
wget -O P1L_S1.tar.xz "$BASE/P1L_S1.tar.xz?download=1"
wget -O P2E_S5.tar.xz "$BASE/P2E_S5.tar.xz?download=1"

tar -xf P1E_S1.tar.xz
tar -xf P1L_S1.tar.xz
tar -xf P2E_S5.tar.xz

ffmpeg -framerate 30 -pattern_type glob \
  -i 'P1E_S1/P1E_S1_C1/*.jpg' \
  -c:v libx264 -pix_fmt yuv420p input/P1E_S1_C1.mp4
```

Repeat the conversion for the selected camera folders in the other sequences. Use the entering/leaving sequences to test returning identities and `P2E_S5` for the crowded/occlusion case. Confirm the subject overlap and camera identity in the chosen sequence before interpreting a match as a correct re-identification.

**Dataset citation:** Y. Wong, S. Chen, S. Mau, C. Sanderson, and B. C. Lovell, “Patch-based Probabilistic Image Quality Assessment for Face Selection and Improved Video-based Face Recognition,” IEEE Biometrics Workshop, CVPR Workshops, 2011, pp. 81–88. DOI: 10.1109/CVPRW.2011.5981881.

ChokePoint is distributed under CC BY-NC 4.0. Respect the non-commercial restriction and cite the dataset.

## 7. Metrics to report

The program writes `benchmarks/performance.json` with:
- Frames processed
- End-to-end processing FPS (frames / wall-clock processing time)
- Source video FPS
- Number of enrolled identities
- Processor/platform information
- Configurations used

Also report manually:
- Exact CPU model and installed RAM
- Operating system and Python version
- Detection size
- Re-identification test results
- Number of identity switches in the crossing clip
- False acceptances and false rejections from manual review

**Do not report source FPS as achieved processing FPS.** The report's `processing_fps` is the measured throughput for this run.

## 8. Known limitations / honest failure analysis

- Small, profile, blurred, low-light, and occluded faces may not produce reliable embeddings.
- A false match can merge two people into one UID; a false rejection can enrol the same person twice.
- A simple appearance + IoU tracker is not a full multi-object tracking solution and can still switch tracks under long occlusion.
- This baseline uses face identity, not body re-identification. If a face is not visible, it cannot reliably recognise the person from clothing alone.
- The default threshold is not validated for every camera. Threshold calibration and manual review are mandatory.
- The code processes every frame; CPU performance may be below real-time.

## 9. Privacy and model licensing

Face embeddings are biometric data. Keep the database local, restrict access, and delete it when no longer needed. Do not upload real people's face data without an appropriate legal basis and consent.

InsightFace Python library code is MIT-licensed, but its distributed pretrained model weights are documented as non-commercial research only. Verify that the model licence is compatible with the intended evaluation and do not redistribute weights. ChokePoint is also non-commercial. See:
- https://github.com/deepinsight/insightface
- https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md
- https://zenodo.org/records/815657

## 10. Tests

```bash
pip install pytest
pytest -q
```

## 11. Submission checklist

- [ ] Run at least one entering/leaving sequence.
- [ ] Run the crowded sequence.
- [ ] Manually inspect identity consistency and crossings.
- [ ] Calibrate and document the similarity threshold.
- [ ] Save annotated output videos and performance JSON.
- [ ] Add exact CPU model, RAM, OS, Python version, and FPS to this README.
- [ ] Document actual failures observed; do not invent accuracy numbers.
- [ ] Check dataset/model licences before sharing files.
