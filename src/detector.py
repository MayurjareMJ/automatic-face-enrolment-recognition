
from __future__ import annotations

from pathlib import Path

from insightface.app import FaceAnalysis
import onnxruntime as ort


class FaceDetectorEmbedder:

    def __init__(
        self,
        model_name="buffalo_l",
        model_root=".",
        det_size=(640, 640),
        det_thresh=0.35,
        device="auto",
        min_face_size=30,
    ):
        model_root = Path(model_root).expanduser().resolve()

        available = ort.get_available_providers()

        if device == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError("CUDAExecutionProvider is unavailable.")

        if device == "cpu":
            providers = ["CPUExecutionProvider"]
            ctx_id = -1
        elif device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ctx_id = 0
        elif "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ctx_id = 0
        else:
            providers = ["CPUExecutionProvider"]
            ctx_id = -1

        self.providers = providers
        self.device = "cuda" if ctx_id == 0 else "cpu"
        self.det_thresh = det_thresh
        self.min_face_size = min_face_size

        print(f"[INFO] Model: {model_name}")
        print(f"[INFO] Model root: {model_root}")
        print(f"[INFO] Providers: {providers}")
        print(f"[INFO] Detection threshold: {det_thresh}")
        print(f"[INFO] Minimum face size: {min_face_size}")

        self.app = FaceAnalysis(
            name=model_name,
            root=str(model_root),
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )

        # Pass threshold directly to InsightFace.
        self.app.prepare(
            ctx_id=ctx_id,
            det_size=det_size,
            det_thresh=det_thresh,
        )

    def infer(self, frame):

        faces = self.app.get(frame)

        detections = []

        # Temporary diagnostic information.
        if not hasattr(self, "_debug_count"):
            self._debug_count = 0

        if self._debug_count < 20:
            print(f"\n[DETECTOR DEBUG] Raw faces detected: {len(faces)}")

        for face in faces:

            score = float(face.det_score)
            bbox = face.bbox
            embedding = face.normed_embedding

            x1, y1, x2, y2 = map(float, bbox)

            face_width = x2 - x1
            face_height = y2 - y1

            if self._debug_count < 20:
                print(
                    f"Score={score:.3f}, "
                    f"Width={face_width:.1f}, "
                    f"Height={face_height:.1f}"
                )

            if score < self.det_thresh:
                continue

            if (
                face_width < self.min_face_size
                or face_height < self.min_face_size
            ):
                continue

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "embedding": embedding,
                "score": score,
            })

        if self._debug_count < 20:
            print(f"[DETECTOR DEBUG] Accepted faces: {len(detections)}")

        self._debug_count += 1

        return detections
