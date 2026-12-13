#live_inference.py
import cv2
import numpy as np
from .detector import FaceDetectorEmbedder
from .tracker import FaceTracker
from .identity_manager import IdentityManager

def run_live(args):
    detector = FaceDetectorEmbedder(
        model_name=getattr(args, "model", "buffalo_l"),
        det_size=(args.det_size, args.det_size),
        det_thresh=args.det_thresh,
        device=args.device,
        min_face_size=getattr(args, "min_face_size", 30),
    )
    tracker = FaceTracker(
        max_age=args.max_age)
    identity_db = IdentityManager(
        database_path=args.database,
        threshold=args.match_threshold
    )

    cap = cv2.VideoCapture(int(args.input))
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    frame_index = 0
    print("Live face recognition started. Press Q to exit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            detections = detector.infer(frame)

            tracks = tracker.update(
                detections,
                frame_index
            )

            for tr in tracks.values():

                if tr.uid is not None:
                    continue

                if tr.hits < args.enroll_observations:
                    continue

                embeddings = tr.pending_embeddings

                if not embeddings:
                    continue

                average_embedding = np.mean(
                    np.asarray(embeddings, dtype=np.float32),
                    axis=0
                )

                norm = np.linalg.norm(average_embedding)

                if norm < 1e-10:
                    continue

                average_embedding /= norm
                uid, status, score = (
                    identity_db.identify_or_enroll(
                        average_embedding
                    )
                )
                if status == "matched":
                    tr.uid = uid
                    print(f"KNOWN {uid} | Similarity: {score:.3f}")
                elif status == "enrolled":
                    tr.uid = uid
                    print(f"NEW {uid} | Similarity: {score:.3f}")
                # "ambiguous" -> do nothing, retry on next frame

            # Draw results
            for tr in tracks.values():

                if tr.last_frame != frame_index:
                    continue

                x1, y1, x2, y2 = map(int, tr.bbox)

                if tr.uid:
                    label = tr.uid
                    color = (0, 255, 0)
                else:
                    label = f"ENROLLING T{tr.track_id}"
                    color = (0, 165, 255)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

            cv2.imshow(
                "Live Face Recognition",
                frame
            )

            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()
        identity_db.save()

        print("Live inference stopped.")
