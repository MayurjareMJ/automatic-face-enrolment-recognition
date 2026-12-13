#video_processor.py
from __future__ import annotations

import json
import os
import time
import platform
from pathlib import Path

import cv2
import numpy as np

from .detector import FaceDetectorEmbedder
from .tracker import FaceTracker
from .identity_manager import IdentityManager


def process_video(args):

    # ---------------------------------------------------------
    # 1. Validate configuration
    # ---------------------------------------------------------

    if args.enroll_observations < 1:
        raise ValueError("enroll_observations must be at least 1")

    if args.cv_threads < 0:
        raise ValueError("cv_threads cannot be negative")

    cv2.setNumThreads(args.cv_threads)

    # ---------------------------------------------------------
    # 2. Initialize detector, tracker and identity database
    # ---------------------------------------------------------

    print("[INFO] Initializing face detector...")
    detector = FaceDetectorEmbedder(
        model_name=getattr(args, "model", "buffalo_l"),
        model_root=getattr(args, "model_root", "."),
        det_size=(args.det_size, args.det_size),
        det_thresh=args.det_thresh,
        device=args.device,
        min_face_size=getattr(args, "min_face_size", 30),
    )
    print("[INFO] Initializing face tracker...")



    tracker = FaceTracker(
        max_age=args.max_age,
        min_hits=args.min_hits,
        embedding_gate=args.embedding_gate,
        weak_embedding_gate=args.weak_embedding_gate,
        iou_gate=args.iou_gate,
        strong_iou_gate=args.strong_iou_gate,
        max_motion_distance=args.max_motion_distance,
        max_assignment_cost=args.max_assignment_cost,
        embedding_alpha=args.embedding_alpha,
        velocity_alpha=args.velocity_alpha,
        bbox_alpha=args.bbox_alpha,
        max_pending_embeddings=args.max_pending_embeddings,
    )

    
    print("[INFO] Loading identity database...")

    identity_db = IdentityManager(
        database_path=args.database,
        threshold=args.match_threshold,
        max_samples=args.max_samples,
        ambiguity_margin=args.ambiguity_margin,
        update_margin=args.update_margin,
    )

    print(
        f"[INFO] Existing identities: "
        f"{len(identity_db.identities)}"
    )

    # ---------------------------------------------------------
    # 3. Open video or webcam
    # ---------------------------------------------------------

    if str(args.input).isdigit():
        cap = cv2.VideoCapture(int(args.input))
    else:
        cap = cv2.VideoCapture(args.input)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open input video: {args.input}"
        )

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(
            "Could not determine input video dimensions"
        )

    print(
        f"[INFO] Input resolution: {width}x{height}"
    )

    print(
        f"[INFO] Source FPS: {source_fps:.2f}"
    )

    # ---------------------------------------------------------
    # 4. Initialize output video writer
    # ---------------------------------------------------------

    out_path = Path(args.output)

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()

        raise RuntimeError(
            f"Could not create output video: {out_path}"
        )

    # ---------------------------------------------------------
    # 5. Processing variables
    # ---------------------------------------------------------

    frame_index = 0

    start = time.perf_counter()

    # Prevent retrying ambiguous identity matches every frame.
    last_identity_attempt = {}

    # Identity statistics.
    new_identity_count = 0
    known_identity_matches = 0
    ambiguous_attempts = 0
    identity_attempts = 0

    total_detections = 0
    total_tracks = 0
    confirmed_tracks = 0

    # Retry an ambiguous identity after this many frames (from config).
    retry_interval = getattr(args, "retry_interval", 5)   

    # ---------------------------------------------------------
    # 6. Main video processing loop
    # ---------------------------------------------------------

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            # -------------------------------------------------
            # A. Face detection and embedding extraction
            # -------------------------------------------------

            detections = detector.infer(frame)
            total_detections += len(detections)
            # -------------------------------------------------
            # B. Multi-face tracking
            # -------------------------------------------------

            tracks = tracker.update(
                detections,
                frame_index
            )

            total_tracks += len(tracks)

            if frame_index < 20:
                print(
                    f"[DEBUG] Frame={frame_index} "
                    f"Detections={len(detections)} "
                    f"Tracks={len(tracks)}"
                )

                for tr in tracks.values():
                    print(
                        f"  Track={tr.track_id} "
                        f"Hits={tr.hits} "
                        f"Consecutive={getattr(tr, 'consecutive_hits', 'N/A')} "
                        f"Confirmed={getattr(tr, 'confirmed', 'N/A')} "
                        f"Pending={len(tr.pending_embeddings)}"
                    )


            # -------------------------------------------------
            # C. Long-term identity recognition
            # -------------------------------------------------
            for tr in tracks.values():

                # Process only faces detected in the current frame
                if tr.time_since_update != 0:
                    continue

                if tr.uid is not None:
                    continue

                if not tr.confirmed:
                    continue

                # -----------------------------------------
                # STAGE 2: ENROLLING
                # -----------------------------------------

                if tr.identity_status == "ENROLLING":

                    try:
                        embedding = tr.pending_identity_embedding

                        if embedding is not None:
                            uid = identity_db.enroll(embedding)

                            tr.uid = uid
                            tr.identity_status = "IDENTIFIED"
                            tr.pending_identity_embedding = None

                            new_identity_count += 1

                            print(
                                f"[NEW IDENTITY] Track: {tr.track_id} | "
                                f"UID: {uid}"
                            )

                    except (ValueError, TypeError) as exc:
                        print(
                            f"[WARNING] Enrollment failed for "
                            f"track {tr.track_id}: {exc}"
                        )

                    continue

                # -----------------------------------------
                # STAGE 1: UNKNOWN - COLLECT EMBEDDINGS
                # -----------------------------------------

                consecutive_hits = getattr(
                    tr, "consecutive_hits", tr.hits
                )

                pending = tr.pending_embeddings

                if (
                    consecutive_hits < args.enroll_observations
                    or len(pending) < args.enroll_observations
                ):
                    tr.identity_status = "UNKNOWN"
                    continue

                # Retry matching after configured interval
                last_attempt = last_identity_attempt.get(
                    tr.track_id, -retry_interval
                )

                if frame_index - last_attempt < retry_interval:
                    continue

                last_identity_attempt[tr.track_id] = frame_index

                try:
                    embeddings = np.asarray(
                        pending,
                        dtype=np.float32
                    )

                    if embeddings.ndim != 2:
                        continue

                    if not np.all(np.isfinite(embeddings)):
                        continue

                    # Average face embeddings
                    average_embedding = np.mean(
                        embeddings, axis=0
                    )

                    norm = np.linalg.norm(average_embedding)

                    if norm < 1e-10:
                        continue

                    average_embedding /= norm

                    # -----------------------------------------
                    # SEARCH EXISTING IDENTITY DATABASE
                    # -----------------------------------------

                    uid, score = identity_db.match(
                        average_embedding
                    )

                    identity_attempts += 1

                    # MATCH FOUND
                    if uid is not None:

                        tr.uid = uid
                        tr.identity_status = "IDENTIFIED"

                        known_identity_matches += 1

                        print(
                            f"[RE-IDENTIFIED] Track: {tr.track_id} | "
                            f"UID: {uid} | Similarity: {score:.3f}"
                        )

                    # NO MATCH: START ENROLLMENT
                    elif score < identity_db.threshold:

                        tr.identity_status = "ENROLLING"

                        tr.pending_identity_embedding = (
                            average_embedding.copy()
                        )

                        print(
                            f"[ENROLLING] Track: {tr.track_id} | "
                            f"Similarity: {score:.3f}"
                        )

                    # AMBIGUOUS MATCH: WAIT FOR MORE OBSERVATIONS
                    else:

                        tr.identity_status = "UNKNOWN"
                        ambiguous_attempts += 1

                        print(
                            f"[AMBIGUOUS] Track: {tr.track_id} | "
                            f"Score: {score:.3f} | Retrying..."
                        )

                except (ValueError, TypeError) as exc:

                    print(
                        f"[WARNING] Identity processing failed "
                        f"for track {tr.track_id}: {exc}"
                    )

            # -------------------------------------------------
            # D. Draw bounding boxes and identity labels
            # -------------------------------------------------

            for tr in tracks.values():
                # Keep the last known bounding box visible briefly.
                missed_frames = frame_index - tr.last_frame

                if missed_frames > 3:
                    continue
                x1, y1, x2, y2 = map(
                    int,
                    tr.bbox
                )

                # Clamp coordinates to image dimensions.
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))

                if x2 <= x1 or y2 <= y1:
                    continue

                if tr.uid is not None:

                    label = tr.uid
                    color = (40, 190, 40)

                elif tr.identity_status == "ENROLLING":

                    label = "ENROLLING"
                    color = (255, 150, 0)

                else:

                    label = "UNKNOWN"
                    color = (0, 190, 255)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Draw label background.
                label_y = max(0, y1 - 26)

                cv2.rectangle(
                    frame,
                    (x1, label_y),
                    (min(width - 1, x1 + 250), y1),
                    color,
                    -1
                )

                cv2.putText(
                    frame,
                    label,
                    (x1 + 5, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )

            # -------------------------------------------------
            # E. Calculate processing FPS
            # -------------------------------------------------

            elapsed = max(
                time.perf_counter() - start,
                1e-9
            )

            processing_fps = (
                (frame_index + 1) / elapsed
            )

            cv2.putText(
                frame,
                f"Processing FPS: {processing_fps:.2f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            # -------------------------------------------------
            # F. Write annotated frame
            # -------------------------------------------------

            writer.write(frame)

            frame_index += 1

            # Stop after requested number of frames.
            if args.max_frames and frame_index >= args.max_frames:
                break

            # Print progress.
            if frame_index % 100 == 0:

                print(
                    f"Processed {frame_index}/"
                    f"{total_frames or '?'} frames | "
                    f"FPS: {processing_fps:.2f} | "
                    f"Identities: "
                    f"{len(identity_db.identities)}"
                )

    finally:

        # -----------------------------------------------------
        # 7. Release resources
        # -----------------------------------------------------

        cap.release()
        writer.release()

        identity_db.save()

    # ---------------------------------------------------------
    # 8. Final performance statistics
    # ---------------------------------------------------------

    elapsed = max(
        time.perf_counter() - start,
        1e-9
    )

    measured_fps = frame_index / elapsed

    # ---------------------------------------------------------
    # 9. Generate benchmark report
    # ---------------------------------------------------------

    report = {

        "input": str(args.input),

        "output": str(out_path),

        "frames_processed": frame_index,

        "source_fps": round(source_fps, 3),

        "processing_fps": round(measured_fps, 3),

        "elapsed_seconds": round(elapsed, 3),

        "identity_statistics": {

            "unique_identities_in_database": (
                len(identity_db.identities)
            ),

            "new_identity_enrollments": (
                new_identity_count
            ),

            "known_identity_matches": (
                known_identity_matches
            ),

            "ambiguous_matches": (
                ambiguous_attempts
            ),

            "total_identity_attempts": (
                identity_attempts
            ),

            "gallery_statistics": (
                identity_db.get_statistics()
            )
        },

        "hardware": {

            "platform": platform.platform(),

            "processor": (
                platform.processor()
                or "Not reported by OS"
            ),

            "logical_cpu_count": os.cpu_count(),

            "ram_gb": (
                args.ram_gb
                if args.ram_gb
                else "Please record manually"
            )
        },

        "inference": {

            "selected_device": detector.device,

            "onnx_providers": detector.providers
        },

        "settings": {

            "det_size": args.det_size,

            "det_thresh": args.det_thresh,

            "match_threshold": args.match_threshold,

            "enroll_observations": (
                args.enroll_observations
            ),

            "max_age_frames": args.max_age
        }
    }

    report_path = Path(args.report)

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    # ---------------------------------------------------------
    # 10. Display final results
    # ---------------------------------------------------------

    print("\n========== PROCESSING COMPLETED ==========")

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    print(f"\nSaved annotated video: {out_path}")

    print(f"Saved benchmark report: {report_path}")
