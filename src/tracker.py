#tracker.py

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from scipy.optimize import linear_sum_assignment
from .utils import normalize, cosine_similarity, box_iou


@dataclass
class Track:
    """
    Represents one person's face across consecutive video frames.
    track_id:
        Temporary ID maintained by the tracker.
    uid:
        Long-term identity assigned by IdentityManager.
    bbox:
        Current bounding box [x1, y1, x2, y2].
    velocity:
        Estimated movement of the bounding-box center per frame.
    """

    track_id: int
    bbox: np.ndarray
    embedding: np.ndarray
    last_frame: int

    hits: int = 1
    uid: Optional[str] = None
    identity_status: str = "UNKNOWN"

    pending_embeddings: list = field(default_factory=list)

    velocity: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float32)
    )

    consecutive_hits: int = 1
    time_since_update: int = 0
    age: int = 1
    confirmed: bool = False

    @property
    def state(self):
        if self.time_since_update == 0:
            return "confirmed" if self.confirmed else "tentative"
        return "lost"


class FaceTracker:
    """
    Appearance + motion-based multi-face tracker.

    Features:
        1. Cosine similarity for face appearance.
        2. IoU for bounding-box overlap.
        3. Motion prediction using estimated center velocity.
        4. Hungarian algorithm for global assignment.
        5. Gating to reject invalid assignments.
        6. Track expiration after max_age frames.
        7. Embedding smoothing.

    Note:
        track_id is temporary.
        UID is the persistent identity assigned by IdentityManager.
    """

    def __init__(
        self,
        max_age: int = 60,
        min_hits: int = 3,
        embedding_gate: float = 0.35,
        weak_embedding_gate: float = 0.15,
        iou_gate: float = 0.05,
        strong_iou_gate: float = 0.30,
        max_motion_distance: float = 2.5,
        max_assignment_cost: float = 0.75,
        embedding_alpha: float = 0.80,
        velocity_alpha: float = 0.70,
        bbox_alpha: float = 0.35,
        max_pending_embeddings: int = 12,
    ):

        self.max_age = max_age
        self.min_hits = min_hits

        self.embedding_gate = embedding_gate
        self.weak_embedding_gate = weak_embedding_gate

        self.iou_gate = iou_gate
        self.strong_iou_gate = strong_iou_gate

        self.max_motion_distance = max_motion_distance
        self.max_assignment_cost = max_assignment_cost

        self.embedding_alpha = embedding_alpha
        self.velocity_alpha = velocity_alpha
        self.bbox_alpha = bbox_alpha

        self.max_pending_embeddings = max_pending_embeddings

        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    # ---------------------------------------------------------
    # Bounding box utilities
    # ---------------------------------------------------------

    @staticmethod
    def _center(bbox: np.ndarray) -> np.ndarray:

        x1, y1, x2, y2 = bbox

        return np.array(
            [
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0
            ],
            dtype=np.float32
        )

    @staticmethod
    def _box_diagonal(bbox: np.ndarray) -> float:

        x1, y1, x2, y2 = bbox

        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)

        return float(np.sqrt(width ** 2 + height ** 2))

    @staticmethod
    def _validate_detection(det):

        if "bbox" not in det or "embedding" not in det:
            return False

        bbox = np.asarray(det["bbox"], dtype=np.float32)
        embedding = np.asarray(det["embedding"], dtype=np.float32)

        if bbox.shape != (4,):
            return False

        if embedding.ndim != 1 or embedding.size == 0:
            return False

        if not np.all(np.isfinite(bbox)):
            return False

        if not np.all(np.isfinite(embedding)):
            return False

        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return False

        if np.linalg.norm(embedding) < 1e-8:
            return False

        return True

    # ---------------------------------------------------------
    # Motion prediction
    # ---------------------------------------------------------

    def _predict_bbox(self, track: Track, frame_index: int):

        delta_frames = max(1, frame_index - track.last_frame)

        predicted_bbox = track.bbox.copy()

        displacement = track.velocity * delta_frames

        predicted_bbox[[0, 2]] += displacement[0]
        predicted_bbox[[1, 3]] += displacement[1]

        return predicted_bbox

    def _motion_distance(
        self,
        predicted_bbox: np.ndarray,
        detection_bbox: np.ndarray
    ) -> float:

        predicted_center = self._center(predicted_bbox)
        detection_center = self._center(detection_bbox)

        distance = np.linalg.norm(
            predicted_center - detection_center
        )

        scale = max(
            self._box_diagonal(predicted_bbox),
            self._box_diagonal(detection_bbox),
            1.0
        )

        return float(distance / scale)

    # ---------------------------------------------------------
    # Association cost
    # ---------------------------------------------------------

    def _calculate_cost(self, track, detection, frame_index):

        predicted_bbox = self._predict_bbox(
            track,
            frame_index
        )

        detection_bbox = np.asarray(
            detection["bbox"],
            dtype=np.float32
        )

        detection_embedding = normalize(
            detection["embedding"]
        )

        # 1. Appearance similarity
        similarity = float(
            cosine_similarity(
                track.embedding,
                detection_embedding
            )
        )

        similarity = float(np.clip(similarity, -1.0, 1.0))

        # Convert cosine similarity into a [0, 1] distance.
        appearance_cost = (1.0 - similarity) / 2.0

        # 2. Spatial overlap
        iou = float(
            box_iou(
                predicted_bbox,
                detection_bbox
            )
        )

        iou_cost = 1.0 - iou

        # 3. Motion distance
        motion_distance = self._motion_distance(
            predicted_bbox,
            detection_bbox
        )

        motion_cost = min(
            motion_distance / self.max_motion_distance,
            1.0
        )

        # -------------------------------------------------
        # Gating: reject implausible track-detection pairs
        # -------------------------------------------------

        appearance_match = (
            similarity >= self.embedding_gate
        )

        strong_spatial_match = (
            iou >= self.strong_iou_gate
            and similarity >= self.weak_embedding_gate
        )

        # weak_spatial_match = (
        #     iou >= self.iou_gate
        #     and motion_distance <= self.max_motion_distance * 0.5
        #     and similarity >= -0.05
        # )

        weak_spatial_match = (
            iou >= self.iou_gate
            and motion_distance <= self.max_motion_distance * 0.5
            and similarity >= self.weak_embedding_gate
        )

        motion_match = (
            motion_distance <= self.max_motion_distance
        )

        # A match requires sufficient appearance similarity
        # together with plausible motion, OR strong overlap
        # together with at least weak appearance similarity.
      
        valid_match = (
            (appearance_match and motion_match)
            or strong_spatial_match
            or weak_spatial_match
        )

        if not valid_match:
            return None

        # -------------------------------------------------
        # Combined assignment cost
        # -------------------------------------------------

        cost = (
            0.65 * appearance_cost
            + 0.25 * iou_cost
            + 0.10 * motion_cost
        )

        if cost > self.max_assignment_cost:
            return None

        return float(cost)

    # ---------------------------------------------------------
    # Main tracker update
    # ---------------------------------------------------------

    def update(self, detections, frame_index: int):

        # Validate incoming detections.
        valid_detections = [
            det for det in detections
            if self._validate_detection(det)
        ]

        track_ids = list(self.tracks.keys())
        # Update track age and missed-frame count.
        for track in self.tracks.values():
            track.age += 1
            if track.last_frame < frame_index:
                track.time_since_update = (
                    frame_index - track.last_frame
                )
        # -------------------------------------------------
        # Case 1: No existing tracks
        # -------------------------------------------------
        if not track_ids:
            for det in valid_detections:
                self._new_track(det, frame_index)
            self._expire(frame_index)
            return self.tracks

        # -------------------------------------------------
        # Case 2: No detections in current frame
        # -------------------------------------------------
        if not valid_detections:
            self._expire(frame_index)
            return self.tracks

        # -------------------------------------------------
        # Case 3: Build association cost matrix
        # -------------------------------------------------
        num_tracks = len(track_ids)
        num_detections = len(valid_detections)
        invalid_cost = 1e6
        cost_matrix = np.full(
            (num_tracks, num_detections),
            invalid_cost,
            dtype=np.float32
        )

        for i, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            for j, detection in enumerate(valid_detections):
                cost = self._calculate_cost(
                    track,
                    detection,
                    frame_index
                )

                if cost is not None:
                    cost_matrix[i, j] = cost

        # -------------------------------------------------
        # Case 4: Hungarian assignment
        # -------------------------------------------------
        rows, cols = linear_sum_assignment(cost_matrix)
        assigned_tracks = set()
        assigned_detections = set()
        for row, col in zip(rows, cols):
            cost = cost_matrix[row, col]
            # Important:
            # Hungarian algorithm can assign invalid pairs
            # when some rows/columns have no valid match.
            if cost >= invalid_cost:
                continue
            if cost > self.max_assignment_cost:
                continue
            track_id = track_ids[row]
            detection = valid_detections[col]
            track = self.tracks[track_id]
            self._update_track(
                track,
                detection,
                frame_index
            )

            assigned_tracks.add(track_id)
            assigned_detections.add(col)

        # -------------------------------------------------
        # Case 5: Create tracks for unmatched detections
        # -------------------------------------------------

        for detection_index, detection in enumerate(valid_detections):
            if detection_index not in assigned_detections:
                self._new_track(
                    detection,
                    frame_index
                )

        # -------------------------------------------------
        # Case 6: Expire old tracks
        # -------------------------------------------------
        self._expire(frame_index)
        return self.tracks

    # ---------------------------------------------------------
    # Update matched track
    # ---------------------------------------------------------

    def _update_track(
        self,
        track: Track,
        detection,
        frame_index: int
    ):
        new_bbox = np.asarray(
            detection["bbox"],
            dtype=np.float32
        )

        new_embedding = normalize(
            detection["embedding"]
        )
        # Calculate actual elapsed frames.
        delta_frames = max(
            1,
            frame_index - track.last_frame
        )

        # -------------------------------------------------
        # Update velocity
        # -------------------------------------------------

        old_center = self._center(track.bbox)
        new_center = self._center(new_bbox)
        observed_velocity = (
            new_center - old_center
        ) / delta_frames

        track.velocity = (
            self.velocity_alpha * track.velocity
            + (1.0 - self.velocity_alpha) * observed_velocity
        )

        # -------------------------------------------------
        # Update bounding box
        # -------------------------------------------------

        # Smooth bounding-box coordinates using EMA
        alpha = self.bbox_alpha

        track.bbox = (
            alpha * new_bbox
            + (1.0 - alpha) * track.bbox
        ).astype(np.float32)


        # -------------------------------------------------
        # Smooth face embedding
        # -------------------------------------------------

        smoothed_embedding = (
            self.embedding_alpha * track.embedding
            + (1.0 - self.embedding_alpha) * new_embedding
        )

        track.embedding = normalize(
            smoothed_embedding
        )

        # -------------------------------------------------
        # Update track metadata
        # -------------------------------------------------
        track.hits += 1
        if delta_frames == 1:
            track.consecutive_hits += 1
        else:
            track.consecutive_hits = 1
        track.time_since_update = 0
        if track.consecutive_hits >= self.min_hits:
            track.confirmed = True

        # Update the last successfully detected frame.
        track.last_frame = frame_index


        # Store observations for automatic enrolment.
        track.pending_embeddings.append(
            new_embedding.copy()
        )

        if len(track.pending_embeddings) > self.max_pending_embeddings:
            track.pending_embeddings.pop(0)

    # ---------------------------------------------------------
    # Create new track
    # ---------------------------------------------------------

    def _new_track(self, detection, frame_index):
        track_id = self.next_id
        self.next_id += 1
        bbox = np.asarray(
            detection["bbox"],
            dtype=np.float32
        )

        embedding = normalize(
            detection["embedding"]
        )

        track = Track(
            track_id=track_id,
            bbox=bbox.copy(),
            embedding=embedding.copy(),
            last_frame=frame_index,
            hits=1,
            pending_embeddings=[embedding.copy()],
            confirmed=(self.min_hits <= 1)
        )
        self.tracks[track_id] = track

    # ---------------------------------------------------------
    # Remove expired tracks
    # ---------------------------------------------------------

    def _expire(self, frame_index):
        expired_ids = []
        for track_id, track in self.tracks.items():
            missed_frames = (
                frame_index - track.last_frame
            )
            if missed_frames > self.max_age:
                expired_ids.append(track_id)

        for track_id in expired_ids:
            del self.tracks[track_id]

    # ---------------------------------------------------------
    # Reset tracker
    # ---------------------------------------------------------

    def reset(self):
        self.tracks.clear()
        self.next_id = 1

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    def get_statistics(self):

        total_tracks = len(self.tracks)

        confirmed_tracks = sum(
            1 for track in self.tracks.values()
            if track.confirmed
        )

        lost_tracks = sum(
            1 for track in self.tracks.values()
            if track.time_since_update > 0
        )

        return {
            "active_tracks": total_tracks,
            "confirmed_tracks": confirmed_tracks,
            "lost_tracks": lost_tracks,
            "next_track_id": self.next_id
        }
