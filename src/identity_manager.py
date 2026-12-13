#identity_manager.py
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .utils import normalize, cosine_similarity


class IdentityManager:
    """
    Long-term face identity gallery.

    Each identity stores:
        - UID
        - Normalized prototype embedding
        - A limited collection of sample embeddings
        - First and last seen timestamps
        - Total observation count

    Responsibilities:
        1. Match a new face embedding against existing identities.
        2. Reject ambiguous matches.
        3. Enroll genuinely new identities.
        4. Update known identities conservatively.
    """

    def __init__(
        self,
        database_path: str,
        threshold: float = 0.42,
        max_samples: int = 20,
        ambiguity_margin: float = 0.05,
        update_margin: float = 0.03,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")

        if max_samples < 1:
            raise ValueError("max_samples must be at least 1")

        self.path = Path(database_path)
        self.threshold = threshold
        self.max_samples = max_samples
        self.ambiguity_margin = ambiguity_margin
        self.update_threshold = min(1.0, threshold + update_margin)

        self.identities: dict[str, dict] = {}

        self.load()

    # ---------------------------------------------------------
    # Utility methods
    # ---------------------------------------------------------

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _prepare_embedding(embedding: np.ndarray) -> np.ndarray:
        """
        Validate and normalize an input face embedding.
        """

        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)

        if emb.size == 0:
            raise ValueError("Embedding is empty")

        if not np.all(np.isfinite(emb)):
            raise ValueError("Embedding contains NaN or infinity")

        norm = np.linalg.norm(emb)

        if norm < 1e-10:
            raise ValueError("Embedding has zero magnitude")

        return normalize(emb).astype(np.float32)

    def _create_uid(self) -> str:
        """Generate a unique identity ID."""

        while True:
            uid = "UID-" + uuid.uuid4().hex[:8].upper()

            if uid not in self.identities:
                return uid

    # ---------------------------------------------------------
    # Database loading and saving
    # ---------------------------------------------------------

    def load(self):
        """
        Load the existing identity database.

        Invalid records are skipped instead of crashing the
        complete application.
        """

        if not self.path.exists():
            self.identities = {}
            return

        try:
            data = json.loads(
                self.path.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(
                f"Could not load identity database: {exc}"
            ) from exc

        records = data.get("identities", {})

        if not isinstance(records, dict):
            raise ValueError(
                "Invalid database format: identities must be a dictionary"
            )

        loaded = {}

        for uid, record in records.items():
            try:
                prototype = self._prepare_embedding(
                    record["prototype"]
                )

                raw_samples = record.get("samples", [])

                samples = []

                for sample in raw_samples:
                    sample_emb = self._prepare_embedding(sample)

                    if sample_emb.shape != prototype.shape:
                        continue

                    samples.append(sample_emb.tolist())

                # Ensure prototype is also represented in the gallery.
                if not samples:
                    samples = [prototype.tolist()]

                if len(samples) > self.max_samples:
                    samples = samples[-self.max_samples:]

                loaded[uid] = {
                    "prototype": prototype.tolist(),
                    "samples": samples,
                    "first_seen_utc": record.get(
                        "first_seen_utc", self._timestamp()
                    ),
                    "last_seen_utc": record.get(
                        "last_seen_utc",
                        record.get("first_seen_utc", self._timestamp())
                    ),
                    "observations": max(
                        1, int(record.get("observations", len(samples)))
                    ),
                }

            except (KeyError, TypeError, ValueError):
                print(f"[WARNING] Skipping invalid identity: {uid}")

        self.identities = loaded

    def save(self):
        """
        Save database safely using a temporary file.

        This reduces the chance of corrupting the JSON database
        if the application stops during a write.
        """

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        payload = {
            "identities": self.identities
        }

        temp_path = self.path.with_suffix(
            self.path.suffix + ".tmp"
        )

        temp_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8"
        )

        temp_path.replace(self.path)

    # ---------------------------------------------------------
    # Identity matching
    # ---------------------------------------------------------
    def _score_candidates(self, embedding: np.ndarray):

        candidates = []

        for uid, record in self.identities.items():

            samples = np.asarray(
                record.get("samples", []),
                dtype=np.float32
            )

            prototype = np.asarray(
                record["prototype"],
                dtype=np.float32
            )

            if prototype.shape != embedding.shape:
                continue

            # Include prototype and stored samples.
            gallery = [prototype]

            for sample in samples:
                if sample.shape == embedding.shape:
                    gallery.append(sample)

            similarities = [
                float(cosine_similarity(embedding, sample))
                for sample in gallery
            ]

            similarities = [
                score for score in similarities
                if np.isfinite(score)
            ]

            if not similarities:
                continue

            # Average the three highest similarity scores.
            top_scores = sorted(
                similarities,
                reverse=True
            )[:3]

            score = float(np.mean(top_scores))

            candidates.append((uid, score))

        candidates.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return candidates


    def match(self, embedding: np.ndarray):
        """
        Match an embedding against the identity gallery.

        Returns:
            (uid, score)

        uid is None when:
            - No identity reaches the threshold.
            - The best and second-best identities are too close.
        """

        emb = self._prepare_embedding(embedding)

        candidates = self._score_candidates(emb)

        if not candidates:
            return None, -1.0

        best_uid, best_score = candidates[0]

        # No sufficiently similar identity.
        if best_score < self.threshold:
            return None, best_score

        # Check whether two identities have very similar scores.
        if len(candidates) >= 2:

            second_score = candidates[1][1]

            score_difference = best_score - second_score

            if score_difference < self.ambiguity_margin:
                print(
                    "[WARNING] Ambiguous identity match:",
                    f"best={best_score:.3f},",
                    f"second={second_score:.3f}"
                )

                return None, best_score

        return best_uid, best_score

    # ---------------------------------------------------------
    # Identity enrollment
    # ---------------------------------------------------------

    def enroll(self, embedding: np.ndarray):
        """
        Create a new identity.

        Enrollment should receive a reliable embedding.
        Your video processor should collect multiple face
        observations before calling this method.
        """

        emb = self._prepare_embedding(embedding)

        uid = self._create_uid()

        now = self._timestamp()

        self.identities[uid] = {
            "prototype": emb.tolist(),
            "samples": [emb.tolist()],
            "first_seen_utc": now,
            "last_seen_utc": now,
            "observations": 1,
        }

        self.save()

        print(f"[ENROLLED] New identity created: {uid}")

        return uid

    # ---------------------------------------------------------
    # Update existing identity
    # ---------------------------------------------------------

    def update_identity(
        self,
        uid: str,
        embedding: np.ndarray
    ):
        """
        Update an existing identity with a new embedding.

        Updates are only allowed when the similarity is high
        enough to reduce the risk of gallery contamination.
        """

        if uid not in self.identities:
            raise KeyError(f"Unknown identity: {uid}")

        emb = self._prepare_embedding(embedding)

        record = self.identities[uid]

        prototype = np.asarray(
            record["prototype"],
            dtype=np.float32
        )

        if emb.shape != prototype.shape:
            raise ValueError(
                "Embedding dimension does not match identity prototype"
            )

        similarity = float(
            cosine_similarity(emb, prototype)
        )

        # Reject low-confidence updates.
        if similarity < self.update_threshold:
            print(
                f"[WARNING] Rejected gallery update for {uid}: "
                f"similarity={similarity:.3f}"
            )
            return False

        samples = record.get("samples", [])

        samples.append(emb.tolist())

        # Maintain a fixed-size rolling sample gallery.
        if len(samples) > self.max_samples:
            samples.pop(0)

        matrix = np.asarray(
            samples,
            dtype=np.float32
        )

        # Recalculate normalized prototype.
        new_prototype = self._prepare_embedding(
            matrix.mean(axis=0)
        )

        record["samples"] = samples
        record["prototype"] = new_prototype.tolist()
        record["observations"] = (
            int(record.get("observations", 0)) + 1
        )
        record["last_seen_utc"] = self._timestamp()

        self.save()

        return True

    # ---------------------------------------------------------
    # Main public method
    # ---------------------------------------------------------

    def identify_or_enroll(self, embedding: np.ndarray):
        """
        Identify an existing person or enroll a new person.

        Returns:
            uid, is_known, similarity_score

        is_known:
            True  -> Existing identity matched.
            False -> New identity enrolled.

        If the match is ambiguous, uid is None. The caller
        should retry with another reliable observation.
        """

        emb = self._prepare_embedding(embedding)

        uid, score = self.match(emb)

        # Ambiguous match: do not update or create an identity.
        if uid is None and score >= self.threshold:
            return None, False, score

        # Unknown person: enroll a new identity.
        if uid is None:
            new_uid = self.enroll(emb)

            return new_uid, False, score

        # Known person: conservatively update the gallery.
        self.update_identity(uid, emb)

        return uid, True, score

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    def get_statistics(self):
        """Return useful identity gallery statistics."""

        total_samples = sum(
            len(record.get("samples", []))
            for record in self.identities.values()
        )

        return {
            "total_identities": len(self.identities),
            "total_samples": total_samples,
            "max_samples_per_identity": self.max_samples,
            "match_threshold": self.threshold,
            "update_threshold": self.update_threshold,
            "ambiguity_margin": self.ambiguity_margin,
        }
