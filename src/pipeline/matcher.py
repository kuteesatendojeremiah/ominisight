"""FAISS-backed vector similarity matcher for local identity resolution.

Owns the `IndexFlatL2`-based nearest-neighbor search used to decide whether a
live embedding matches a locally enrolled identity. FAISS integer IDs are
opaque here — resolving a matched `faiss_id` to a human identity is the
`services.database.DatabaseService` mapping table's job, never this module's.
Nothing here performs network I/O.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from src.config import FaceRecognitionConfig

logger = logging.getLogger(__name__)


class MatcherError(Exception):
    """Base class for FAISS matcher failures."""


class EmbeddingDimensionError(MatcherError):
    """Raised when an embedding's shape does not match the configured dimension."""


class UnknownIdentityException(MatcherError):
    """Raised when no enrolled vector lies within `MATCH_DISTANCE_THRESHOLD`."""


@dataclass(frozen=True, slots=True)
class MatchResult:
    """The nearest enrolled FAISS vector to a probe embedding."""

    faiss_id: int
    distance: float


class FaissMatcher:
    """Wraps a persisted `faiss.IndexIDMap(faiss.IndexFlatL2)` for 1:1 ID mapping.

    An `IndexIDMap` is used (rather than a bare `IndexFlatL2`) specifically so
    that enrolled vectors keep a stable integer ID across removals — the
    FAISS ID is the same value stored as `profiles.faiss_id` in SQLite.
    """

    def __init__(self, config: FaceRecognitionConfig, index_path: Path) -> None:
        self._config = config
        self._index_path = index_path
        self._match_distance_threshold = config.match_distance_threshold
        self._lock = threading.Lock()
        self._index = self._load_or_create_index()

    def _load_or_create_index(self) -> faiss.IndexIDMap:
        if self._index_path.exists():
            try:
                index = faiss.read_index(str(self._index_path))
                logger.info(
                    "Loaded FAISS index from %s (%d vectors)", self._index_path, index.ntotal
                )
                return index
            except RuntimeError:
                logger.warning(
                    "Failed to load FAISS index at %s; creating a fresh index",
                    self._index_path,
                    exc_info=True,
                )

        flat_index = faiss.IndexFlatL2(self._config.embedding_dimension)
        index = faiss.IndexIDMap(flat_index)
        logger.info(
            "Created new FAISS IndexFlatL2(dim=%d) at %s",
            self._config.embedding_dimension,
            self._index_path,
        )
        return index

    def _validate_embedding(self, embedding: np.ndarray) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self._config.embedding_dimension:
            raise EmbeddingDimensionError(
                f"Expected a {self._config.embedding_dimension}-d embedding, "
                f"got shape {vector.shape}"
            )
        return vector.reshape(1, -1)

    def add(self, embedding: np.ndarray, faiss_id: int) -> None:
        """Add `embedding` to the index under the caller-assigned `faiss_id`.

        `faiss_id` must be reserved beforehand (e.g. via
        `DatabaseService.next_faiss_id`) so the FAISS-side ID and the SQLite
        `profiles.faiss_id` mapping never drift apart.
        """
        vector = self._validate_embedding(embedding)
        ids = np.array([faiss_id], dtype=np.int64)
        with self._lock:
            self._index.add_with_ids(vector, ids)
        logger.info("Enrolled embedding under faiss_id=%d", faiss_id)

    def remove(self, faiss_id: int) -> None:
        with self._lock:
            removed = self._index.remove_ids(np.array([faiss_id], dtype=np.int64))
        if removed == 0:
            logger.warning("remove(): faiss_id=%d was not present in the index", faiss_id)

    def match(self, embedding: np.ndarray) -> MatchResult:
        """Return the nearest enrolled vector, or raise `UnknownIdentityException`.

        The threshold comparison uses the configured, named
        `MATCH_DISTANCE_THRESHOLD` (`self._match_distance_threshold`) rather
        than an inline magic number.
        """
        vector = self._validate_embedding(embedding)
        with self._lock:
            if self._index.ntotal == 0:
                raise UnknownIdentityException("FAISS index is empty; no enrolled identities")
            distances, ids = self._index.search(vector, k=1)

        best_id = int(ids[0][0])
        best_distance = float(distances[0][0])

        if best_id == -1 or best_distance > self._match_distance_threshold:
            raise UnknownIdentityException(
                f"No enrolled identity within threshold "
                f"(closest distance={best_distance:.4f}, "
                f"threshold={self._match_distance_threshold})"
            )

        return MatchResult(faiss_id=best_id, distance=best_distance)

    @property
    def ntotal(self) -> int:
        return self._index.ntotal

    def persist(self) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            faiss.write_index(self._index, str(self._index_path))
        logger.info("Persisted FAISS index to %s (%d vectors)", self._index_path, self._index.ntotal)
