"""Face detection and embedding extraction.

Wraps DeepFace (RetinaFace detector backend + ArcFace recognition backbone,
per configuration) to turn a raw camera frame into zero or more `FaceCrop`
instances carrying a normalized crop, bounding box, and a 512-d embedding
ready for FAISS matching. Nothing here performs network I/O.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from deepface import DeepFace

from src.config import FaceRecognitionConfig

logger = logging.getLogger(__name__)

_MIN_DETECTION_CONFIDENCE = 0.5


class FaceDetectionError(Exception):
    """Base class for face detection/embedding extraction failures."""


class NoFaceDetectedError(FaceDetectionError):
    """Raised by callers that require at least one face and got none."""


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class FaceCrop:
    """A single detected face: its location, confidence, and embedding."""

    bounding_box: BoundingBox
    confidence: float
    embedding: np.ndarray  # shape (embedding_dimension,), dtype float32
    face_image_bgr: np.ndarray


class FaceDetector:
    """Detects faces in a BGR frame and extracts ArcFace embeddings.

    `image_bgr` inputs follow the same convention produced by
    `pipeline.capture.CameraStream` (OpenCV's native BGR channel order).
    """

    def __init__(self, config: FaceRecognitionConfig) -> None:
        self._config = config
        self._warm_up()

    def _warm_up(self) -> None:
        """Force DeepFace to build/load its detector + recognition models once.

        Avoids paying model-load latency on the first live video frame.
        """
        dummy_frame = np.zeros((160, 160, 3), dtype=np.uint8)
        try:
            DeepFace.represent(
                img_path=dummy_frame,
                model_name=self._config.recognition_model,
                detector_backend=self._config.detector_backend,
                enforce_detection=False,
                align=True,
            )
            logger.info(
                "FaceDetector warmed up: detector=%s model=%s",
                self._config.detector_backend,
                self._config.recognition_model,
            )
        except Exception:
            logger.warning("FaceDetector warm-up pass failed; will retry lazily", exc_info=True)

    def detect_faces(self, image_bgr: np.ndarray) -> list[FaceCrop]:
        """Detect all faces in `image_bgr` and return their embeddings.

        Never raises on "no face found" — returns an empty list instead, so
        the camera render loop can simply skip identity resolution for that
        frame. Detector/model-internal errors are caught and logged so a
        single bad frame cannot crash the capture loop.
        """
        try:
            representations = DeepFace.represent(
                img_path=image_bgr,
                model_name=self._config.recognition_model,
                detector_backend=self._config.detector_backend,
                enforce_detection=False,
                align=True,
            )
        except Exception:
            logger.warning("Face detection/embedding failed for current frame", exc_info=True)
            return []

        faces: list[FaceCrop] = []
        for representation in representations:
            confidence = float(representation.get("face_confidence", 0.0))
            if confidence < _MIN_DETECTION_CONFIDENCE:
                continue

            area = representation.get("facial_area", {})
            bbox = BoundingBox(
                x=int(area.get("x", 0)),
                y=int(area.get("y", 0)),
                width=int(area.get("w", 0)),
                height=int(area.get("h", 0)),
            )
            if bbox.width <= 0 or bbox.height <= 0:
                continue

            embedding = np.asarray(representation["embedding"], dtype=np.float32)
            if embedding.shape[0] != self._config.embedding_dimension:
                logger.warning(
                    "Embedding dimension mismatch: got %d, expected %d — skipping face",
                    embedding.shape[0],
                    self._config.embedding_dimension,
                )
                continue

            face_crop_bgr = self._safe_crop(image_bgr, bbox)
            faces.append(
                FaceCrop(
                    bounding_box=bbox,
                    confidence=confidence,
                    embedding=embedding,
                    face_image_bgr=face_crop_bgr,
                )
            )

        return faces

    @staticmethod
    def _safe_crop(image_bgr: np.ndarray, bbox: BoundingBox) -> np.ndarray:
        height, width = image_bgr.shape[:2]
        x0 = max(0, bbox.x)
        y0 = max(0, bbox.y)
        x1 = min(width, bbox.x + bbox.width)
        y1 = min(height, bbox.y + bbox.height)
        return image_bgr[y0:y1, x0:x1].copy()

    def require_single_face(self, image_bgr: np.ndarray) -> FaceCrop:
        """Used by enrollment flows that need exactly one clear face."""
        faces = self.detect_faces(image_bgr)
        if not faces:
            raise NoFaceDetectedError("No face detected in the provided image")
        return max(faces, key=lambda face: face.confidence)
