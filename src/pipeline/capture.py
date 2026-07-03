"""OpenCV camera capture loop.

Owns the live video capture lifecycle: opening the device/stream, reading
frames at a bounded FPS, resizing, and reconnecting on drop. Nothing in this
module may perform network I/O beyond what OpenCV itself does to read an
RTSP/HTTP stream URL handed to it by configuration.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.config import CameraConfig

logger = logging.getLogger(__name__)

_RECONNECT_BACKOFF_SECONDS = 1.0
_MAX_RECONNECT_ATTEMPTS = 5


class CameraError(Exception):
    """Base class for camera capture failures."""


class CameraUnavailableError(CameraError):
    """Raised when the camera/stream cannot be opened after all retries."""


@dataclass(frozen=True, slots=True)
class Frame:
    """A single captured, resized video frame."""

    image_bgr: np.ndarray
    timestamp: float
    frame_index: int


class CameraStream:
    """Manages the lifecycle of a `cv2.VideoCapture` device or stream URL.

    Frame-read failures degrade gracefully (skip frame, log a warning, try a
    bounded number of reconnects) rather than raising into the render loop —
    only a fully exhausted reconnect budget raises `CameraUnavailableError`.
    """

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._capture: cv2.VideoCapture | None = None
        self._frame_index = 0
        self._min_frame_interval = 1.0 / config.fps_limit if config.fps_limit > 0 else 0.0
        self._last_read_time = 0.0

    def open(self) -> None:
        """Open (or reopen) the underlying capture device."""
        self._release()
        capture = cv2.VideoCapture(self._config.source)
        if not capture.isOpened():
            capture.release()
            raise CameraUnavailableError(
                f"Could not open camera source: {self._config.source!r}"
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
        self._capture = capture
        logger.info("Camera stream opened: source=%r", self._config.source)

    def _release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _reconnect(self) -> bool:
        for attempt in range(1, _MAX_RECONNECT_ATTEMPTS + 1):
            logger.warning(
                "Attempting camera reconnect %d/%d for source=%r",
                attempt,
                _MAX_RECONNECT_ATTEMPTS,
                self._config.source,
            )
            try:
                self.open()
                return True
            except CameraUnavailableError:
                time.sleep(_RECONNECT_BACKOFF_SECONDS * attempt)
        return False

    def _throttle(self) -> None:
        if self._min_frame_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_read_time
        remaining = self._min_frame_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def read(self) -> Frame | None:
        """Read and resize the next frame, or `None` on a recoverable failure.

        Returns `None` when a single frame read fails but the stream may
        still recover (caller should just skip rendering that tick). Raises
        `CameraUnavailableError` only when reconnect attempts are exhausted.
        """
        if self._capture is None:
            self.open()

        self._throttle()
        assert self._capture is not None
        ok, frame = self._capture.read()

        if not ok or frame is None:
            logger.warning("Frame read failed for source=%r; attempting reconnect", self._config.source)
            if not self._reconnect():
                raise CameraUnavailableError(
                    f"Camera source {self._config.source!r} did not recover after "
                    f"{_MAX_RECONNECT_ATTEMPTS} reconnect attempts"
                )
            return None

        if frame.shape[1] != self._config.frame_width or frame.shape[0] != self._config.frame_height:
            frame = cv2.resize(frame, (self._config.frame_width, self._config.frame_height))

        self._last_read_time = time.monotonic()
        result = Frame(image_bgr=frame, timestamp=self._last_read_time, frame_index=self._frame_index)
        self._frame_index += 1
        return result

    def close(self) -> None:
        self._release()
        logger.info("Camera stream closed: source=%r", self._config.source)

    def __enter__(self) -> "CameraStream":
        self.open()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
