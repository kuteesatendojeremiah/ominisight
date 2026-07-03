"""Single source of truth for environment configuration.

No other module in this codebase may call `os.getenv` / `os.environ` — every
piece of runtime configuration is resolved here, validated once at import
time, and exposed via the immutable `CONFIG` singleton (or `get_config()`).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# The repository root is the parent of the `src/` package this file lives in.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(Exception):
    """Raised when required environment configuration is missing or invalid."""


def _load_dotenv_once() -> None:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        logger.warning(
            "No .env file found at %s — falling back to process environment "
            "variables and .env.example defaults where applicable.",
            env_path,
        )


def _resolve_path(raw: str) -> Path:
    """Resolve a possibly-relative path against the project root."""
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _get_str(name: str, default: str | None = None, required: bool = False) -> str:
    value = os.getenv(name, default)
    if required and not value:
        raise ConfigError(f"Missing required environment variable: {name}")
    return value or ""


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name}={raw!r} is not a valid integer") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name}={raw!r} is not a valid float") from exc


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_list(name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


def _resolve_camera_source(raw: str) -> int | str:
    """A camera source is either a local device index or an RTSP/HTTP URL."""
    try:
        return int(raw)
    except ValueError:
        return raw


@dataclass(frozen=True, slots=True)
class CameraConfig:
    source: int | str
    frame_width: int
    frame_height: int
    fps_limit: int


@dataclass(frozen=True, slots=True)
class StorageConfig:
    database_path: Path
    faiss_index_path: Path
    faces_dir: Path


@dataclass(frozen=True, slots=True)
class FaceRecognitionConfig:
    detector_backend: str
    recognition_model: str
    embedding_dimension: int
    match_distance_threshold: float


@dataclass(frozen=True, slots=True)
class FaceCheckConfig:
    api_token: str
    api_base_url: str
    request_timeout_seconds: int
    max_results: int


@dataclass(frozen=True, slots=True)
class ScraperConfig:
    request_timeout_seconds: int
    user_agent: str
    blocked_domains: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StreamlitConfig:
    server_port: int
    server_headless: bool


@dataclass(frozen=True, slots=True)
class Config:
    """Fully resolved, validated OmniSight runtime configuration."""

    camera: CameraConfig
    storage: StorageConfig
    face_recognition: FaceRecognitionConfig
    facecheck: FaceCheckConfig
    scraper: ScraperConfig
    streamlit: StreamlitConfig
    log_level: str

    def ensure_storage_dirs(self) -> None:
        """Create parent directories for all storage paths if missing."""
        self.storage.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage.faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage.faces_dir.mkdir(parents=True, exist_ok=True)


def _build_config() -> Config:
    _load_dotenv_once()

    camera = CameraConfig(
        source=_resolve_camera_source(_get_str("CAMERA_SOURCE", "0")),
        frame_width=_get_int("CAMERA_FRAME_WIDTH", 1280),
        frame_height=_get_int("CAMERA_FRAME_HEIGHT", 720),
        fps_limit=_get_int("CAMERA_FPS_LIMIT", 15),
    )

    storage = StorageConfig(
        database_path=_resolve_path(_get_str("DATABASE_PATH", "data/database.db")),
        faiss_index_path=_resolve_path(_get_str("FAISS_INDEX_PATH", "index/local_faiss.index")),
        faces_dir=_resolve_path(_get_str("FACES_DIR", "data/faces")),
    )

    face_recognition = FaceRecognitionConfig(
        detector_backend=_get_str("FACE_DETECTOR_BACKEND", "retinaface"),
        recognition_model=_get_str("FACE_RECOGNITION_MODEL", "ArcFace"),
        embedding_dimension=_get_int("EMBEDDING_DIMENSION", 512),
        match_distance_threshold=_get_float("MATCH_DISTANCE_THRESHOLD", 0.6),
    )
    if face_recognition.embedding_dimension <= 0:
        raise ConfigError("EMBEDDING_DIMENSION must be a positive integer")
    if face_recognition.match_distance_threshold <= 0:
        raise ConfigError("MATCH_DISTANCE_THRESHOLD must be a positive float")

    facecheck = FaceCheckConfig(
        api_token=_get_str("FACECHECK_API_TOKEN", ""),
        api_base_url=_get_str("FACECHECK_API_BASE_URL", "https://facecheck.id/api"),
        request_timeout_seconds=_get_int("FACECHECK_REQUEST_TIMEOUT_SECONDS", 20),
        max_results=_get_int("FACECHECK_MAX_RESULTS", 10),
    )
    if not facecheck.api_token or facecheck.api_token == "your_facecheck_api_token_here":
        logger.warning(
            "FACECHECK_API_TOKEN is not set — OSINT fallback lookups will be disabled "
            "until a real token is provided in .env."
        )

    scraper = ScraperConfig(
        request_timeout_seconds=_get_int("SCRAPER_REQUEST_TIMEOUT_SECONDS", 8),
        user_agent=_get_str("SCRAPER_USER_AGENT", "OmniSight-OSINT-Bot/1.0"),
        blocked_domains=_get_list(
            "SCRAPER_BLOCKED_DOMAINS", ("facebook.com", "instagram.com", "linkedin.com")
        ),
    )

    streamlit = StreamlitConfig(
        server_port=_get_int("STREAMLIT_SERVER_PORT", 8501),
        server_headless=_get_bool("STREAMLIT_SERVER_HEADLESS", True),
    )

    log_level = _get_str("LOG_LEVEL", "INFO").upper()
    if log_level not in logging._nameToLevel:  # noqa: SLF001 - validated lookup only
        raise ConfigError(f"LOG_LEVEL={log_level!r} is not a recognized logging level")

    config = Config(
        camera=camera,
        storage=storage,
        face_recognition=face_recognition,
        facecheck=facecheck,
        scraper=scraper,
        streamlit=streamlit,
        log_level=log_level,
    )
    config.ensure_storage_dirs()
    return config


_CONFIG: Config | None = None


def get_config(force_reload: bool = False) -> Config:
    """Return the process-wide `Config` singleton, building it on first use."""
    global _CONFIG
    if _CONFIG is None or force_reload:
        _CONFIG = _build_config()
        logging.basicConfig(level=_CONFIG.log_level)
    return _CONFIG


CONFIG = get_config()
