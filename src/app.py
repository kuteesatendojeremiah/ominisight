"""OmniSight Streamlit dashboard.

The only module allowed to import Streamlit. Contains no business logic of
its own — it wires together `pipeline/` (camera, detection, matching) and
`services/` (database, OSINT client, scraper) and renders the UI. The live
camera loop and the OSINT/scrape fallback are decoupled via a background
thread pool so a slow OSINT lookup never blocks the next rendered frame.
"""

from __future__ import annotations

import hashlib
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import streamlit as st

from src.config import Config, get_config
from src.pipeline.capture import CameraStream, CameraUnavailableError, Frame
from src.pipeline.detector import FaceCrop, FaceDetector, NoFaceDetectedError
from src.pipeline.matcher import (
    EmbeddingDimensionError,
    FaissMatcher,
    MatchResult,
    UnknownIdentityException,
)
from src.services.database import DatabaseError, DatabaseService, Profile
from src.services.osint_client import (
    OsintApiError,
    OsintClientError,
    OsintNotConfiguredError,
    OsintProfile,
    OsintTimeoutError,
    search_face_sync,
)
from src.services.scraper import PageContext, PageScraper

logger = logging.getLogger(__name__)

_KNOWN_BOX_COLOR = (46, 204, 113)   # BGR green
_UNKNOWN_BOX_COLOR = (66, 133, 244)  # BGR amber-blue
_OSINT_WORKERS = 2


@dataclass(frozen=True, slots=True)
class EnrichedOsintResult:
    profile: OsintProfile
    context: PageContext | None


def _inject_dark_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #0e1117; color: #e6e6e6; }
        section[data-testid="stSidebar"] { background-color: #131722; }
        div[data-testid="stMetricValue"] { color: #58a6ff; }
        .omnisight-card {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .omnisight-badge-known {
            color: #2ecc71; font-weight: 600;
        }
        .omnisight-badge-unknown {
            color: #4285f4; font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _get_database(_config: Config) -> DatabaseService:
    return DatabaseService(_config.storage.database_path)


@st.cache_resource(show_spinner="Loading face detection models…")
def _get_detector(_config: Config) -> FaceDetector:
    return FaceDetector(_config.face_recognition)


@st.cache_resource(show_spinner=False)
def _get_matcher(_config: Config) -> FaissMatcher:
    return FaissMatcher(_config.face_recognition, _config.storage.faiss_index_path)


@st.cache_resource(show_spinner=False)
def _get_camera_stream(_config: Config) -> CameraStream:
    return CameraStream(_config.camera)


@st.cache_resource(show_spinner=False)
def _get_osint_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=_OSINT_WORKERS, thread_name_prefix="omnisight-osint")


@st.cache_resource(show_spinner=False)
def _get_scraper(_config: Config) -> PageScraper:
    return PageScraper(_config.scraper)


def _init_session_state() -> None:
    defaults: dict[str, object] = {
        "run_camera": False,
        "osint_pending": {},   # image_hash -> Future[list[OsintProfile]]
        "osint_results": {},   # image_hash -> list[EnrichedOsintResult] | "error" message (str)
        "active_osint_hash": None,
        "last_frame_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _hash_face_crop(face_crop: FaceCrop) -> str:
    ok, encoded = cv2.imencode(".jpg", face_crop.face_image_bgr)
    payload = encoded.tobytes() if ok else face_crop.embedding.tobytes()
    return hashlib.sha256(payload).hexdigest()


def _resolve_label(
    face: FaceCrop, matcher: FaissMatcher, db: DatabaseService
) -> tuple[str, tuple[int, int, int], Profile | None]:
    try:
        match: MatchResult = matcher.match(face.embedding)
    except UnknownIdentityException:
        return "Unknown", _UNKNOWN_BOX_COLOR, None

    profile = db.get_profile_by_faiss_id(match.faiss_id)
    if profile is None:
        logger.warning(
            "FAISS matched faiss_id=%d but no profile row exists for it", match.faiss_id
        )
        return "Unknown", _UNKNOWN_BOX_COLOR, None

    label = f"{profile.display_name} ({match.distance:.2f})"
    return label, _KNOWN_BOX_COLOR, profile


def _draw_annotations(image_bgr: np.ndarray, faces: list[FaceCrop], labels: list[str], colors: list[tuple[int, int, int]]) -> np.ndarray:
    annotated = image_bgr.copy()
    for face, label, color in zip(faces, labels, colors):
        box = face.bounding_box
        top_left = (box.x, box.y)
        bottom_right = (box.x + box.width, box.y + box.height)
        cv2.rectangle(annotated, top_left, bottom_right, color, 2)
        text_origin = (box.x, max(0, box.y - 10))
        cv2.putText(
            annotated, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
        )
    return annotated


def _dispatch_osint_lookup(
    image_hash: str, face_crop: FaceCrop, config: Config, executor: ThreadPoolExecutor
) -> None:
    already_pending = image_hash in st.session_state["osint_pending"]
    already_resolved = image_hash in st.session_state["osint_results"]
    if already_pending or already_resolved:
        return

    ok, encoded = cv2.imencode(".jpg", face_crop.face_image_bgr)
    if not ok:
        st.session_state["osint_results"][image_hash] = "Failed to encode face crop for OSINT lookup"
        return

    future = executor.submit(_run_osint_lookup, encoded.tobytes(), config)
    st.session_state["osint_pending"][image_hash] = future


def _run_osint_lookup(image_bytes: bytes, config: Config) -> list[EnrichedOsintResult] | str:
    """Runs on a background thread: OSINT search + best-effort scraping."""
    try:
        matches = search_face_sync(image_bytes, config.facecheck)
    except OsintNotConfiguredError:
        return "FaceCheck.ID API token is not configured."
    except OsintTimeoutError:
        return "FaceCheck.ID lookup timed out."
    except OsintApiError as exc:
        return f"FaceCheck.ID API error: {exc}"
    except OsintClientError as exc:
        return f"OSINT lookup failed: {exc}"

    if not matches:
        return []

    scraper = _get_scraper(config)
    enriched: list[EnrichedOsintResult] = []
    for match in matches:
        context = scraper.fetch_context(match.source_url) if match.source_url else None
        enriched.append(EnrichedOsintResult(profile=match, context=context))
    return enriched


def _poll_osint_futures(image_hash: str) -> None:
    future: Future | None = st.session_state["osint_pending"].get(image_hash)
    if future is not None and future.done():
        result = future.result()
        st.session_state["osint_results"][image_hash] = result
        del st.session_state["osint_pending"][image_hash]


def _persist_osint_cache(image_hash: str, config: Config, db: DatabaseService) -> None:
    result = st.session_state["osint_results"].get(image_hash)
    if not isinstance(result, list) or not result:
        return
    if db.get_cached_osint_result(image_hash) is not None:
        return
    top = result[0]
    db.cache_osint_result(
        image_hash=image_hash,
        source_url=top.profile.source_url,
        match_score=top.profile.score,
        thumbnail_b64=top.profile.thumbnail_b64,
        page_title=top.context.title if top.context else "",
        page_summary=top.context.summary if top.context else "",
    )


def _render_osint_panel(placeholder: st.delta_generator.DeltaGenerator) -> None:
    active_hash = st.session_state["active_osint_hash"]
    with placeholder.container():
        st.markdown("#### OSINT Context Panel")
        if active_hash is None:
            st.info("No unrecognized face is currently being investigated.")
            return

        if active_hash in st.session_state["osint_pending"]:
            st.warning("Searching FaceCheck.ID for this unrecognized face…")
            return

        result = st.session_state["osint_results"].get(active_hash)
        if result is None:
            st.info("Waiting to dispatch OSINT lookup…")
        elif isinstance(result, str):
            st.error(result)
        elif not result:
            st.info("No OSINT matches were found for this face.")
        else:
            for enriched in result:
                with st.container():
                    st.markdown('<div class="omnisight-card">', unsafe_allow_html=True)
                    cols = st.columns([1, 3])
                    with cols[0]:
                        if enriched.profile.thumbnail_b64:
                            st.image(
                                f"data:image/webp;base64,{enriched.profile.thumbnail_b64}",
                                use_container_width=True,
                            )
                    with cols[1]:
                        st.markdown(f"**Match score:** {enriched.profile.score:.0f}%")
                        if enriched.profile.source_url:
                            st.markdown(f"[{enriched.profile.source_url}]({enriched.profile.source_url})")
                        if enriched.context:
                            st.markdown(f"**{enriched.context.title}**")
                            if enriched.context.summary:
                                st.caption(enriched.context.summary)
                    st.markdown("</div>", unsafe_allow_html=True)


def _render_enrollment_sidebar(config: Config, detector: FaceDetector, matcher: FaissMatcher, db: DatabaseService) -> None:
    st.sidebar.header("Enroll a New Identity")
    display_name = st.sidebar.text_input("Display name", key="enroll_name")
    snapshot = st.sidebar.camera_input("Capture a clear, front-facing photo", key="enroll_snapshot")

    if st.sidebar.button("Enroll", disabled=not (display_name and snapshot)):
        image_bytes = np.frombuffer(snapshot.getvalue(), dtype=np.uint8)
        image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        try:
            face = detector.require_single_face(image_bgr)
        except NoFaceDetectedError:
            st.sidebar.error("No face was detected in the captured photo. Please try again.")
        else:
            faiss_id = db.next_faiss_id()
            user_id = f"user_{faiss_id:06d}"
            try:
                matcher.add(face.embedding, faiss_id)
                db.add_profile(faiss_id=faiss_id, user_id=user_id, display_name=display_name)
                matcher.persist()
            except (EmbeddingDimensionError, DatabaseError, OSError) as exc:
                logger.exception("Enrollment failed")
                st.sidebar.error(f"Enrollment failed: {exc}")
            else:
                st.sidebar.success(f"Enrolled {display_name!r} as {user_id}")

    st.sidebar.divider()
    st.sidebar.header("Enrolled Identities")
    profiles = db.list_profiles()
    if not profiles:
        st.sidebar.caption("No identities enrolled yet.")
    for profile in profiles:
        cols = st.sidebar.columns([3, 1])
        cols[0].write(f"**{profile.display_name}**  \n`{profile.user_id}`")
        if cols[1].button("🗑", key=f"delete_{profile.user_id}"):
            matcher.remove(profile.faiss_id)
            db.delete_profile(profile.user_id)
            matcher.persist()
            st.rerun()

    st.sidebar.divider()
    st.sidebar.header("Runtime Settings")
    st.sidebar.caption(f"Camera source: `{config.camera.source}`")
    st.sidebar.caption(f"Detector backend: `{config.face_recognition.detector_backend}`")
    st.sidebar.caption(f"Recognition model: `{config.face_recognition.recognition_model}`")
    st.sidebar.caption(f"Match threshold: `{config.face_recognition.match_distance_threshold}`")
    st.sidebar.caption(
        "FaceCheck.ID: "
        + ("configured ✅" if config.facecheck.api_token and config.facecheck.api_token != "your_facecheck_api_token_here" else "not configured ⚠️")
    )


def _process_frame(
    frame: Frame,
    config: Config,
    detector: FaceDetector,
    matcher: FaissMatcher,
    db: DatabaseService,
    executor: ThreadPoolExecutor,
) -> np.ndarray:
    faces = detector.detect_faces(frame.image_bgr)
    labels: list[str] = []
    colors: list[tuple[int, int, int]] = []
    latest_unknown_hash: str | None = None

    for face in faces:
        label, color, _profile = _resolve_label(face, matcher, db)
        labels.append(label)
        colors.append(color)

        if label == "Unknown":
            image_hash = _hash_face_crop(face)
            latest_unknown_hash = image_hash
            cached = db.get_cached_osint_result(image_hash)
            if cached is not None and image_hash not in st.session_state["osint_results"]:
                st.session_state["osint_results"][image_hash] = [
                    EnrichedOsintResult(
                        profile=OsintProfile(
                            guid="", score=cached.match_score,
                            source_url=cached.source_url, thumbnail_b64=cached.thumbnail_b64,
                        ),
                        context=PageContext(
                            url=cached.source_url, title=cached.page_title, summary=cached.page_summary
                        ) if cached.page_title else None,
                    )
                ]
            else:
                _dispatch_osint_lookup(image_hash, face, config, executor)

    if latest_unknown_hash is not None:
        st.session_state["active_osint_hash"] = latest_unknown_hash
        _poll_osint_futures(latest_unknown_hash)
        _persist_osint_cache(latest_unknown_hash, config, db)

    return _draw_annotations(frame.image_bgr, faces, labels, colors)


def main() -> None:
    config = get_config()
    st.set_page_config(page_title="OmniSight", page_icon="🛰️", layout="wide")
    _inject_dark_theme()
    _init_session_state()

    db = _get_database(config)
    matcher = _get_matcher(config)
    detector = _get_detector(config)
    executor = _get_osint_executor()

    st.title("🛰️ OmniSight — Hybrid Identity Resolution")
    st.caption(
        "Live face matching against a local FAISS index, with automatic "
        "FaceCheck.ID OSINT fallback for unrecognized faces."
    )

    _render_enrollment_sidebar(config, detector, matcher, db)

    camera_col, osint_col = st.columns([2, 1])
    with camera_col:
        st.markdown("#### Live Camera Feed")
        start_col, stop_col = st.columns(2)
        if start_col.button("▶ Start", disabled=st.session_state["run_camera"], use_container_width=True):
            st.session_state["run_camera"] = True
            st.rerun()
        if stop_col.button("⏹ Stop", disabled=not st.session_state["run_camera"], use_container_width=True):
            st.session_state["run_camera"] = False
            st.rerun()
        frame_placeholder = st.empty()

    osint_placeholder = osint_col.empty()
    _render_osint_panel(osint_placeholder)

    if not st.session_state["run_camera"]:
        frame_placeholder.info("Camera is stopped. Click Start to begin live monitoring.")
        return

    stream = _get_camera_stream(config)
    while st.session_state["run_camera"]:
        try:
            frame = stream.read()
        except CameraUnavailableError as exc:
            st.session_state["run_camera"] = False
            st.session_state["last_frame_error"] = str(exc)
            frame_placeholder.error(str(exc))
            break

        if frame is None:
            continue

        annotated_bgr = _process_frame(frame, config, detector, matcher, db, executor)
        frame_placeholder.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), channels="RGB")
        _render_osint_panel(osint_placeholder)


if __name__ == "__main__":
    main()
