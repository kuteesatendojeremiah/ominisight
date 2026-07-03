"""Asynchronous FaceCheck.ID OSINT API client.

Implements the public FaceCheck.ID face-search flow: upload an image to
`/api/upload_pic` to obtain an `id_search` token, then poll `/api/search`
until results are ready. Owns all network I/O for OSINT lookups — nothing
here may import OpenCV, FAISS, or touch camera devices.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import aiohttp

from src.config import FaceCheckConfig

logger = logging.getLogger(__name__)

_POLL_INTERVAL_SECONDS = 1.0


class OsintClientError(Exception):
    """Base class for all FaceCheck.ID client failures."""


class OsintNotConfiguredError(OsintClientError):
    """Raised when a search is attempted without a configured API token."""


class OsintApiError(OsintClientError):
    """Raised when FaceCheck.ID returns an explicit `error` field."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(f"{message} ({code})" if code else message)
        self.code = code


class OsintTimeoutError(OsintClientError):
    """Raised when polling exceeds the configured request timeout budget."""


@dataclass(frozen=True, slots=True)
class OsintProfile:
    """A single face-search match returned by FaceCheck.ID."""

    guid: str
    score: float
    source_url: str
    thumbnail_b64: str


class FaceCheckClient:
    """Thin async wrapper around the FaceCheck.ID REST API.

    A `aiohttp.ClientSession` is injected rather than created internally so
    the client stays unit-testable and so the Streamlit app can share one
    session across the lifetime of a run.
    """

    def __init__(self, session: aiohttp.ClientSession, config: FaceCheckConfig) -> None:
        self._session = session
        self._config = config

    @property
    def is_configured(self) -> bool:
        return bool(self._config.api_token) and self._config.api_token != "your_facecheck_api_token_here"

    def _headers(self) -> dict[str, str]:
        return {"accept": "application/json", "Authorization": self._config.api_token}

    async def search_face(
        self, image_bytes: bytes, filename: str = "probe.jpg", demo: bool = False
    ) -> list[OsintProfile]:
        """Upload `image_bytes` and poll until FaceCheck.ID returns matches.

        Raises `OsintNotConfiguredError`, `OsintApiError`, `OsintTimeoutError`,
        or `OsintClientError` (wrapping transport failures) on failure. Never
        propagates raw `aiohttp` exceptions to callers.
        """
        if not self.is_configured:
            raise OsintNotConfiguredError(
                "FACECHECK_API_TOKEN is not configured — cannot perform OSINT lookup"
            )

        search_id = await self._upload(image_bytes, filename)
        return await self._poll_for_results(search_id, demo=demo)

    async def _upload(self, image_bytes: bytes, filename: str) -> str:
        form = aiohttp.FormData()
        form.add_field("images", image_bytes, filename=filename, content_type="image/jpeg")

        url = f"{self._config.api_base_url}/upload_pic"
        try:
            async with self._session.post(
                url,
                data=form,
                headers=self._headers(),
                timeout=aiohttp.ClientTimeout(total=self._config.request_timeout_seconds),
            ) as response:
                payload = await response.json(content_type=None)
        except asyncio.TimeoutError as exc:
            raise OsintTimeoutError("Timed out uploading probe image to FaceCheck.ID") from exc
        except aiohttp.ClientError as exc:
            raise OsintClientError(f"Network error while uploading to FaceCheck.ID: {exc}") from exc

        if payload.get("error"):
            raise OsintApiError(payload["error"], payload.get("code"))

        search_id = payload.get("id_search")
        if not search_id:
            raise OsintApiError("FaceCheck.ID upload response did not include an id_search token")

        logger.info("FaceCheck.ID upload succeeded: %s", payload.get("message", ""))
        return search_id

    async def _poll_for_results(self, search_id: str, demo: bool) -> list[OsintProfile]:
        url = f"{self._config.api_base_url}/search"
        body = {
            "id_search": search_id,
            "with_progress": True,
            "status_only": False,
            "demo": demo,
        }
        deadline = asyncio.get_event_loop().time() + self._config.request_timeout_seconds

        while True:
            try:
                async with self._session.post(
                    url,
                    json=body,
                    headers=self._headers(),
                    timeout=aiohttp.ClientTimeout(total=self._config.request_timeout_seconds),
                ) as response:
                    payload = await response.json(content_type=None)
            except asyncio.TimeoutError as exc:
                raise OsintTimeoutError("Timed out polling FaceCheck.ID search results") from exc
            except aiohttp.ClientError as exc:
                raise OsintClientError(f"Network error while polling FaceCheck.ID: {exc}") from exc

            if payload.get("error"):
                raise OsintApiError(payload["error"], payload.get("code"))

            output = payload.get("output")
            if output:
                items = output.get("items", [])
                return self._parse_items(items)

            logger.debug(
                "FaceCheck.ID search in progress: %s%% (%s)",
                payload.get("progress", 0),
                payload.get("message", ""),
            )

            if asyncio.get_event_loop().time() >= deadline:
                raise OsintTimeoutError(
                    f"FaceCheck.ID search did not complete within "
                    f"{self._config.request_timeout_seconds}s"
                )
            await asyncio.sleep(_POLL_INTERVAL_SECONDS)

    def _parse_items(self, items: list[dict[str, object]]) -> list[OsintProfile]:
        profiles: list[OsintProfile] = []
        for item in items[: self._config.max_results]:
            try:
                profiles.append(
                    OsintProfile(
                        guid=str(item.get("guid", "")),
                        score=float(item.get("score", 0)),
                        source_url=str(item.get("url", "")),
                        thumbnail_b64=str(item.get("base64", "")),
                    )
                )
            except (TypeError, ValueError):
                logger.warning("Skipping malformed FaceCheck.ID result item: %r", item)
        return profiles


def search_face_sync(
    image_bytes: bytes, config: FaceCheckConfig, filename: str = "probe.jpg", demo: bool = False
) -> list[OsintProfile]:
    """Blocking convenience wrapper around `FaceCheckClient.search_face`.

    Spins up a dedicated event loop and `aiohttp.ClientSession` for a single
    lookup. Intended for callers (e.g. a background worker thread dispatched
    from the Streamlit UI) that cannot easily await a coroutine themselves.
    """

    async def _run() -> list[OsintProfile]:
        async with aiohttp.ClientSession() as session:
            client = FaceCheckClient(session, config)
            return await client.search_face(image_bytes, filename=filename, demo=demo)

    return asyncio.run(_run())
