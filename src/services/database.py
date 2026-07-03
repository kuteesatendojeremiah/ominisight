"""SQLite persistence layer for local identity profiles and OSINT cache.

Owns all data persistence for OmniSight. Must never import OpenCV, FAISS, or
touch camera devices — it only reads/writes rows and returns typed structures.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    faiss_id     INTEGER PRIMARY KEY,
    user_id      TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    notes        TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS osint_cache (
    image_hash    TEXT PRIMARY KEY,
    source_url    TEXT NOT NULL,
    match_score   REAL NOT NULL,
    thumbnail_b64 TEXT NOT NULL DEFAULT '',
    page_title    TEXT NOT NULL DEFAULT '',
    page_summary  TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_osint_cache_created_at ON osint_cache (created_at);
"""


class DatabaseError(Exception):
    """Raised when a persistence operation fails or is given invalid input."""


class ProfileNotFoundError(DatabaseError):
    """Raised when a lookup by `user_id` or `faiss_id` finds no matching row."""


@dataclass(frozen=True, slots=True)
class Profile:
    """A locally-enrolled identity, mapped 1:1 to a FAISS vector ID."""

    faiss_id: int
    user_id: str
    display_name: str
    notes: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class OsintCacheEntry:
    """A cached FaceCheck.ID + scraper enrichment result for a probe image."""

    image_hash: str
    source_url: str
    match_score: float
    thumbnail_b64: str
    page_title: str
    page_summary: str
    created_at: datetime


def _row_to_profile(row: sqlite3.Row) -> Profile:
    return Profile(
        faiss_id=row["faiss_id"],
        user_id=row["user_id"],
        display_name=row["display_name"],
        notes=row["notes"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_cache_entry(row: sqlite3.Row) -> OsintCacheEntry:
    return OsintCacheEntry(
        image_hash=row["image_hash"],
        source_url=row["source_url"],
        match_score=row["match_score"],
        thumbnail_b64=row["thumbnail_b64"],
        page_title=row["page_title"],
        page_summary=row["page_summary"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


class DatabaseService:
    """Thread-safe-ish wrapper around a single SQLite database file.

    Each public method opens and closes its own short-lived connection so the
    service is safe to share across the Streamlit rerun model without holding
    a long-lived connection open across reruns.
    """

    def __init__(self, database_path: Path) -> None:
        self._database_path = database_path
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._database_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except sqlite3.DatabaseError as exc:
            raise DatabaseError(f"Failed to initialize schema at {self._database_path}") from exc

    def add_profile(
        self, faiss_id: int, user_id: str, display_name: str, notes: str = ""
    ) -> Profile:
        created_at = datetime.now(timezone.utc)
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO profiles (faiss_id, user_id, display_name, notes, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (faiss_id, user_id, display_name, notes, created_at.isoformat()),
                )
        except sqlite3.IntegrityError as exc:
            raise DatabaseError(
                f"Profile with faiss_id={faiss_id} or user_id={user_id!r} already exists"
            ) from exc
        except sqlite3.DatabaseError as exc:
            raise DatabaseError(f"Failed to insert profile for user_id={user_id!r}") from exc

        return Profile(
            faiss_id=faiss_id,
            user_id=user_id,
            display_name=display_name,
            notes=notes,
            created_at=created_at,
        )

    def get_profile_by_faiss_id(self, faiss_id: int) -> Profile | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM profiles WHERE faiss_id = ?", (faiss_id,)
            ).fetchone()
        return _row_to_profile(row) if row is not None else None

    def get_profile_by_user_id(self, user_id: str) -> Profile | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
        return _row_to_profile(row) if row is not None else None

    def require_profile_by_faiss_id(self, faiss_id: int) -> Profile:
        profile = self.get_profile_by_faiss_id(faiss_id)
        if profile is None:
            raise ProfileNotFoundError(f"No profile mapped to faiss_id={faiss_id}")
        return profile

    def list_profiles(self) -> list[Profile]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM profiles ORDER BY created_at ASC").fetchall()
        return [_row_to_profile(row) for row in rows]

    def delete_profile(self, user_id: str) -> None:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM profiles WHERE user_id = ?", (user_id,))
        if cursor.rowcount == 0:
            raise ProfileNotFoundError(f"No profile found for user_id={user_id!r}")

    def next_faiss_id(self) -> int:
        """Return the next free FAISS vector ID (max existing id + 1, or 0)."""
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(faiss_id) AS max_id FROM profiles").fetchone()
        max_id = row["max_id"]
        return 0 if max_id is None else int(max_id) + 1

    def cache_osint_result(
        self,
        image_hash: str,
        source_url: str,
        match_score: float,
        thumbnail_b64: str = "",
        page_title: str = "",
        page_summary: str = "",
    ) -> OsintCacheEntry:
        created_at = datetime.now(timezone.utc)
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO osint_cache
                        (image_hash, source_url, match_score, thumbnail_b64,
                         page_title, page_summary, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(image_hash) DO UPDATE SET
                        source_url = excluded.source_url,
                        match_score = excluded.match_score,
                        thumbnail_b64 = excluded.thumbnail_b64,
                        page_title = excluded.page_title,
                        page_summary = excluded.page_summary,
                        created_at = excluded.created_at
                    """,
                    (
                        image_hash,
                        source_url,
                        match_score,
                        thumbnail_b64,
                        page_title,
                        page_summary,
                        created_at.isoformat(),
                    ),
                )
        except sqlite3.DatabaseError as exc:
            raise DatabaseError(f"Failed to cache OSINT result for hash={image_hash!r}") from exc

        return OsintCacheEntry(
            image_hash=image_hash,
            source_url=source_url,
            match_score=match_score,
            thumbnail_b64=thumbnail_b64,
            page_title=page_title,
            page_summary=page_summary,
            created_at=created_at,
        )

    def get_cached_osint_result(self, image_hash: str) -> OsintCacheEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM osint_cache WHERE image_hash = ?", (image_hash,)
            ).fetchone()
        return _row_to_cache_entry(row) if row is not None else None

    def clear_osint_cache(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM osint_cache")
