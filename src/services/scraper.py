"""Lightweight context-enrichment scraper for OSINT match source URLs.

Given a source URL returned by the FaceCheck.ID search, fetches the page and
extracts a human-readable title/summary so the dashboard can show more than
a bare link. Owns all HTTP/HTML I/O for enrichment — nothing here may import
OpenCV, FAISS, or touch camera devices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from src.config import ScraperConfig

logger = logging.getLogger(__name__)

_MAX_SUMMARY_LENGTH = 280


class ScraperError(Exception):
    """Base class for scraper failures."""


class BlockedDomainError(ScraperError):
    """Raised when the target URL's domain is on the configured blocklist."""


@dataclass(frozen=True, slots=True)
class PageContext:
    """Extracted human-readable context for a scraped source URL."""

    url: str
    title: str
    summary: str


def _domain_of(url: str) -> str:
    netloc = urlparse(url).netloc.lower()
    return netloc[4:] if netloc.startswith("www.") else netloc


def _is_blocked(url: str, blocked_domains: tuple[str, ...]) -> bool:
    domain = _domain_of(url)
    return any(domain == blocked or domain.endswith(f".{blocked}") for blocked in blocked_domains)


def _extract_title(soup: BeautifulSoup) -> str:
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        return h1.get_text(strip=True)
    return "Untitled page"


def _extract_summary(soup: BeautifulSoup) -> str:
    meta_description = soup.find("meta", attrs={"name": "description"})
    if meta_description and meta_description.get("content"):
        content = meta_description["content"].strip()
        return content[:_MAX_SUMMARY_LENGTH]

    og_description = soup.find("meta", attrs={"property": "og:description"})
    if og_description and og_description.get("content"):
        content = og_description["content"].strip()
        return content[:_MAX_SUMMARY_LENGTH]

    first_paragraph = soup.find("p")
    if first_paragraph and first_paragraph.get_text(strip=True):
        return first_paragraph.get_text(strip=True)[:_MAX_SUMMARY_LENGTH]

    return ""


class PageScraper:
    """Fetches OSINT match source pages and extracts lightweight context."""

    def __init__(self, config: ScraperConfig, session: requests.Session | None = None) -> None:
        self._config = config
        self._session = session or requests.Session()

    def fetch_context(self, url: str) -> PageContext | None:
        """Return `PageContext` for `url`, or `None` if it cannot be scraped.

        Never raises: blocked domains, timeouts, connection errors, and
        malformed HTML all degrade to a `None` return with a logged warning,
        since scraping is best-effort enrichment and must not break the
        OSINT results panel.
        """
        try:
            self._raise_if_blocked(url)
            response = self._session.get(
                url,
                headers={"User-Agent": self._config.user_agent},
                timeout=self._config.request_timeout_seconds,
            )
            response.raise_for_status()
        except BlockedDomainError as exc:
            logger.info("Skipping scrape of blocked domain: %s", exc)
            return None
        except requests.exceptions.Timeout:
            logger.warning("Timed out scraping %s", url)
            return None
        except requests.exceptions.ConnectionError:
            logger.warning("Connection error scraping %s", url)
            return None
        except requests.exceptions.RequestException as exc:
            logger.warning("Failed to scrape %s: %s", url, exc)
            return None

        try:
            soup = BeautifulSoup(response.content, "lxml")
        except Exception:
            logger.warning("Failed to parse HTML from %s", url, exc_info=True)
            return None

        return PageContext(url=url, title=_extract_title(soup), summary=_extract_summary(soup))

    def _raise_if_blocked(self, url: str) -> None:
        if _is_blocked(url, self._config.blocked_domains):
            raise BlockedDomainError(f"Domain {_domain_of(url)!r} is on the scraper blocklist")
