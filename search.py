from __future__ import annotations

from typing import Any, Protocol
from urllib.parse import urlparse

from ddgs import DDGS
from ddgs.exceptions import DDGSException
import trafilatura

import store


class SearchClient(Protocol):
    """Swappable web search and webpage extraction interface."""

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        ...

    def fetch_page(self, url: str, max_chars: int = 4000) -> dict[str, Any]:
        ...


class DDGSSearch:
    """DuckDuckGo (`ddgs`) search + `trafilatura` extraction with SQLite TTL caching."""

    def __init__(self, cache_ttl_s: int = 900) -> None:
        self._cache_ttl_s = cache_ttl_s

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        query = query.strip()
        if not query:
            return []
        max_results = max(1, min(int(max_results), 10))
        cache_key = f"{max_results}:{query.lower()}"
        cached = store.cache_get("search", cache_key)
        if cached is not None:
            return cached

        try:
            raw_results = DDGS().text(query, max_results=max_results) or []
        except DDGSException as exc:
            if "no results" in str(exc).lower():
                return []
            raise
        results = [
            {
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("href") or item.get("url") or "").strip(),
                "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
            }
            for item in raw_results
        ]
        store.cache_set("search", cache_key, results, ttl_seconds=self._cache_ttl_s)
        return results

    def fetch_page(self, url: str, max_chars: int = 4000) -> dict[str, Any]:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Unsupported or invalid URL: {url!r}")

        max_chars = max(500, min(int(max_chars), 12000))
        cache_key = f"{max_chars}:{url.strip()}"
        cached = store.cache_get("webpage", cache_key)
        if cached is not None:
            return cached

        downloaded = trafilatura.fetch_url(url.strip())
        if not downloaded:
            return {"url": url.strip(), "text": "", "error": "Failed to fetch webpage"}

        extracted = trafilatura.extract(
            downloaded,
            include_links=False,
            include_comments=False,
            favor_precision=True,
        ) or ""
        truncated = len(extracted) > max_chars
        payload = {
            "url": url.strip(),
            "text": extracted[:max_chars],
            "truncated": truncated,
        }
        store.cache_set("webpage", cache_key, payload, ttl_seconds=self._cache_ttl_s)
        return payload
