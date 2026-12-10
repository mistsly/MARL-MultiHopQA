"""Asynchronous SearXNG retrieval with a persistent query cache."""

from abc import ABC, abstractmethod
import asyncio
from contextlib import closing
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sqlite3
import warnings
from weakref import WeakValueDictionary

import httpx


@dataclass
class SearchResult:
    observation: str
    raw_docs: list[dict] = field(default_factory=list)
    cache_hit: bool = False


class BaseRetriever(ABC):
    @abstractmethod
    async def search(self, query: str) -> str:
        """Return the observation for a single search."""

    async def search_with_docs(self, query: str) -> SearchResult:
        return SearchResult(await self.search(query))


class SearXNGRetriever(BaseRetriever):
    def __init__(
        self, *, base_url="http://127.0.0.1:8080/search", proxy=None,
        timeout_sec=10, max_concurrency=4, cache_db_path="data/cache/searxng_cache.sqlite",
        top_k=3, max_obs_tokens=350, tokenizer=None, max_attempts=3, transport=None,
    ):
        if min(timeout_sec, max_concurrency, top_k, max_obs_tokens, max_attempts) <= 0:
            raise ValueError("Timeout, concurrency, Top-K, token budget and attempts must be positive")
        self.base_url = base_url
        self.proxy = proxy
        self.timeout_sec = timeout_sec
        self.cache_db_path = Path(cache_db_path)
        self.top_k = top_k
        self.max_obs_tokens = max_obs_tokens
        self.tokenizer = tokenizer
        self.max_attempts = max_attempts
        self._transport = transport
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._query_locks = WeakValueDictionary()
        if tokenizer is None:
            warnings.warn("No local tokenizer: using a whitespace approximation for observations.",
                          RuntimeWarning, stacklevel=2)
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL").fetchone()
            connection.execute("""
                CREATE TABLE IF NOT EXISTS searxng_cache (
                    query_norm TEXT PRIMARY KEY,
                    raw_query TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def _connect(self):
        return sqlite3.connect(self.cache_db_path, timeout=self.timeout_sec)

    def _get(self, query_norm):
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT response_json FROM searxng_cache WHERE query_norm = ?", (query_norm,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def _put(self, query_norm, raw_query, results):
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT OR IGNORE INTO searxng_cache (query_norm, raw_query, response_json) "
                "VALUES (?, ?, ?)", (query_norm, raw_query, json.dumps(results, ensure_ascii=False))
            )
            # Concurrent writers return the same observation as future cache hits.
            payload = connection.execute(
                "SELECT response_json FROM searxng_cache WHERE query_norm = ?", (query_norm,)
            ).fetchone()[0]
        return json.loads(payload)

    async def _fetch(self, query):
        async with httpx.AsyncClient(
            proxy=self.proxy, timeout=self.timeout_sec, trust_env=False, transport=self._transport,
        ) as client:
            for attempt in range(self.max_attempts):
                try:
                    async with self._semaphore:
                        response = await asyncio.wait_for(
                            client.get(self.base_url, params={"q": query, "format": "json"}),
                            timeout=self.timeout_sec,
                        )
                    response.raise_for_status()
                    payload = response.json()
                    results = payload.get("results") if isinstance(payload, dict) else None
                    if not isinstance(results, list) or any(not isinstance(row, dict) for row in results):
                        raise ValueError("SearXNG JSON has no valid results list")
                    return results
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    if status not in {408, 429} and status < 500:
                        raise
                    if attempt + 1 == self.max_attempts:
                        raise
                except (httpx.RequestError, TimeoutError, ValueError):
                    if attempt + 1 == self.max_attempts:
                        raise
                await asyncio.sleep(0.25 * 2**attempt)

    def truncate(self, text: str) -> str:
        if self.tokenizer is None:
            words = re.finditer(r"\S+", text)
            cutoff = 0
            for index, word in enumerate(words):
                if index == self.max_obs_tokens:
                    return text[:cutoff]
                cutoff = word.end()
            return text
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= self.max_obs_tokens:
            return text
        end = self.max_obs_tokens
        while end:
            prefix = self.tokenizer.decode(tokens[:end], clean_up_tokenization_spaces=False)
            if text.startswith(prefix):
                roundtrip = self.tokenizer.encode(prefix, add_special_tokens=False)
                if len(roundtrip) <= self.max_obs_tokens:
                    return prefix
            end -= 1
        return ""

    def _format(self, results):
        docs = []
        for index, row in enumerate(results[:self.top_k], 1):
            title = " ".join(str(row.get("title") or "").split())
            snippet = " ".join(str(row.get("content") or row.get("snippet") or "").split())
            docs.append(f"[Doc {index}] Title: {title}\nSnippet: {snippet}")
        return "\n\n".join(docs) if docs else "[No search results]"

    async def search(self, query: str) -> str:
        return (await self.search_with_docs(query)).observation

    async def search_with_docs(self, query: str) -> SearchResult:
        query_norm = " ".join(query.lower().split())
        if not query_norm:
            return SearchResult(self.truncate("[Search Error: empty query]"))
        try:
            results = await asyncio.to_thread(self._get, query_norm)
            cache_hit = results is not None
            if results is None:
                lock = self._query_locks.setdefault(query_norm, asyncio.Lock())
                async with lock:
                    results = await asyncio.to_thread(self._get, query_norm)
                    cache_hit = results is not None
                    if results is None:
                        results = await self._fetch(" ".join(query.split()))
                        results = await asyncio.to_thread(self._put, query_norm, query, results)
            raw_docs = results[:self.top_k]
            return SearchResult(self.truncate(self._format(raw_docs)), raw_docs, cache_hit)
        except (httpx.HTTPError, TimeoutError, ValueError, sqlite3.Error) as exc:
            detail = str(exc) or type(exc).__name__
            return SearchResult(self.truncate(f"[Search Error: {detail}]"))
