"""Asynchronous local BM25 and SearXNG retrieval."""

from abc import ABC, abstractmethod
import asyncio
from contextlib import closing
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sqlite3
from unicodedata import normalize
import warnings
from weakref import WeakValueDictionary

import httpx

ROOT = Path(__file__).resolve().parents[1]
WIKI_INDEX_PATH = Path("/dataset/yanluo/Wiki18-100w/tantivy_index")
ENGLISH_STOP_WORDS = frozenset("""
a an and are as at be been being but by did do does for from had has have he her him his
how i in into is it its me my of on or our she that the their them there these they this those
to us was we were what when where which who whom whose why will with would you your
""".split())


@dataclass
class SearchResult:
    observation: str
    raw_docs: list[dict] = field(default_factory=list)
    cache_hit: bool = False
    unresponsive_engines: tuple[str, ...] = ()


class BaseRetriever(ABC):
    @abstractmethod
    async def search(self, query: str) -> str:
        """Return the observation for a single search."""

    async def search_with_docs(self, query: str, *, doc_id_start: int = 1) -> SearchResult:
        if doc_id_start < 1:
            raise ValueError("doc_id_start must be positive")
        observation = await self.search(query)
        if doc_id_start != 1:
            observation = re.sub(r"(?m)^\[Doc (\d+)\]",
                                 lambda match: f"[Doc {int(match[1]) + doc_id_start - 1}]",
                                 observation)
        return SearchResult(observation)


class _RankedRetriever(BaseRetriever):
    def __init__(self, *, top_k, max_obs_tokens, tokenizer):
        if min(top_k, max_obs_tokens) <= 0:
            raise ValueError("Top-K and token budget must be positive")
        self.top_k = top_k
        self.max_obs_tokens = max_obs_tokens
        self.tokenizer = tokenizer
        if tokenizer is None:
            warnings.warn("No local tokenizer: using a whitespace approximation for observations.",
                          RuntimeWarning, stacklevel=3)

    def _token_count(self, text):
        if self.tokenizer is None:
            return len(text.split())
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def truncate(self, text: str, budget=None) -> str:
        budget = self.max_obs_tokens if budget is None else budget
        if self.tokenizer is None:
            words = re.finditer(r"\S+", text)
            cutoff = 0
            for index, word in enumerate(words):
                if index == budget:
                    return text[:cutoff]
                cutoff = word.end()
            return text
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= budget:
            return text
        end = budget
        while end:
            prefix = self.tokenizer.decode(tokens[:end], clean_up_tokenization_spaces=False)
            if text.startswith(prefix):
                roundtrip = self.tokenizer.encode(prefix, add_special_tokens=False)
                if len(roundtrip) <= budget:
                    return prefix
            end -= 1
        return ""

    def _result(self, results, doc_id_start, *, cache_hit=False, unresponsive_engines=()):
        raw_docs = [dict(doc, doc_id=index) for index, doc in enumerate(results[:self.top_k], doc_id_start)]
        prefix = ""
        if unresponsive_engines:
            prefix = f"[Search Degraded: {', '.join(unresponsive_engines)} unavailable]\n"
        if not raw_docs:
            return SearchResult(self.truncate(prefix + "[No search results]"), raw_docs,
                                cache_hit, unresponsive_engines)
        blocks = []
        for row in raw_docs:
            title = " ".join(str(row.get("title") or "").split())
            snippet = " ".join(str(row.get("content") or row.get("snippet") or "").split())
            blocks.append(f"[Doc {row['doc_id']}] Title: {title}\nSnippet: {snippet}")

        if self._token_count(prefix + "\n\n".join(blocks)) > self.max_obs_tokens:
            # Give each ranked result space, even when the first paragraph is long.
            available = max(0, self.max_obs_tokens - self._token_count(prefix)
                            - self._token_count("\n\n") * (len(blocks) - 1))
            for index, block in enumerate(blocks):
                blocks[index] = self.truncate(block, available // (len(blocks) - index))
                available -= self._token_count(blocks[index])
        observation = self.truncate(prefix + "\n\n".join(blocks))
        return SearchResult(observation, raw_docs, cache_hit, unresponsive_engines)

    async def search(self, query: str) -> str:
        return (await self.search_with_docs(query)).observation


class SearXNGRetriever(_RankedRetriever):
    def __init__(
        self, *, base_url="http://127.0.0.1:8080/search", proxy=None,
        timeout_sec=10, max_concurrency=4, cache_db_path="data/cache/searxng_cache.sqlite",
        top_k=3, max_obs_tokens=350, tokenizer=None, max_attempts=3, transport=None,
    ):
        super().__init__(top_k=top_k, max_obs_tokens=max_obs_tokens, tokenizer=tokenizer)
        if min(timeout_sec, max_concurrency, max_attempts) <= 0:
            raise ValueError("Timeout, concurrency and attempts must be positive")
        self.base_url = base_url
        self.proxy = proxy
        self.timeout_sec = timeout_sec
        self.cache_db_path = Path(cache_db_path)
        self.max_attempts = max_attempts
        self._transport = transport
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._query_locks = WeakValueDictionary()
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL").fetchone()
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'searxng_cache'"
            ).fetchone():
                # Historical entries have no engine-health metadata.
                connection.execute("ALTER TABLE searxng_cache RENAME TO searxng_cache_legacy_unverified")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS searxng_cache (
                    query_norm TEXT PRIMARY KEY,
                    raw_query TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            if version == 0:
                connection.execute("PRAGMA user_version=1")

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
                    engines = payload.get("unresponsive_engines") or []
                    if not isinstance(engines, list):
                        raise ValueError("SearXNG JSON has an invalid unresponsive_engines field")
                    unavailable = tuple(dict.fromkeys(
                        str(entry[0] if isinstance(entry, (tuple, list)) and entry else entry)
                        for entry in engines
                    ))
                    return results, unavailable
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

    async def search_with_docs(self, query: str, *, doc_id_start: int = 1) -> SearchResult:
        if doc_id_start < 1:
            raise ValueError("doc_id_start must be positive")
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
                        results, unavailable = await self._fetch(" ".join(query.split()))
                        if unavailable:
                            return self._result(results, doc_id_start, unresponsive_engines=unavailable)
                        results = await asyncio.to_thread(self._put, query_norm, query, results)
            return self._result(results, doc_id_start, cache_hit=cache_hit)
        except (httpx.HTTPError, TimeoutError, ValueError, sqlite3.Error) as exc:
            detail = str(exc) or type(exc).__name__
            return SearchResult(self.truncate(f"[Search Error: {detail}]"))


class LocalWikiRetriever(_RankedRetriever):
    """Read a disk Tantivy index. Each worker obtains its own searcher snapshot."""

    def __init__(self, *, index_path=WIKI_INDEX_PATH, top_k=3, max_obs_tokens=350, tokenizer=None):
        import tantivy

        super().__init__(top_k=top_k, max_obs_tokens=max_obs_tokens, tokenizer=tokenizer)
        path = Path(index_path)
        if not (path / "meta.json").is_file():
            raise FileNotFoundError(f"Wiki BM25 index absent at {path}. Build it with scripts/build_wiki_index.py.")
        self.index = tantivy.Index.open(str(path))

    def _lookup(self, query):
        # Treat user and model text as keywords, including literal Boolean words.
        words = re.findall(r"[^\W_]+", normalize("NFC", query.casefold()))
        if not words:
            return []
        keywords = [word for word in words if word not in ENGLISH_STOP_WORDS] or words
        terms = dict.fromkeys(form for word in keywords for form in
                              ((word,) if word.isascii() else (word, normalize("NFD", word))))
        parsed = self.index.parse_query(" ".join(terms), ["title", "content"])
        searcher = self.index.searcher()
        hits = searcher.search(parsed, limit=self.top_k, count=False).hits
        docs = []
        for score, address in hits:
            stored = searcher.doc(address)
            docs.append({"id": stored.get_first("id"), "title": stored.get_first("title"),
                         "content": stored.get_first("content"), "score": score})
        return docs

    async def search_with_docs(self, query: str, *, doc_id_start: int = 1) -> SearchResult:
        if doc_id_start < 1:
            raise ValueError("doc_id_start must be positive")
        docs = await asyncio.to_thread(self._lookup, query)
        return self._result(docs, doc_id_start)


def build_retriever(config, tokenizer):
    settings = config["retriever"]
    backend = settings.get("backend", "searxng")
    options = {key: settings[key] for key in ("top_k", "max_obs_tokens") if key in settings}
    if backend == "wiki_bm25":
        index_path = ROOT / config.get("wiki_bm25", {}).get("index_path", WIKI_INDEX_PATH)
        return LocalWikiRetriever(index_path=index_path, tokenizer=tokenizer, **options)
    if backend == "searxng":
        live = dict(config.get("searxng", {}))
        live["cache_db_path"] = ROOT / live.get("cache_db_path", "data/cache/searxng_cache.sqlite")
        return SearXNGRetriever(**live, **options, tokenizer=tokenizer)
    raise ValueError(f"Unknown retriever backend: {backend!r}")
