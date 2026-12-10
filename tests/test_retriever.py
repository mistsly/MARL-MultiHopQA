import asyncio
import gzip
from io import BytesIO
import json
import sqlite3
import tarfile

import httpx
import pytest

from envs.retriever import SearXNGRetriever, build_retriever
from scripts.build_wiki_index import audit_index, build_index
from scripts.smoke_test import MockChatMLTokenizer

TOKENIZER = MockChatMLTokenizer()


@pytest.mark.parametrize("corpus_format", ["jsonl", "gzip", "tar-gzip"])
def test_disk_wiki_build_offset_budget_and_concurrent_lookup(tmp_path, corpus_format):
    corpus = tmp_path / ("wiki.jsonl" if corpus_format == "jsonl" else "wiki.jsonl.gz")
    tail = "evidence " * 250 + "untruncated tail"
    rows = [
        {"id": "one", "contents": '"Ottawa"\nOttawa is the Canadian capital. ' + tail},
        {"id": "two", "title": "Canada", "text": "Ottawa is the capital of Canada. " + tail},
        {"id": "three", "title": "Ottawa history", "text": "Ottawa became the capital. " + tail},
        {"id": "other", "contents": '"Vienna"\nVienna is the Austrian capital.'},
    ]
    contents = "".join(json.dumps(row) + "\n" for row in rows).encode()
    if corpus_format == "tar-gzip":
        with tarfile.open(corpus, "w:gz") as bundle:
            member = tarfile.TarInfo("nested/wiki_dump.jsonl")
            member.size = len(contents)
            bundle.addfile(member, BytesIO(contents))
    elif corpus_format == "gzip":
        with gzip.open(corpus, "wb") as stream:
            stream.write(contents)
    else:
        corpus.write_bytes(contents)
    path = tmp_path / "tantivy_index"
    assert build_index(corpus, path, threads=1) == 4
    with pytest.raises(FileExistsError):
        build_index(corpus, path, threads=1)
    retriever = build_retriever({
        "retriever": {"backend": "wiki_bm25", "top_k": 3, "max_obs_tokens": 350},
        "wiki_bm25": {"index_path": path},
    }, TOKENIZER)

    async def check():
        first, second, *repeated = await asyncio.gather(
            retriever.search_with_docs("Ottawa"),
            retriever.search_with_docs("Ottawa", doc_id_start=4),
            *(retriever.search_with_docs("Ottawa") for _ in range(8)),
        )
        assert all(result == first for result in repeated)
        assert [doc["doc_id"] for doc in first.raw_docs] == [1, 2, 3]
        assert [doc["doc_id"] for doc in second.raw_docs] == [4, 5, 6]
        assert {doc["id"] for doc in first.raw_docs} == {"one", "two", "three"}
        assert all("untruncated tail" in doc["content"] for doc in first.raw_docs)
        assert all(f"[Doc {i}]" in second.observation for i in (4, 5, 6))
        assert len(TOKENIZER.encode(second.observation, add_special_tokens=False)) <= 350
        assert not (await retriever.search_with_docs("!!")).raw_docs
        assert await retriever.search("Ottawa") == first.observation
        assert not (await retriever.search_with_docs("notfound")).raw_docs

    asyncio.run(check())


def test_searxng_degraded_responses_do_not_poison_cache(tmp_path):
    path = tmp_path / "searxng.sqlite"
    calls = 0

    def response(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={
            "results": [{"title": f"Result {calls}", "content": "Snippet"}],
            "unresponsive_engines": [["google cse", "timeout"]] if calls == 1 else [],
        })

    async def check():
        retriever = SearXNGRetriever(cache_db_path=path, tokenizer=TOKENIZER,
                                     transport=httpx.MockTransport(response))
        degraded = await retriever.search_with_docs(" Ottawa ", doc_id_start=4)
        assert degraded.observation.startswith("[Search Degraded:")
        assert degraded.unresponsive_engines == ("google cse",)
        assert not degraded.cache_hit and degraded.raw_docs[0]["doc_id"] == 4
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT count(*) FROM searxng_cache").fetchone()[0] == 0
        fresh = await retriever.search_with_docs("ottawa")
        cached = await retriever.search_with_docs("OTTAWA", doc_id_start=4)
        assert not fresh.cache_hit and cached.cache_hit and calls == 2
        assert "[Doc 1]" in fresh.observation and "[Doc 4]" in cached.observation
        assert cached.raw_docs[0]["title"] == "Result 2"

    asyncio.run(check())


def test_legacy_searxng_cache_is_quarantined_without_data_loss(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE searxng_cache (query_norm TEXT)")
        conn.execute("INSERT INTO searxng_cache VALUES ('unverified')")
    SearXNGRetriever(cache_db_path=path, tokenizer=TOKENIZER)
    SearXNGRetriever(cache_db_path=path, tokenizer=TOKENIZER)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM searxng_cache_legacy_unverified").fetchall() == [("unverified",)]
        assert conn.execute("SELECT count(*) FROM searxng_cache").fetchone()[0] == 0


def test_wiki_audit_reports_per_hop_entity_and_support_hit(tmp_path):
    index = tmp_path / "index"
    corpus = tmp_path / "wiki.jsonl"
    corpus.write_text(json.dumps({"title": "Canada", "text": "Ottawa is the capital."}) + "\n")
    build_index(corpus, index, threads=1)
    retriever = build_retriever({
        "retriever": {"backend": "wiki_bm25", "top_k": 5},
        "wiki_bm25": {"index_path": index},
    }, TOKENIZER)
    questions = [{"id": str(hop), "hops": hop} for hop in (2, 3, 4)]
    dev = tmp_path / "dev.jsonl"
    dev.write_text("".join(json.dumps({
        **row, "question_decomposition": [
            {"question": "Canada >> capital", "answer": "Ottawa", "paragraph_support_idx": 0}],
        "paragraphs": [{"idx": 0, "title": "Canada" if row["hops"] != 4 else "Another title"}],
    }) + "\n" for row in questions))
    result = asyncio.run(audit_index(retriever, questions, dev))
    assert result["overall"]["entity_hit_rate_at_3"] == 1
    assert result["overall"]["support_hit_rate_at_5"] == pytest.approx(2 / 3)
    assert result["by_hops"][4]["support_hit_rate_at_3"] == 0
    assert result["overall"]["latency_ms"]["p95"] >= 0


def test_wiki_query_filters_stopwords_and_searches_both_unicode_forms(tmp_path):
    corpus = tmp_path / "unicode.jsonl"
    documents = [
        {"id": "nfc", "title": "Café fixture", "text": "A coffee house"},
        {"id": "nfd", "title": "Cafe\u0301 fixture", "text": "A coffee shop"},
        {"id": "stop", "title": "The stopword", "text": "Who is the common word"},
    ]
    corpus.write_text("".join(json.dumps(row) + "\n" for row in documents), encoding="utf-8")
    index = tmp_path / "index"
    build_index(corpus, index, threads=1)
    retriever = build_retriever({"retriever": {"backend": "wiki_bm25"},
                                 "wiki_bm25": {"index_path": index}}, TOKENIZER)

    async def run():
        composed = await retriever.search_with_docs("who is the Café")
        decomposed = await retriever.search_with_docs("Cafe\u0301")
        fallback = await retriever.search_with_docs("the")
        assert composed == decomposed
        assert {doc["id"] for doc in composed.raw_docs} == {"nfc", "nfd"}
        assert "stop" in {doc["id"] for doc in fallback.raw_docs}
    asyncio.run(run())
