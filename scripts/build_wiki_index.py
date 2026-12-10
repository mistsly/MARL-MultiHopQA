"""Build a disk Tantivy index and audit first-hop MuSiQue retrieval."""

import argparse
import asyncio
import gzip
import json
from pathlib import Path
from random import Random
import re
from statistics import mean, quantiles
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

from filelock import FileLock
import tantivy

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.retriever import LocalWikiRetriever, WIKI_INDEX_PATH
from rewards.metrics import has_alias, normalize_answer

DEFAULT_SPLIT = ROOT / "data/splits/split_d_eval.jsonl"
DEFAULT_DEV = ROOT / "data/raw/musique_ans_v1.0_dev.jsonl"
DEFAULT_TOKENIZER = "/dataset/yanluo/Qwen3-8B-base"
HOPS = (2, 3, 4)


def _read_jsonl(stream, source):
    for line_no, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{source}:{line_no}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{line_no}: expected a JSON object")
        yield row


def read_rows(path):
    if path.suffix != ".gz":
        with path.open("rb") as stream:
            yield from _read_jsonl(stream, path)
        return

    with gzip.open(path, "rb") as stream:
        if stream.peek(512)[257:262] != b"ustar":
            yield from _read_jsonl(stream, path)
            return
        found = False
        with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 ** 2) as archive:
            for member in archive:
                if member.isfile() and member.name.lower().endswith(".jsonl"):
                    found = True
                    with archive.extractfile(member) as payload:
                        yield from _read_jsonl(payload, f"{path}:{member.name}")
        if not found:
            raise ValueError(f"{path}: tar archive contains no regular JSONL members")

        # Consume gzip's trailer even when tar ends at the first end-of-archive marker.
        while stream.read(1024 ** 2):
            pass


def wiki_document(row, fallback_id):
    title = str(row.get("title") or "")
    text = row.get("text") or row.get("contents")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Document {fallback_id} lacks nonempty text or contents")
    if not title and "\n" in text:
        title, text = text.split("\n", 1)
        title = title.strip().strip('"')
    return {"id": str(row.get("id", fallback_id)), "title": title, "content": text.strip()}


def build_index(corpus, index_path, *, heap_mb=512, threads=4):
    if min(heap_mb, threads) < 1:
        raise ValueError("Heap and thread count must be positive")
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(index_path) + ".build.lock", timeout=0):
        if index_path.exists():
            raise FileExistsError(f"Index path already exists: {index_path}")

        with TemporaryDirectory(prefix=".wiki-index-", dir=index_path.parent) as temp:
            staged = Path(temp) / "index"
            staged.mkdir()
            schema = (tantivy.SchemaBuilder()
                      .add_text_field("id", stored=True, tokenizer_name="raw")
                      .add_text_field("title", stored=True)
                      .add_text_field("content", stored=True)
                      .build())
            index = tantivy.Index(schema, path=str(staged), reuse=False)
            writer = index.writer(heap_size=heap_mb * 1024 ** 2, num_threads=threads)
            count = 0
            for count, row in enumerate(read_rows(Path(corpus)), 1):
                doc = wiki_document(row, count)
                writer.add_document(tantivy.Document.from_dict(doc, schema))
                if count % 1_000_000 == 0:
                    print(f"Indexed {count:,} paragraphs", file=sys.stderr, flush=True)
            if not count:
                raise ValueError("The corpus contains no documents")
            writer.commit()
            writer.wait_merging_threads()
            staged.rename(index_path)
    return count


def audit_sample(rows, size, seed):
    rng = Random(seed)
    per_hop, extras = divmod(size, len(HOPS))
    sample = []
    for index, hop in enumerate(HOPS):
        group = [row for row in rows if row["hops"] == hop]
        quota = per_hop + (index < extras)
        if len(group) < quota:
            raise ValueError(f"Split has only {len(group)} available {hop}-hop rows for audit quota {quota}")
        sample.extend(rng.sample(group, quota))
    rng.shuffle(sample)
    return sample


async def audit_index(retriever, rows, dev_source):
    wanted = {row["id"] for row in rows}
    gold = {row["id"]: row for row in read_rows(dev_source) if row["id"] in wanted}
    if set(gold) != wanted:
        raise ValueError("A selected split question ID is absent from the MuSiQue validation source")

    cases = []
    for row in rows:
        original = gold[row["id"]]
        first = original["question_decomposition"][0]
        query = first["question"].replace(">>", " ")
        support = next(paragraph for paragraph in original["paragraphs"]
                       if paragraph["idx"] == first["paragraph_support_idx"])
        support_title = normalize_answer(support["title"])
        if not cases:
            await retriever.search_with_docs(query)  # Warm index reader before measurement.
        start = perf_counter()
        docs = (await retriever.search_with_docs(query)).raw_docs
        latency_ms = (perf_counter() - start) * 1000

        def answer_occurs(doc):
            return has_alias((doc["title"], doc["content"]), [first["answer"]])

        cases.append({
            "id": row["id"], "hops": row["hops"], "query": query,
            "first_hop_answer": first["answer"], "gold_support_title": support["title"],
            "retrieved_titles": [doc["title"] for doc in docs], "latency_ms": latency_ms,
            **{f"entity_hit_at_{k}": any(answer_occurs(doc) for doc in docs[:k]) for k in (3, 5)},
            **{f"support_hit_at_{k}": any(
                support_title == normalize_answer(doc["title"]) and answer_occurs(doc) for doc in docs[:k]
            ) for k in (3, 5)},
        })

    def aggregate(group):
        latency = [case["latency_ms"] for case in group]
        return {
            "n": len(group),
            **{f"{kind}_hit_rate_at_{k}": mean(case[f"{kind}_hit_at_{k}"] for case in group)
               for kind in ("entity", "support") for k in (3, 5)},
            "latency_ms": {"mean": mean(latency), "max": max(latency),
                           "p95": quantiles(latency, n=100, method="inclusive")[94]
                           if len(latency) > 1 else latency[0]},
        }

    return {
        "query_method": "First MuSiQue decomposition question as BM25 keywords",
        "support_hit_rule": "Gold support title and first-hop answer in the same ranked document",
        "overall": aggregate(cases),
        "by_hops": {hop: aggregate([case for case in cases if case["hops"] == hop]) for hop in HOPS},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path, help="Wiki corpus in .jsonl or .jsonl.gz format.")
    mode.add_argument("--audit-split", type=Path, nargs="?", const=DEFAULT_SPLIT,
                      help="Audit an existing index using this evaluation split.")
    parser.add_argument("--index-dir", type=Path, default=WIKI_INDEX_PATH)
    parser.add_argument("--heap-mb", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--audit-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-source", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--audit-report", type=Path)
    args = parser.parse_args()

    if args.input:
        count = build_index(args.input, args.index_dir, heap_mb=args.heap_mb, threads=args.threads)
        print(f"Indexed {count:,} paragraphs at {args.index_dir}")
        return
    if not 30 <= args.audit_size <= 50:
        parser.error("--audit-size must be between 30 and 50")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = audit_sample(list(read_rows(args.audit_split)), args.audit_size, args.seed)
    retriever = LocalWikiRetriever(index_path=args.index_dir, top_k=5, tokenizer=tokenizer)
    report = asyncio.run(audit_index(retriever, rows, args.dev_source))
    report.update(index=str(args.index_dir), split=str(args.audit_split), seed=args.seed)
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    print(output, end="")
    if args.audit_report:
        args.audit_report.parent.mkdir(parents=True, exist_ok=True)
        args.audit_report.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
