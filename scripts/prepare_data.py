"""Prepare reproducible, answer-entity-disjoint MuSiQue-Ans splits."""

import argparse
from collections import Counter, defaultdict, deque
from itertools import combinations
import json
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
import unicodedata

from datasets import load_dataset
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw"
SPLITS_DIR = ROOT / "data/splits"
MUSIQUE = "dgslibisey/MuSiQue"
MUSIQUE_REVISION = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
FILENAMES = ("split_a_sft", "split_b_rl", "split_c_rft", "split_d_eval")
HOPS = (2, 3, 4)
EVAL_QUOTAS = {2: 67, 3: 67, 4: 66}
SFT_QUOTAS = {2: 480, 3: 480, 4: 240}
RFT_QUOTAS = {2: 2000, 3: 800, 4: 200}
TEMPORAL = re.compile(
    r"\b(?:current|currently|now|latest|incumbent|today|nowadays|"
    r"at present|present[- ]day|most recent)\b",
    re.IGNORECASE,
)


def normalize_answer(answer: str) -> str:
    folded = unicodedata.normalize("NFKC", answer).casefold()
    plain = "".join(c for c in folded if not unicodedata.category(c).startswith("P"))
    words = plain.split()
    without_articles = [word for word in words if word not in {"a", "an", "the"}]
    return " ".join(without_articles or words or folded.split())


def clean_musique(rows, name):
    cleaned, counts = [], Counter()
    for row in rows:
        counts["input"] += 1
        if row["answerable"] is not True:
            counts["unanswerable"] += 1
            continue
        question = row["question"].strip()
        if TEMPORAL.search(question):
            counts["temporal"] += 1
            continue
        answer = row["answer"].strip()
        hops = len(row["question_decomposition"])
        if not question or not normalize_answer(answer) or hops not in HOPS:
            raise ValueError(f"Invalid answerable MuSiQue row: {row['id']}")
        aliases = dict.fromkeys([answer, *(alias.strip() for alias in row["answer_aliases"])])
        aliases.pop("", None)
        cleaned.append(dict(id=row["id"], question=question, answer=answer,
                            answer_aliases=list(aliases), hops=hops, source="MuSiQue-Ans"))
    assert len({row["id"] for row in cleaned}) == len(cleaned), f"Duplicate IDs in {name}"
    print(f"{name}: input={counts['input']} unanswerable={counts['unanswerable']} "
          f"temporal_filtered={counts['temporal']} kept={len(cleaned)}")
    return cleaned


def group_by_answer(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[normalize_answer(row["answer"])].append(row)
    return dict(groups)


def select_eval(rows, rng, quotas=EVAL_QUOTAS):
    """Match hop quotas to answer entities, expanding capacity only for unmatched slots."""
    groups = group_by_answer(rows)
    entities = list(groups)
    rng.shuffle(entities)
    by_entity_hop = defaultdict(list)
    for entity in entities:
        for row in groups[entity]:
            by_entity_hop[entity, row["hops"]].append(row)

    source, sink = object(), object()
    graph = defaultdict(dict)

    def edge(start, end, capacity):
        graph[start][end] = capacity
        graph[end][start] = 0

    for hop in reversed(HOPS):
        edge(source, hop, quotas[hop])
        for entity in entities:
            candidates = by_entity_hop.get((entity, hop))
            if candidates:
                edge(hop, entity, min(2, len(candidates)))
                rng.shuffle(candidates)
    for entity in entities:
        edge(entity, sink, 1)

    def augment():
        parents = {source: None}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for child, capacity in graph[node].items():
                if capacity and child not in parents:
                    parents[child] = node
                    if child is sink:
                        while child is not source:
                            parent = parents[child]
                            graph[parent][child] -= 1
                            graph[child][parent] += 1
                            child = parent
                        return True
                    queue.append(child)
        return False

    size = sum(quotas.values())
    matched = 0
    for extra_slot in (0, 1):
        if extra_slot:
            for entity in entities:
                graph[entity][sink] += 1
        while matched < size and augment():
            matched += 1
        if matched == size:
            break
    assert matched == size, "MuSiQue validation cannot meet hop quotas with at most two rows per entity"

    selected = [row for (entity, hop), candidates in by_entity_hop.items()
                for row in candidates[:graph[entity].get(hop, 0)]]
    rng.shuffle(selected)
    return selected


def select_groups(groups, size, rng, quotas=None, *, prioritize_multihop=False):
    """Reserve whole entities, then sample the requested rows within those entities."""
    keys = list(groups)
    rng.shuffle(keys)
    if prioritize_multihop:
        keys.sort(key=lambda key: max(row["hops"] for row in groups[key]), reverse=True)
    reserved = {}

    def reserve(key):
        reserved[key] = groups.pop(key)

    if quotas:
        # Establish capacity for the most specific hop tier first.
        capacity = Counter()
        for hops in reversed(HOPS):
            for key in keys:
                if capacity[hops] >= quotas[hops]:
                    break
                if key in groups and any(row["hops"] == hops for row in groups[key]):
                    reserve(key)
                    capacity.update(row["hops"] for row in reserved[key])

    total = sum(map(len, reserved.values()))
    for key in keys:
        if total >= size:
            break
        if key in groups:
            reserve(key)
            total += len(reserved[key])

    candidates = [row for group in reserved.values() for row in group]
    rng.shuffle(candidates)
    if not quotas:
        if prioritize_multihop:
            candidates.sort(key=lambda row: row["hops"], reverse=True)
        selected = candidates[:size]
        rng.shuffle(selected)
        return selected

    selected, spare = [], []
    remaining = dict(quotas)
    for row in candidates:
        hops = row["hops"]
        if remaining[hops] > 0:
            selected.append(row)
            remaining[hops] -= 1
        else:
            spare.append(row)
    selected.extend(spare[:size - len(selected)])
    rng.shuffle(selected)
    return selected


def validate_splits(splits):
    for name, rows in splits.items():
        assert len({row["id"] for row in rows}) == len(rows), f"Duplicate IDs in {name}"
    for (left, rows_left), (right, rows_right) in combinations(splits.items(), 2):
        ids_left = {row["id"] for row in rows_left}
        ids_right = {row["id"] for row in rows_right}
        entities_left = {normalize_answer(row["answer"]) for row in rows_left}
        entities_right = {normalize_answer(row["answer"]) for row in rows_right}
        assert ids_left.isdisjoint(ids_right), f"ID overlap: {left} / {right}"
        assert entities_left.isdisjoint(entities_right), f"Entity overlap: {left} / {right}"
    a, b, c, d = (splits[name] for name in FILENAMES)
    assert len(a) == 1200 and 6000 <= len(b) <= 8000 and len(c) == 3000 and len(d) == 200
    assert Counter(row["hops"] for row in a) == SFT_QUOTAS
    assert Counter(row["hops"] for row in c) == RFT_QUOTAS, "Split C does not match RFT hop quotas"
    assert Counter(row["hops"] for row in d) == EVAL_QUOTAS
    entities = Counter(normalize_answer(row["answer"]) for row in d)
    assert len(entities) >= 150, f"Split D has only {len(entities)} unique answers"
    assert max(entities.values()) <= 2, "Split D exceeds two questions per answer entity"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=f".{path.name}.", delete=False) as output:
        candidate = Path(output.name)
        try:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.close()
            candidate.replace(path)
        finally:
            candidate.unlink(missing_ok=True)


def load_musique(split, suffix):
    filename = f"musique_ans_v1.0_{suffix}.jsonl"
    path = RAW_DIR / filename
    if path.is_file():
        with path.open(encoding="utf-8") as source:
            yield from (json.loads(line) for line in source if line.strip())
        return
    yield from load_dataset(
        MUSIQUE, revision=MUSIQUE_REVISION, data_files={split: filename},
        split=split, cache_dir=str(RAW_DIR / "hf"),
    )


def prepare_data(output_dir=SPLITS_DIR, seed=42, include_bamboogle=False):
    print(f"MuSiQue: {MUSIQUE}@{MUSIQUE_REVISION}")
    train = clean_musique(load_musique("train", "train"), "train")
    validation = clean_musique(load_musique("validation", "dev"), "validation")
    rng = random.Random(seed)
    d = select_eval(validation, rng)
    eval_entities = {normalize_answer(row["answer"]) for row in d}
    eval_ids = {row["id"] for row in d}
    train_groups = group_by_answer(row for row in train if row["id"] not in eval_ids)
    blocked = sum(len(train_groups.pop(entity, [])) for entity in eval_entities)
    print(f"Training rows excluded by eval entities: {blocked}")

    a = select_groups(train_groups, 1200, rng, SFT_QUOTAS)
    # Reserve whole RFT answer groups before RL takes the remaining rare hops.
    c = select_groups(train_groups, sum(RFT_QUOTAS.values()), rng, RFT_QUOTAS)
    b = select_groups(train_groups, 8000, rng, prioritize_multihop=True)
    splits = dict(zip(FILENAMES, (a, b, c, d)))
    validate_splits(splits)
    exports = dict(splits)
    if include_bamboogle:
        ood = load_dataset(
            "chiayewken/bamboogle", revision="5787baaae24a33baee4cf57a4cc743e8a02cd548",
            split="test", cache_dir=str(RAW_DIR / "hf"),
        )
        rows = []
        temporal_filtered = 0
        for index, row in enumerate(ood):
            question, answer = row["Question"].strip(), row["Answer"].strip()
            if TEMPORAL.search(question):
                temporal_filtered += 1
                continue
            if question and answer:
                rows.append(dict(id=f"bamboogle-{index}", question=question,
                                 answer=answer, answer_aliases=[answer],
                                 hops=2, source="Bamboogle"))
        exports["bamboogle_ood"] = rows
        print(f"Bamboogle OOD: {len(rows)}, temporal_filtered={temporal_filtered}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(output_dir / ".prepare.lock"):
        for name, rows in exports.items():
            write_jsonl(output_dir / f"{name}.jsonl", rows)

    print(f"{'Split':<16} {'Total':>6} {'2-hop':>6} {'3-hop':>6} {'4-hop':>6} {'Entities':>8} {'Max/entity':>10}")
    for name, rows in splits.items():
        hops = Counter(row["hops"] for row in rows)
        entities = Counter(normalize_answer(row["answer"]) for row in rows)
        print(f"{name:<16} {len(rows):>6} {hops[2]:>6} {hops[3]:>6} {hops[4]:>6} "
              f"{len(entities):>8} {max(entities.values()):>10}")
    print("PASS: zero cross-split ID and normalized answer-entity overlap")
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-bamboogle", action="store_true")
    args = parser.parse_args()
    prepare_data(args.output_dir, args.seed, args.include_bamboogle)
