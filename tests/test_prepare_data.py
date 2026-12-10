from collections import Counter
from copy import deepcopy
from random import Random

import pytest

from scripts.prepare_data import (
    EVAL_QUOTAS, FILENAMES, RFT_QUOTAS, SFT_QUOTAS, normalize_answer, select_eval, select_groups, validate_splits,
)


def rows_for(name, quotas):
    return [{"id": f"{name}-{hop}-{i}", "answer": f"{name} entity {hop} {i}", "hops": hop}
            for hop, count in quotas.items() for i in range(count)]


def test_eval_prefers_one_per_entity_then_relaxes_only_if_needed():
    rows = rows_for("eval", EVAL_QUOTAS)
    rows += [{**rows[-1], "id": f"duplicate-{i}"} for i in range(30)]
    selected = select_eval(rows, Random(42))
    entities = Counter(normalize_answer(row["answer"]) for row in selected)
    assert len(entities) == 200 and max(entities.values()) == 1

    limited = [
        {"id": "a", "answer": "The City", "hops": 4},
        {"id": "b", "answer": "City!", "hops": 4},
        {"id": "c", "answer": "Harbor", "hops": 2},
        {"id": "d", "answer": "Lake", "hops": 3},
    ]
    selected = select_eval(limited, Random(42), {2: 1, 3: 1, 4: 2})
    assert len({row["id"] for row in selected}) == 4
    assert Counter(normalize_answer(row["answer"]) for row in selected)["city"] == 2
    with pytest.raises(AssertionError, match="at most two"):
        select_eval(limited + [{**limited[0], "id": "extra"}], Random(42), {2: 1, 3: 1, 4: 3})


def test_eval_reroutes_shared_entity_to_preserve_unique_hop_quotas():
    rows = [
        {"id": "a", "answer": "Shared", "hops": 4},
        {"id": "b", "answer": "Shared", "hops": 2},
        {"id": "c", "answer": "Only four", "hops": 4},
        {"id": "d", "answer": "Only three", "hops": 3},
    ]
    for seed in range(4):
        selected = select_eval(rows, Random(seed), {2: 1, 3: 1, 4: 1})
        assert {row["id"] for row in selected} == {"b", "c", "d"}


def test_rft_reserves_multihop_groups_before_rl():
    rows = rows_for("train", {2: 6, 3: 3, 4: 2})
    groups = {row["answer"]: [row] for row in rows}
    rft_quotas = {2: 2, 3: 1, 4: 1}
    rft = select_groups(groups, 4, Random(42), rft_quotas)
    rl = select_groups(groups, 5, Random(42), prioritize_multihop=True)
    assert Counter(row["hops"] for row in rft) == rft_quotas
    assert Counter(row["hops"] for row in rl) == {2: 2, 3: 2, 4: 1}
    assert {row["answer"] for row in rl}.isdisjoint(row["answer"] for row in rft)


@pytest.mark.parametrize("collision", ["id", "answer", None])
def test_validate_splits_strictly_checks_ids_and_normalized_entities(collision):
    sizes = (SFT_QUOTAS, {2: 6000}, RFT_QUOTAS, EVAL_QUOTAS)
    splits = {name: rows_for(name, quotas) for name, quotas in zip(FILENAMES, sizes)}
    if collision is None:
        validate_splits(splits)
        broken = deepcopy(splits)
        for row in broken[FILENAMES[-1]][:3]:
            row["answer"] = "Same city"
        with pytest.raises(AssertionError, match="exceeds two"):
            validate_splits(broken)
    else:
        original = splits[FILENAMES[0]][0][collision]
        splits[FILENAMES[1]][0][collision] = f"The {original.upper()}!" if collision == "answer" else original
        with pytest.raises(AssertionError, match="overlap"):
            validate_splits(splits)



def test_validate_splits_rejects_rft_without_multihop_questions():
    sizes = (SFT_QUOTAS, {2: 6000}, {2: 3000}, EVAL_QUOTAS)
    splits = {name: rows_for(name, quotas) for name, quotas in zip(FILENAMES, sizes)}
    with pytest.raises(AssertionError, match="RFT hop quotas"):
        validate_splits(splits)
