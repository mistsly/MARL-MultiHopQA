import pytest

from rewards.metrics import compute_answer_score, compute_em, compute_token_f1, normalize_answer


@pytest.mark.parametrize(("text", "expected"), [
    ("  The  UNITED States!  ", "united states"),
    ("a Paris, an Island.", "paris island"),
    ("U.S.A.", "usa"),
    ("the, a! an?", ""),
    ("", ""),
])
def test_normalize_answer(text, expected):
    assert normalize_answer(text) == expected


def test_best_alias():
    aliases = ["London", "the U.S.A.", "United States of America"]
    assert compute_em("USA!", aliases) == 1.0
    assert compute_token_f1("USA!", aliases) == 1.0
    assert compute_answer_score("USA!", iter(aliases)) == 1.0


def test_token_f1_counts_repeated_words():
    assert compute_em("red red blue", ["red blue blue"]) == 0.0
    assert compute_token_f1("red red blue", ["red blue blue"]) == pytest.approx(2 / 3)
    assert compute_answer_score("red red blue", ["red blue blue"]) == pytest.approx(0.7 * 2 / 3)


def test_empty_strings_and_missing_answers():
    assert compute_em("", ["", "Tokyo"]) == 1.0
    assert compute_token_f1("", ["the"]) == 1.0
    assert compute_answer_score("", ["Tokyo"]) == 0.0
    assert compute_answer_score("Tokyo", []) == 0.0
    assert compute_answer_score(None, [""]) == 0.0


def test_normalize_answer_matches_unicode_equivalents():
    from rewards.metrics import has_alias

    assert normalize_answer("Ｔｈｅ Cafe\u0301！") == "café"
    assert compute_em("Cafe\u0301", ["Café"]) == 1.0
    assert has_alias(["It is called Cafe\u0301."], ["Ｃａｆé"])
