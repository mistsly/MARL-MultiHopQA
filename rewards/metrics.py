"""SQuAD-style answer metrics with maximum scoring across aliases."""

from collections import Counter
import re
import string
from unicodedata import normalize

ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    text = normalize("NFKC", text).lower().translate(PUNCTUATION)
    return " ".join(ARTICLES.sub(" ", text).split())


def compute_em(pred, aliases) -> float:
    if pred is None:
        return 0.0
    normalized = normalize_answer(pred)
    return float(any(normalized == normalize_answer(alias) for alias in aliases))


def compute_token_f1(pred, aliases) -> float:
    if pred is None:
        return 0.0
    predicted = normalize_answer(pred).split()
    counts = Counter(predicted)

    def one_alias(alias):
        reference = normalize_answer(alias).split()
        if not predicted or not reference:
            return float(predicted == reference)
        overlap = sum((counts & Counter(reference)).values())
        return 2 * overlap / (len(predicted) + len(reference))

    return max(map(one_alias, aliases), default=0.0)


def compute_answer_score(pred, aliases) -> float:
    aliases = tuple(aliases)
    return 0.7 * compute_token_f1(pred, aliases) + 0.3 * compute_em(pred, aliases)


def has_alias(texts, aliases):
    """Check whether a nonempty normalized alias occurs as contiguous whole tokens."""
    references = [normalize_answer(alias) for alias in aliases]
    sentences = [f" {normalize_answer(text)} " for text in texts]
    return any(f" {ref} " in sentence for ref in references if ref for sentence in sentences)
