"""Evidence checks and role-local reward components for multi-hop rollouts."""

import re
from statistics import mean
from unicodedata import normalize

from rewards.metrics import has_alias, normalize_answer

ABSTENTION = re.compile(
    r"^(?:(?:answer\s*[:=-]\s*)?(?:there (?:is|was) )?)(?:unknown\b|undetermined\b|unclear\b|insufficient\b|"
    r"(?:not enough |no (?:relevant |available |reliable |conclusive )?)(?:evidence|information|data)\b|"
    r"(?:i |we )?(?:do not|don't) know\b|(?:the answer |it )?(?:is |was )?(?:not known|not found)\b|"
    r"(?:[\w’' -]+? )?(?:cannot|can not|can't|could not|couldn't|unable to) "
    r"(?:be )?(?:answer|determine|verify|identify|establish|ascertain|find)\w*\b|"
    r"n\s*/\s*a(?:\W|$))",
    re.IGNORECASE,
)
UNDETERMINED = re.compile(
    r"\b(?:(?:cannot|can not|can't|could not|couldn't) be (?:determined|confirmed|verified|identified|ascertained)|"
    r"(?:not possible|unable) to (?:determine|confirm|verify|identify|ascertain)|"
    r"(?:answer|evidence|information|data|details?) (?:\w+ ){0,3}(?:not available|unavailable|unknown)\b|"
    r"(?:not available|unavailable) (?:in|from) (?:the )?(?:provided |available )?(?:documents|evidence|sources))\b",
    re.IGNORECASE,
)
EXTERNAL_KNOWLEDGE = re.compile(
    r"\b(?:general knowledge|common knowledge|prior knowledge|outside knowledge|"
    r"external knowledge|from (?:my )?memory)\b", re.IGNORECASE,
)
DOC_MARKER = re.compile(r"\[\s*doc\b[^\n\]]*\]?", re.IGNORECASE)
DOC_ID = re.compile(r"\[\s*doc\s+(\d{1,9})\s*\]", re.IGNORECASE)
WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOP = frozenset("""
    a about across all also an and are as at be been being both but by can could did do does each
    find first for from had has have he her here hers him his how i identify in into is it its
    locate may me more most my name of on one or our please provide re said search second she
    should so some than that the their them then there these they this those through to use was we
    were what when where which who whom whose why will with would you your
""".split())
UNRESOLVED_TASK = re.compile(
    r"\b(?:above|aforementioned|previous (?:answer|result|task|report|question)|"
    r"(?:original|global|full) question|(?:the )?(?:first|second|next|other) (?:hop|part|task)|"
    r"(?:this|that) (?:person|entity|place|team|city|country|film)|"
    r"(?:and|then)\s+then|and (?:separately )?(?:determine|identify|find|locate|verify|look up))\b",
    re.IGNORECASE,
)
NONANSWER_CLAIM = re.compile(
    r"\b(?:not|never|no|neither|without|unclear|unverified|unconfirmed|"
    r"cannot|can not|could not|can't|couldn't|unknown|insufficient)\b",
    re.IGNORECASE,
)


def is_abstention(answer):
    if not answer or not answer.strip():
        return True
    text = normalize("NFKC", answer).strip().lstrip("*_\x60'\x22“‘ ")
    return bool(ABSTENTION.match(text) or UNDETERMINED.search(text))


def tokens(text):
    return set(WORD.findall(normalize("NFKC", text).casefold()))


def content_tokens(text):
    return tokens(text) - STOP


def jaccard(left, right):
    left, right = tokens(left), tokens(right)
    return len(left & right) / len(left | right) if left and right else 0.0


def has_repeat(items, threshold, *, adjacent=False):
    return any(jaccard(left, right) >= threshold
               for i, left in enumerate(items[:-1])
               for right in (items[i + 1:i + 2] if adjacent else items[i + 1:]))


def soft_length_cost(lengths, config):
    width = config.soft_len_max - config.soft_len_threshold
    return sum(config.soft_len_penalty * min(1.0, max(0, length - config.soft_len_threshold) / width)
               for length in lengths)


def claims(text):
    return [part.strip() for part in re.split(r"[.!?;](?=\s|$)|\n+", text) if part.strip()]


def affirmative_alias(text, aliases):
    return any(not NONANSWER_CLAIM.search(claim) and has_alias([claim], aliases) for claim in claims(text))


def evidence_fragments(doc):
    title = str(doc.get("title") or "")
    passages = " ".join(str(doc[key]) for key in ("content", "snippet", "text") if doc.get(key))
    return [f"{title} {clause}".strip() for clause in claims(passages)] or [title]


def _report_clauses(report):
    """Bind a citation to its preceding text, with contiguous markers sharing a clause."""
    start, groups = 0, []
    for marker in DOC_MARKER.finditer(report):
        match = DOC_ID.fullmatch(marker[0])
        if not match:
            return []
        text = report[start:marker.start()]
        if groups and not content_tokens(text):
            groups[-1][1].add(int(match[1]))
        else:
            groups.append((text, {int(match[1])}))
        start = marker.end()
    if content_tokens(report[start:]):
        return []
    return groups


def score_searcher_grounding(report, raw_docs, aliases, config, *, outputs=(), final_aliases=()):
    """Return a quality in [0, 1] and auditable evidence for a reported subtask."""
    audit = {"quality": 0.0, "reason": "missing_report", "report_claims": [],
             "answer_extracted": False, "final_answer_supported": False}
    if not report:
        return audit
    if any(EXTERNAL_KNOWLEDGE.search(text or "") for text in (report, *outputs)):
        return {**audit, "reason": "external_knowledge"}
    docs = {doc["doc_id"]: evidence_fragments(doc) for doc in raw_docs if isinstance(doc.get("doc_id"), int)}
    groups = _report_clauses(report)
    if not groups:
        return {**audit, "reason": "missing_or_malformed_citation"}
    if any(not ids <= docs.keys() for _, ids in groups):
        return {**audit, "reason": "unknown_doc_id"}

    asserted, extracted, final_supported = [], False, False
    for text, ids in groups:
        for claim in claims(text):
            words = content_tokens(claim)
            if not words or is_abstention(claim):
                continue
            numbers = {word for word in words if word.isdigit()}
            negated = bool(NONANSWER_CLAIM.search(claim))
            matched = []
            for doc_id in ids:
                same_polarity = [fragment for fragment in docs[doc_id]
                                 if bool(NONANSWER_CLAIM.search(fragment)) == negated]
                fragments = []
                for fragment in same_polarity:
                    source = content_tokens(fragment)
                    overlap = len(words & source)
                    if overlap >= min(config.min_overlap_tokens, len(words)) and (
                        overlap / len(words) >= config.min_claim_overlap and numbers <= source
                    ):
                        fragments.append(fragment)
                if not fragments:
                    return {**audit, "reason": "unsupported_citation"}
                matched.extend(fragments)
            # An alias in the report only counts as an extraction if cited evidence contains it.
            reported_aliases = [alias for alias in aliases if affirmative_alias(claim, [alias])]
            if any(not has_alias(matched, [alias]) for alias in reported_aliases):
                return {**audit, "reason": "unsupported_answer"}
            asserted.append(claim)
            extracted |= bool(reported_aliases)
            final_supported |= any(affirmative_alias(claim, [alias]) and has_alias(matched, [alias])
                                   for alias in final_aliases)

    if not asserted:
        return {**audit, "reason": "no_affirmative_evidence"}
    return {"quality": 1.0 if extracted else config.intermediate_credit,
            "reason": "answer_extracted" if extracted else "grounded_intermediate",
            "report_claims": asserted, "answer_extracted": extracted, "final_answer_supported": final_supported}


def focused_task(task, question, context):
    words = content_tokens(task)
    if len(words) < 2 or UNRESOLVED_TASK.search(task):
        return False
    if question and (question.casefold() in task.casefold() or normalize_answer(task) == normalize_answer(question)):
        return False
    return not context or bool(words & content_tokens(context))


def apply_counterfactual_credit(episode_rewards, cf_searcher_baselines, config):
    """Replace sampled local credit with its residual and pass the mean baseline upstream."""
    from rewards.base import EpisodeRewards

    if config.stage != "R3" or episode_rewards.breakdown.get("stage") != "R3":
        raise ValueError("Counterfactual credit requires R3 rewards and configuration")
    if episode_rewards.breakdown["gate"] or not cf_searcher_baselines:
        return episode_rewards
    if "counterfactual" in episode_rewards.breakdown:
        raise ValueError("Counterfactual credit has already been applied")
    items = episode_rewards.breakdown["searchers"]
    known = {item["delegation_idx"] for item in items}
    for idx, baseline in cf_searcher_baselines.items():
        if idx not in known or not 0.0 <= baseline <= config.lambda_searcher:
            raise ValueError(f"Invalid local counterfactual baseline for delegation {idx}: {baseline}")
    adjusted, results = [], []
    for item, score in zip(items, episode_rewards.searchers, strict=True):
        baseline = cf_searcher_baselines.get(item["delegation_idx"])
        adjusted.append(score if baseline is None else score - baseline)
        results.append(item if baseline is None else {
            **item, "cf_baseline": baseline, "local_shaping": item["local_shaping"] - baseline,
            "reward": score - baseline,
        })
    upstream = config.cf_weight * mean(cf_searcher_baselines.values())
    coordinator = episode_rewards.coordinator + upstream
    breakdown = {
        **episode_rewards.breakdown, "searchers": results,
        "coordinator": {**episode_rewards.breakdown["coordinator"], "cf_credit": upstream, "reward": coordinator},
        "counterfactual": {"baselines": dict(cf_searcher_baselines), "coordinator_credit": upstream},
    }
    return EpisodeRewards(coordinator, adjusted, breakdown)
