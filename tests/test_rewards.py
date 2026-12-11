from dataclasses import asdict, replace

import pytest

from envs.harness import AgentTrajectory, EpisodeResult, SearcherSubTrajectory
from rewards.base import RewardComposer, RewardConfig
from rewards.multihop_rewards import apply_counterfactual_credit

QUESTION = "Which country is home to the city containing the observatory?"
ALIASES = ["India", "Republic of India"]


def trajectory(role, *lengths):
    spans, position = [], 20
    for length in lengths:
        spans.append((position, position + length))
        position += length + 20
    return AgentTrajectory(role, turn_spans=spans)


@pytest.fixture
def episode():
    first = SearcherSubTrajectory(
        1, "Identify the city containing the observatory.", trajectory("searcher", 40, 50),
        ["observatory city"], [{"doc_id": 1, "content": "The observatory is in Jaipur."}],
        "The observatory is in Jaipur [Doc 1].",
    )
    last = SearcherSubTrajectory(
        2, "Identify the country containing Jaipur.", trajectory("searcher", 30, 40),
        ["Jaipur country"], [{"doc_id": 1, "content": "Jaipur is in India."}],
        "Jaipur is in India [Doc 1].",
    )
    return EpisodeResult(trajectory("coordinator", 40, 50, 25), [first, last], "India", "answered")


def score(episode, stage, **options):
    return RewardComposer(RewardConfig(stage=stage)).score(
        episode, answer_aliases=ALIASES, question=QUESTION, **options,
    )


def test_r0_and_r1_live_and_archived(episode):
    r0 = score(episode, "R0")
    assert (r0.coordinator, r0.searchers) == (1.0, [1.0, 1.0])
    r1 = score(episode, "R1")
    assert r1.coordinator == 1.15
    assert r1.searchers == [1.125, 1.25]
    archived = {**asdict(episode), "trajectory_schema_version": 2, "turns": [],
                "answer_aliases": ALIASES, "question": QUESTION}
    assert r1 == RewardComposer(RewardConfig(stage="R1")).score(archived)
    # A correct early search can earn credit even when the Coordinator answers incorrectly.
    episode.final_answer = "Nepal"
    bad = score(episode, "R1")
    assert bad.coordinator == 0 and bad.searchers == [0.125, 0.25]


def test_r0_partial_match(episode):
    episode.final_answer = "India and Nepal"
    assert score(episode, "R0").coordinator == pytest.approx(0.35)


@pytest.mark.parametrize(("reason", "answer"), [
    ("protocol_error", "India"), ("backend_error", "India"), ("search_limit", "India"),
    ("delegation_limit", "India"), ("answered", "Unknown"), ("answered", "Insufficient evidence."),
    ("answered", "The answer cannot be determined"), ("answered", "Not enough information"), ("answered", ""),
    ("answered", "There is insufficient evidence to answer."),
    ("answered", "The observatory is in Jaipur, but its coordinates could not be determined from the sources."),
])
@pytest.mark.parametrize("stage", ["R0", "R1", "R2", "R3"])
def test_invalid_or_abstaining_episode_is_zero(episode, stage, reason, answer):
    episode.termination_reason, episode.final_answer = reason, answer
    episode.searcher_trajectories[0].search_queries *= 2
    result = score(episode, stage, **({"cf_searcher_baselines": {1: 0.2}} if stage == "R3" else {}))
    assert result.breakdown["gate"]
    assert (result.coordinator, result.searchers) == (0.0, [0.0, 0.0])
    assert result.breakdown["coordinator"]["local_shaping"] == 0
    assert all(item["local_shaping"] == 0 for item in result.breakdown["searchers"])


@pytest.mark.parametrize(("report", "reason"), [
    ("Jaipur is in India [Doc 5].", "unknown_doc_id"),
    ("Jaipur is in India [Doc 1, 5].", "missing_or_malformed_citation"),
    ("Jaipur is in India [Doc 1]. India holds platinum reserves.", "missing_or_malformed_citation"),
    ("Lions run faster than zebras [Doc 1].", "unsupported_citation"),
    ("Jaipur was established in India in 1965 [Doc 1].", "unsupported_citation"),
    ("From general knowledge, Jaipur is in India [Doc 1].", "external_knowledge"),
    ("India.", "missing_or_malformed_citation"),
])
def test_r1_blocks_unsupported_reports(episode, report, reason):
    episode.searcher_trajectories[1].report_text = report
    result = score(episode, "R1")
    assert result.coordinator == 1.0 and result.searchers == [1.125, 1.0]
    assert result.breakdown["searchers"][1]["grounding"]["reason"] == reason


def test_r1_checks_each_citation_and_requires_cited_gold(episode):
    sub = episode.searcher_trajectories[1]
    sub.raw_docs = [{"doc_id": 1, "content": "Jaipur is a city with observatories."},
                    {"doc_id": 2, "content": "Jaipur is in India."}]
    sub.report_text = "Jaipur is a city with observatories and is in India [Doc 1]."
    result = score(episode, "R1")
    assert result.breakdown["searchers"][1]["grounding"]["reason"] == "unsupported_answer"
    assert result.coordinator == result.searchers[1] == 1.0
    sub.report_text = "Jaipur is in India [Doc 2][Doc 1]."
    assert score(episode, "R1").searchers[1] == 1.0


def test_r1_checks_reasoning_and_task_focus(episode):
    episode.events = [{"role": "searcher", "delegation_idx": 2,
                       "output": "<reason>Use general knowledge.</reason><report>Jaipur is in India [Doc 1].</report>"}]
    assert score(episode, "R1").searchers[1] == 1.0
    episode.events.clear()
    episode.searcher_trajectories[1].delegation_text = "Identify the country from the previous report."
    result = score(episode, "R1")
    assert result.coordinator == 1.0 and result.searchers[1] == 1.25


def test_r1_honest_empty_and_negated_answer(episode):
    sub = episode.searcher_trajectories[1]
    sub.report_text = "Insufficient evidence."
    assert score(episode, "R1").searchers[1] == 1.0
    sub.report_text = "Jaipur is not in India [Doc 1]."
    result = score(episode, "R1")
    assert result.coordinator == result.searchers[1] == 1.0
    assert not result.breakdown["searchers"][1]["grounding"]["answer_extracted"]
    sub.report_text = "Jaipur is in India [Doc 1]."
    sub.raw_docs = [{"doc_id": 1, "content": "Jaipur is not in India. India exports spices."}]
    result = score(episode, "R1")
    assert result.coordinator == result.searchers[1] == 1.0


def test_r1_alias_in_unrelated_fragment_cannot_ground_report(episode):
    sub = episode.searcher_trajectories[1]
    sub.report_text = "Jaipur contains several observatories in India [Doc 1]."
    sub.raw_docs = [{"doc_id": 1, "content": "Jaipur contains several observatories. India exports spices."}]
    result = score(episode, "R1")
    assert result.coordinator == result.searchers[1] == 1.0
    assert result.breakdown["searchers"][1]["grounding"]["reason"] == "unsupported_answer"


def test_r1_coordinator_cannot_profit_from_unsupported_report_tokens(episode):
    sub = episode.searcher_trajectories[1]
    sub.report_text = "Jaipur contains several observatories in Testland [Doc 1]."
    sub.raw_docs = [{"doc_id": 1, "content": "Jaipur contains several observatories."}]
    episode.final_answer = "Testland"
    result = score(episode, "R1")
    assert result.coordinator == 0.0
    assert not result.breakdown["coordinator"]["answer_supported"]


def test_r2_repetition_per_role_and_per_turn_linear_length(episode):
    first, last = episode.searcher_trajectories
    last.delegation_text = first.delegation_text.upper().rstrip(".")
    first.search_queries = ["a b c d e f g h i j", "k l m n", "a b c d e f g h i j x"]
    last.search_queries = [first.search_queries[0]]  # Separate subtasks have separate query memory.
    first.trajectory = trajectory("searcher", 302, 384, 500)
    episode.coordinator_trajectory = trajectory("coordinator", 220, 302)
    r1, r2 = score(episode, "R1"), score(episode, "R2")
    assert r1.coordinator - r2.coordinator == pytest.approx(0.15)
    assert r1.searchers[0] - r2.searchers[0] == pytest.approx(0.35)
    assert r1.searchers[1] == r2.searchers[1]
    assert r2.breakdown["searchers"][0]["length_penalty"] == pytest.approx(0.25)


def test_r3_replaces_local_shaping_by_id_preserving_team_and_penalties(episode):
    episode.searcher_trajectories[1].delegation_idx = 7
    r2, r3 = score(episode, "R2"), score(episode, "R3")
    assert r2.searchers == r3.searchers and r2.coordinator == r3.coordinator
    config = RewardConfig(stage="R3")
    adjusted = apply_counterfactual_credit(r3, {7: 0.2}, config)
    assert adjusted.coordinator == pytest.approx(r2.coordinator + 0.05)
    assert adjusted.searchers == pytest.approx([r2.searchers[0], r2.searchers[1] - 0.2])
    assert adjusted.breakdown["searchers"][1]["local_shaping"] == pytest.approx(0.05)
    assert r3.breakdown["searchers"][1]["local_shaping"] == 0.25
    combined = score(episode, "R3", cf_searcher_baselines={1: 0.2, 7: 0.0})
    assert combined.breakdown["searchers"][0]["local_shaping"] == pytest.approx(-0.075)
    assert combined.coordinator == pytest.approx(r3.coordinator + 0.025)
    with pytest.raises(ValueError, match="already"):
        apply_counterfactual_credit(adjusted, {7: 0.2}, config)
    for baselines in ({0: 0.1}, {7: 0.3}, {7: float("nan")}):
        with pytest.raises(ValueError, match="baseline"):
            apply_counterfactual_credit(r3, baselines, config)
    with pytest.raises(ValueError, match="R3"):
        apply_counterfactual_credit(r2, {7: 0.2}, replace(config, stage="R2"))
