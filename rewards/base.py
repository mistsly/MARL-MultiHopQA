"""Compose staged rewards from live Harness episodes or schema-v2 archives."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from envs.harness import EpisodeResult
from rewards.metrics import compute_answer_score, compute_em
from rewards.multihop_rewards import (
    apply_counterfactual_credit, focused_task, has_repeat, is_abstention,
    score_searcher_grounding, soft_length_cost,
)


@dataclass(frozen=True)
class RewardConfig:
    stage: Literal["R0", "R1", "R2", "R3"] = "R0"
    lambda_searcher: float = 0.25
    lambda_coord: float = 0.15
    repeat_penalty: float = 0.10
    repeat_threshold: float = 0.85
    soft_len_threshold: int = 220
    soft_len_max: int = 384
    soft_len_penalty: float = 0.10
    cf_weight: float = 0.25
    min_claim_overlap: float = 0.55
    min_overlap_tokens: int = 2
    intermediate_credit: float = 0.50

    def __post_init__(self):
        if self.stage not in ("R0", "R1", "R2", "R3"):
            raise ValueError(f"Unknown reward stage: {self.stage}")
        for name, maximum in (
            ("lambda_searcher", 0.25), ("lambda_coord", 0.15), ("repeat_penalty", 1.0),
            ("soft_len_penalty", 1.0), ("cf_weight", 1.0), ("intermediate_credit", 1.0),
        ):
            if not 0 <= getattr(self, name) <= maximum:
                raise ValueError(f"{name} must be in [0, {maximum}]")
        for name in ("repeat_threshold", "min_claim_overlap"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0 <= self.soft_len_threshold < self.soft_len_max or self.min_overlap_tokens < 1:
            raise ValueError("Invalid soft length limits or minimum evidence overlap")


@dataclass(frozen=True)
class EpisodeRewards:
    coordinator: float
    searchers: list[float]
    breakdown: dict


def _field(record, key, default=None):
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def _turn_lengths(trajectory, turns):
    spans = _field(trajectory, "turn_spans")
    if spans:
        return [end - start for start, end in spans]
    return [turn.get("qwen_generated_tokens", turn.get("generated_tokens", 0)) for turn in turns]


class RewardComposer:
    def __init__(self, config=None):
        self.config = config if config is not None else RewardConfig()

    def score(self, episode: EpisodeResult | Mapping, *, answer_aliases: Sequence[str] | None = None,
              question: str | None = None, cf_searcher_baselines: dict[int, float] | None = None) -> EpisodeRewards:
        """Score Searchers in rollout order. Counterfactual keys are delegation IDs."""
        config = self.config
        if isinstance(episode, Mapping) and episode.get("trajectory_schema_version", 2) != 2:
            raise ValueError("Expected a schema-v2 archive")
        if answer_aliases is None:
            answer_aliases = _field(episode, "answer_aliases")
        if answer_aliases is None or isinstance(answer_aliases, str):
            raise ValueError("Provide answer_aliases for a live EpisodeResult")
        aliases = tuple(answer_aliases)
        question = question if question is not None else _field(episode, "question", "")
        answer = _field(episode, "final_answer")
        termination = _field(episode, "termination_reason")
        subs = _field(episode, "searcher_trajectories", [])
        ids = [_field(sub, "delegation_idx") for sub in subs]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate delegation IDs")
        turns = _field(episode, "turns", _field(episode, "events", []))
        coordinator_turns, by_task = [], defaultdict(list)
        for turn in turns:
            if turn.get("role") == "coordinator":
                coordinator_turns.append(turn)
            elif turn.get("role") == "searcher":
                by_task[turn.get("delegation_idx")].append(turn)

        if termination != "answered":
            gate = termination or "unfinished"
        elif _field(episode, "protocol_error_code") or any(
            _field(sub, "termination_reason") != "reported" for sub in subs
        ) or any(turn.get(key) in ("protocol_error", "backend_error")
                 for turn in turns for key in ("finish_reason", "effective_finish_reason")):
            gate = "invalid_trajectory"
        else:
            gate = "abstention" if is_abstention(answer) else None

        team = 0.0 if gate else compute_answer_score(answer, aliases)
        use_local_credit = not gate and config.stage != "R0"
        final_aliases = (aliases if compute_em(answer, aliases) else (answer,)) if use_local_credit else ()
        coordinator = {"local_shaping": 0.0, "repeat_penalty": 0.0, "length_penalty": 0.0,
                       "answer_supported": False, "focused_delegations": False}
        searchers, previous_reports, tasks = [], [], []
        for idx, sub in zip(ids, subs, strict=True):
            task = _field(sub, "delegation_text", "")
            tasks.append(task)
            sub_turns = by_task[idx]
            item = {"delegation_idx": idx, "local_shaping": 0.0, "repeat_penalty": 0.0, "length_penalty": 0.0}
            if use_local_credit:
                grounding = score_searcher_grounding(
                    _field(sub, "report_text"), _field(sub, "raw_docs", []), aliases, config,
                    outputs=(turn.get("raw_content", turn.get("output")) for turn in sub_turns),
                    final_aliases=final_aliases,
                )
                item["grounding"] = grounding
                item["local_shaping"] = config.lambda_searcher * grounding["quality"]
                context = " ".join([question or "", *previous_reports]).strip()
                item["focused_task"] = focused_task(task, question, context)
                previous_reports.extend(grounding["report_claims"])
            if not gate and config.stage in ("R2", "R3"):
                if has_repeat(_field(sub, "search_queries", []), config.repeat_threshold):
                    item["repeat_penalty"] = config.repeat_penalty
                item["length_penalty"] = soft_length_cost(_turn_lengths(_field(sub, "trajectory"), sub_turns), config)
            item["reward"] = team + item["local_shaping"] - item["repeat_penalty"] - item["length_penalty"]
            searchers.append(item)

        if use_local_credit:
            coordinator["answer_supported"] = any(item["grounding"]["final_answer_supported"] for item in searchers)
            coordinator["focused_delegations"] = bool(subs) and all(item["focused_task"] for item in searchers)
            if coordinator["answer_supported"] and coordinator["focused_delegations"]:
                coordinator["local_shaping"] = config.lambda_coord
        if not gate and config.stage in ("R2", "R3"):
            if has_repeat(tasks, config.repeat_threshold, adjacent=True):
                coordinator["repeat_penalty"] = config.repeat_penalty
            coordinator["length_penalty"] = soft_length_cost(
                _turn_lengths(_field(episode, "coordinator_trajectory"), coordinator_turns), config,
            )
        coordinator["reward"] = team + coordinator["local_shaping"] - coordinator["repeat_penalty"] - coordinator["length_penalty"]
        rewards = EpisodeRewards(coordinator["reward"], [item["reward"] for item in searchers], {
            "stage": config.stage, "gate": gate, "team_reward": team,
            "coordinator": coordinator, "searchers": searchers,
        })
        if cf_searcher_baselines is not None:
            return apply_counterfactual_credit(rewards, cf_searcher_baselines, config)
        return rewards
