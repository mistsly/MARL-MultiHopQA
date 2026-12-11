"""A two-agent episode runner with online ChatML token trajectories."""

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from envs.protocol import (
    FEW_SHOT_MESSAGES, ProtocolError, SYSTEM_PROMPTS, delegation_budget, parse_action, search_budget,
)
from envs.retriever import BaseRetriever

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOS_TOKEN = "<|endoftext|>"


@dataclass
class AgentTrajectory:
    role: str
    input_ids: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    logprobs: list[float | None] = field(default_factory=list)
    turn_spans: list[tuple[int, int]] = field(default_factory=list)

    @property
    def total_gen_tokens(self):
        return sum(end - start for start, end in self.turn_spans)

    def append_context(self, ids: Sequence[int]) -> None:
        self.input_ids.extend(ids)
        self.loss_mask.extend([0] * len(ids))
        self.logprobs.extend([None] * len(ids))

    def append_generation(self, generation: "Generation") -> None:
        start = len(self.input_ids)
        self.input_ids.extend(generation.token_ids)
        self.loss_mask.extend([1] * len(generation.token_ids))
        self.logprobs.extend(generation.logprobs)
        self.turn_spans.append((start, len(self.input_ids)))


@dataclass
class SearcherSubTrajectory:
    delegation_idx: int
    delegation_text: str
    trajectory: AgentTrajectory
    search_queries: list[str] = field(default_factory=list)
    raw_docs: list[dict] = field(default_factory=list)
    report_text: str | None = None
    termination_reason: Literal["reported", "search_limit", "protocol_error", "backend_error"] = "reported"


@dataclass
class EpisodeResult:
    coordinator_trajectory: AgentTrajectory
    searcher_trajectories: list[SearcherSubTrajectory] = field(default_factory=list)
    final_answer: str | None = None
    termination_reason: str = ""
    events: list[dict] = field(default_factory=list)
    protocol_error_code: str | None = None

    @property
    def num_delegations(self):
        return len(self.searcher_trajectories)

    @property
    def num_searches(self):
        return sum(len(sub.search_queries) for sub in self.searcher_trajectories)

    @property
    def search_queries(self):
        return [query for sub in self.searcher_trajectories for query in sub.search_queries]

    @property
    def raw_docs(self):
        return [doc for sub in self.searcher_trajectories for doc in sub.raw_docs]

    @property
    def total_gen_tokens(self):
        return self.coordinator_trajectory.total_gen_tokens + sum(
            sub.trajectory.total_gen_tokens for sub in self.searcher_trajectories
        )


@dataclass(frozen=True)
class Generation:
    token_ids: Sequence[int]
    logprobs: Sequence[float | None]
    finish_reason: str | None = None
    stop_token_id: int | None = None
    diagnostics: dict | None = None


class PolicyBackendError(RuntimeError):
    """A policy request failed and its diagnostics were recorded."""


class BasePolicyBackend(ABC):
    @abstractmethod
    async def generate(
        self, role: str, input_ids: Sequence[int], *, stop_token_id: int,
    ) -> Generation:
        """Return the sampled IDs and corresponding logprobs, including any sampled stop ID."""


class MockPolicyBackend(BasePolicyBackend):
    def __init__(self, tokenizer, turns: Mapping[str, Sequence[str]]):
        self.tokenizer = tokenizer
        self.turns = {role: deque(outputs) for role, outputs in turns.items()}

    async def generate(self, role, input_ids, *, stop_token_id):
        replies = self.turns.get(role)
        if not replies:
            raise RuntimeError(f"No scripted turn left for {role}")
        ids = self.tokenizer.encode(replies.popleft(), add_special_tokens=False)
        if stop_token_id in ids:
            ids = ids[:ids.index(stop_token_id)]
        ids.append(stop_token_id)
        return Generation(ids, [0.0] * len(ids))


def redact_question(text, question):
    return text.replace(question, "[redacted]") if question else text


class ChatML:
    def __init__(self, tokenizer, backend, *, few_shot=False):
        self.tokenizer = tokenizer
        self.backend = backend
        self.few_shot = few_shot
        self.im_start, self.im_end = self._marker_id(IM_START), self._marker_id(IM_END)
        self.turn_stop = self._resolve_turn_stop()

    def _resolve_turn_stop(self):
        ids = self._encode(EOS_TOKEN)
        if len(ids) == 1 and self.tokenizer.decode(ids, skip_special_tokens=False) == EOS_TOKEN:
            return ids[0]
        return self.im_end

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _marker_id(self, marker):
        ids = self._encode(marker)
        if len(ids) != 1 or self.tokenizer.decode(ids, skip_special_tokens=False) != marker:
            raise ValueError(f"Tokenizer must encode {marker} as a single ChatML token")
        return ids[0]

    def _message(self, trajectory, role, content):
        # Keep literal delimiters from questions, peers or web results inside the message.
        content = content.replace("<|", "<\u200b|")
        trajectory.append_context([
            self.im_start, *self._encode(f"{role}\n{content}"),
            self.im_end, *self._encode("\n"),
        ])

    def start(self, role, system_prompt, initial_message, *, private_question=""):
        trajectory = AgentTrajectory(role)
        self._message(trajectory, "system", redact_question(system_prompt, private_question))
        if self.few_shot:
            for speaker, text in FEW_SHOT_MESSAGES[role]:
                self._message(trajectory, speaker, redact_question(text, private_question))
        self._message(trajectory, "user", redact_question(initial_message, private_question))
        return trajectory

    def user_message(self, trajectory, content):
        self._message(trajectory, "user", content)

    def _assistant_prefix(self, trajectory):
        trajectory.append_context([self.im_start, *self._encode("assistant\n")])

    def replay_assistant(self, trajectory, text):
        """Encode a recorded assistant action using the online ChatML framing."""
        self._assistant_prefix(trajectory)
        ids = [*self._encode(text.replace("<|", "<\u200b|")), self.turn_stop]
        trajectory.append_generation(Generation(ids, [None] * len(ids)))
        trajectory.append_context(self._encode("\n"))

    async def act(self, trajectory, events, *, delegation_idx=None):
        self._assistant_prefix(trajectory)
        generation = await self.backend.generate(
            trajectory.role, tuple(trajectory.input_ids), stop_token_id=self.turn_stop,
        )
        ids = generation.token_ids
        if self.turn_stop in ids[:-1] or len(ids) != len(generation.logprobs):
            raise ValueError("Policy must return one logprob per sampled ID and stop at the first turn stop")
        if ids:
            trajectory.append_generation(generation)
        if not ids or ids[-1] != self.turn_stop:
            # Length caps and omitted stops still need the turn delimiter in context.
            # Only tokens actually sampled by the policy carry a loss or logprob.
            trajectory.append_context([self.turn_stop])
        trajectory.append_context(self._encode("\n"))

        stop_ids = (self.turn_stop, self.im_end, generation.stop_token_id)
        text = self.tokenizer.decode(
            ids[:-1] if ids and ids[-1] in stop_ids else ids,
            skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        event = {"role": trajectory.role, "output": text,
                 "finish_reason": generation.finish_reason,
                 "stop_token_id": ids[-1] if ids and ids[-1] in stop_ids else generation.stop_token_id,
                 "generated_tokens": len(ids), "parsed_action": None}
        if delegation_idx is not None:
            event["delegation_idx"] = delegation_idx
        if generation.diagnostics is not None:
            event["gateway"] = generation.diagnostics
        events.append(event)
        if generation.finish_reason == "backend_error":
            raise PolicyBackendError("Policy request failed")
        if generation.finish_reason == "length":
            raise ProtocolError("generation_length", "Generation reached its token limit")
        action = parse_action(trajectory.role, text)
        event["parsed_action"] = {"tag": action.tag, "content": action.content}
        return action


class TwoAgentHarness:
    def __init__(
        self, tokenizer, backend: BasePolicyBackend, retriever: BaseRetriever, *,
        max_delegations: int = 4, max_searches_per_task: int = 2,
        max_searches: int | None = None, few_shot: bool = False, system_prompts=None,
    ):
        if max_searches is None:
            max_searches = max_delegations * max_searches_per_task
        if min(max_delegations, max_searches_per_task, max_searches) < 0:
            raise ValueError("Episode budgets must be nonnegative")
        self.retriever = retriever
        self.system_prompts = SYSTEM_PROMPTS if system_prompts is None else system_prompts
        self.max_delegations = max_delegations
        self.max_searches_per_task = max_searches_per_task
        self.max_searches = max_searches
        self.chat = ChatML(tokenizer, backend, few_shot=few_shot)
        self.im_end = self.chat.im_end

    async def _run_searcher(self, sub, events, question, remaining):
        trajectory = self.chat.start(
            "searcher", self.system_prompts["searcher"],
            f"Task: {sub.delegation_text}\n{search_budget(remaining, for_task=True)}", private_question=question,
        )
        sub.trajectory = trajectory

        try:
            while True:
                action = await self.chat.act(trajectory, events, delegation_idx=sub.delegation_idx)
                if action.tag == "report":
                    sub.report_text = action.content
                    return sub
                if remaining == 0:
                    sub.termination_reason = "search_limit"
                    return sub

                retrieved = await self.retriever.search_with_docs(
                    action.content, doc_id_start=len(sub.raw_docs) + 1,
                )
                sub.search_queries.append(action.content)
                sub.raw_docs.extend(retrieved.raw_docs)
                visible_observation = redact_question(retrieved.observation, question)
                events.append({"query": action.content, "observation": visible_observation,
                               "raw_docs": retrieved.raw_docs, "cache_hit": retrieved.cache_hit,
                               "delegation_idx": sub.delegation_idx})
                remaining -= 1
                budget = search_budget(remaining, for_task=True)
                self.chat.user_message(trajectory, f"Search observation:\n{visible_observation}\n{budget}")
        except ProtocolError:
            sub.termination_reason = "protocol_error"
            raise
        except PolicyBackendError:
            sub.termination_reason = "backend_error"
            raise

    async def run_searcher_task(self, delegation, *, question, prior_searches=0, delegation_idx=1):
        """Replay a fixed delegation with the original remaining budget and a fresh context."""
        if not 0 <= prior_searches <= self.max_searches:
            raise ValueError("prior_searches exceeds the episode search budget")
        sub = SearcherSubTrajectory(delegation_idx, delegation, AgentTrajectory("searcher"))
        events = []
        remaining = min(self.max_searches_per_task, self.max_searches - prior_searches)
        try:
            await self._run_searcher(sub, events, question, remaining)
        except (ProtocolError, PolicyBackendError):
            pass  # The core records the specific failure on the subtrajectory.
        return sub, events

    async def run_episode(self, question: str) -> EpisodeResult:
        coordinator = self.chat.start(
            "coordinator", self.system_prompts["coordinator"],
            f"Question: {question}\n{delegation_budget(self.max_delegations)}",
        )
        result = EpisodeResult(coordinator)

        try:
            while True:
                decision = await self.chat.act(coordinator, result.events)
                if decision.tag == "answer":
                    result.final_answer = decision.content
                    result.termination_reason = "answered"
                    break
                if result.num_delegations >= self.max_delegations:
                    result.termination_reason = "delegation_limit"
                    break
                if question and question in decision.content:
                    raise ProtocolError("global_question_in_task", "Delegate a focused task without the global question")

                idx = result.num_delegations + 1
                remaining = min(self.max_searches_per_task, self.max_searches - result.num_searches)
                sub = SearcherSubTrajectory(idx, decision.content, AgentTrajectory("searcher"))
                result.searcher_trajectories.append(sub)
                result.events[-1]["delegation_idx"] = idx
                await self._run_searcher(sub, result.events, question, remaining)
                if sub.termination_reason != "reported":
                    result.termination_reason = sub.termination_reason
                    break
                remaining = delegation_budget(self.max_delegations - result.num_delegations)
                self.chat.user_message(coordinator, f"Searcher report: {sub.report_text}\n{remaining}")
        except PolicyBackendError:
            result.termination_reason = "backend_error"
        except ProtocolError as exc:
            result.protocol_error_code = exc.code
            result.termination_reason = "protocol_error"
        return result
