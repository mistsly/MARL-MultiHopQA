"""A two-agent episode runner with online ChatML token trajectories."""

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from envs.protocol import ProtocolError, SYSTEM_PROMPTS, parse_action
from envs.retriever import BaseRetriever

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


@dataclass
class AgentTrajectory:
    role: str
    input_ids: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    logprobs: list[float | None] = field(default_factory=list)
    turn_spans: list[tuple[int, int]] = field(default_factory=list)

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
class EpisodeResult:
    trajectories: dict[str, AgentTrajectory]
    final_answer: str | None
    termination_reason: str
    num_delegations: int
    num_searches: int
    search_queries: list[str]


@dataclass(frozen=True)
class Generation:
    token_ids: Sequence[int]
    logprobs: Sequence[float]


class BasePolicyBackend(ABC):
    @abstractmethod
    async def generate(
        self, role: str, input_ids: Sequence[int], *, stop_token_id: int,
    ) -> Generation:
        """Use the role's policy and return sampled IDs through the stop token and their logprobs."""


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


class TwoAgentHarness:
    def __init__(
        self, tokenizer, backend: BasePolicyBackend, retriever: BaseRetriever, *,
        max_delegations: int = 4, max_searches_per_task: int = 2,
    ):
        if min(max_delegations, max_searches_per_task) < 0:
            raise ValueError("Episode budgets must be nonnegative")
        self.tokenizer = tokenizer
        self.backend = backend
        self.retriever = retriever
        self.max_delegations = max_delegations
        self.max_searches_per_task = max_searches_per_task
        self.im_start, self.im_end = self._marker_id(IM_START), self._marker_id(IM_END)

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

    async def _act(self, trajectory):
        trajectory.append_context([self.im_start, *self._encode("assistant\n")])
        generation = await self.backend.generate(
            trajectory.role, tuple(trajectory.input_ids), stop_token_id=self.im_end,
        )
        ids = generation.token_ids
        if (not ids or ids[-1] != self.im_end or self.im_end in ids[:-1]
                or len(ids) != len(generation.logprobs)):
            raise ValueError("Policy must return one final ChatML stop ID and one logprob per token")
        trajectory.append_generation(generation)
        trajectory.append_context(self._encode("\n"))
        text = self.tokenizer.decode(
            ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        return parse_action(trajectory.role, text)

    async def run_episode(self, question: str) -> EpisodeResult:
        trajectories = {role: AgentTrajectory(role) for role in SYSTEM_PROMPTS}
        for role, trajectory in trajectories.items():
            self._message(trajectory, "system", SYSTEM_PROMPTS[role])
            self._message(trajectory, "user", f"Question: {question}")

        coordinator = trajectories["coordinator"]
        searcher = trajectories["searcher"]
        queries = []
        delegations = 0

        def finish(reason, answer=None):
            return EpisodeResult(trajectories, answer, reason, delegations, len(queries), queries)

        try:
            while True:
                decision = await self._act(coordinator)
                if decision.tag == "answer":
                    return finish("answered", decision.content)
                if delegations >= self.max_delegations:
                    return finish("delegation_limit")
                delegations += 1
                self._message(searcher, "user", f"Coordinator delegation: {decision.content}")

                searches = 0
                while True:
                    action = await self._act(searcher)
                    if action.tag == "report":
                        self._message(coordinator, "user", f"Searcher report: {action.content}")
                        break
                    if searches >= self.max_searches_per_task:
                        return finish("search_limit")
                    searches += 1
                    queries.append(action.content)
                    observation = await self.retriever.search(action.content)
                    self._message(searcher, "user", f"Search observation:\n{observation}")
        except ProtocolError:
            return finish("protocol_error")
