"""A two-agent episode runner with online ChatML token trajectories."""

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from envs.protocol import FEW_SHOT_MESSAGES, ProtocolError, SYSTEM_PROMPTS, parse_action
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
class EpisodeResult:
    trajectories: dict[str, AgentTrajectory]
    final_answer: str | None
    termination_reason: str
    num_delegations: int
    num_searches: int
    search_queries: list[str]
    raw_docs: list[dict] = field(default_factory=list)
    reports: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    protocol_error_code: str | None = None

    @property
    def total_gen_tokens(self):
        return sum(trajectory.total_gen_tokens for trajectory in self.trajectories.values())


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


class ChatML:
    def __init__(self, tokenizer, backend, *, few_shot=False):
        self.tokenizer = tokenizer
        self.backend = backend
        self.few_shot = few_shot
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

    def start(self, role, system_prompt, question):
        trajectory = AgentTrajectory(role)
        self._message(trajectory, "system", system_prompt)
        if self.few_shot:
            for speaker, text in FEW_SHOT_MESSAGES[role]:
                self._message(trajectory, speaker, text)
        self._message(trajectory, "user", f"Question: {question}")
        return trajectory

    def user_message(self, trajectory, content):
        self._message(trajectory, "user", content)

    async def act(self, trajectory, events):
        trajectory.append_context([self.im_start, *self._encode("assistant\n")])
        generation = await self.backend.generate(
            trajectory.role, tuple(trajectory.input_ids), stop_token_id=self.im_end,
        )
        ids = generation.token_ids
        if self.im_end in ids[:-1] or len(ids) != len(generation.logprobs):
            raise ValueError("Policy must return one logprob per sampled ID and stop at the first ChatML end")
        if ids:
            trajectory.append_generation(generation)
        if not ids or ids[-1] != self.im_end:
            # EOS, length caps and omitted stops still need the ChatML delimiter in context.
            # Only tokens actually sampled by the policy carry a loss or logprob.
            trajectory.append_context([self.im_end])
        trajectory.append_context(self._encode("\n"))

        stop_ids = (self.im_end, generation.stop_token_id)
        text = self.tokenizer.decode(
            ids[:-1] if ids and ids[-1] in stop_ids else ids,
            skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        event = {"role": trajectory.role, "output": text,
                 "finish_reason": generation.finish_reason,
                 "stop_token_id": ids[-1] if ids and ids[-1] in stop_ids else generation.stop_token_id,
                 "generated_tokens": len(ids), "parsed_action": None}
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

    async def run_episode(self, question: str) -> EpisodeResult:
        trajectories = {role: self.chat.start(role, prompt, question)
                        for role, prompt in self.system_prompts.items()}
        coordinator, searcher = trajectories["coordinator"], trajectories["searcher"]
        result = EpisodeResult(trajectories, None, "", 0, 0, [])

        def finish(reason, answer=None):
            result.termination_reason = reason
            result.final_answer = answer
            return result

        try:
            while True:
                decision = await self.chat.act(coordinator, result.events)
                if decision.tag == "answer":
                    return finish("answered", decision.content)
                if result.num_delegations >= self.max_delegations:
                    return finish("delegation_limit")
                result.num_delegations += 1
                self.chat.user_message(searcher, f"Coordinator delegation: {decision.content}")

                searches = 0
                while True:
                    action = await self.chat.act(searcher, result.events)
                    if action.tag == "report":
                        result.reports.append(action.content)
                        self.chat.user_message(coordinator, f"Searcher report: {action.content}")
                        break
                    if searches >= self.max_searches_per_task or result.num_searches >= self.max_searches:
                        return finish("search_limit")
                    searches += 1
                    result.num_searches += 1
                    result.search_queries.append(action.content)
                    retrieved = await self.retriever.search_with_docs(action.content)
                    result.raw_docs.extend(retrieved.raw_docs)
                    result.events.append({"query": action.content, "observation": retrieved.observation,
                                          "raw_docs": retrieved.raw_docs, "cache_hit": retrieved.cache_hit})
                    self.chat.user_message(searcher, f"Search observation:\n{retrieved.observation}")
        except PolicyBackendError:
            return finish("backend_error")
        except ProtocolError as exc:
            result.protocol_error_code = exc.code
            return finish("protocol_error")
