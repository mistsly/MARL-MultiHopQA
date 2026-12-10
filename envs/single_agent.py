"""Single-agent ReAct baseline using the shared ChatML and budget format."""

from dataclasses import dataclass, field

from envs.harness import AgentTrajectory, BasePolicyBackend, ChatML, PolicyBackendError
from envs.protocol import ProtocolError, SINGLE_AGENT_SYSTEM_PROMPT, search_budget
from envs.retriever import BaseRetriever


@dataclass
class SingleAgentEpisodeResult:
    trajectory: AgentTrajectory
    final_answer: str | None = None
    termination_reason: str = ""
    search_queries: list[str] = field(default_factory=list)
    raw_docs: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    protocol_error_code: str | None = None

    @property
    def num_searches(self):
        return len(self.search_queries)

    @property
    def total_gen_tokens(self):
        return self.trajectory.total_gen_tokens


class SingleAgentHarness:
    def __init__(
        self, tokenizer, backend: BasePolicyBackend, retriever: BaseRetriever, *,
        max_searches: int = 8, few_shot: bool = False,
    ):
        if max_searches < 0:
            raise ValueError("Search budget must be nonnegative")
        self.chat = ChatML(tokenizer, backend, few_shot=few_shot)
        self.retriever = retriever
        self.max_searches = max_searches

    async def run_episode(self, question: str) -> SingleAgentEpisodeResult:
        trajectory = self.chat.start(
            "single_agent", SINGLE_AGENT_SYSTEM_PROMPT,
            f"Question: {question}\n{search_budget(self.max_searches)}",
        )
        result = SingleAgentEpisodeResult(trajectory)

        try:
            while True:
                action = await self.chat.act(trajectory, result.events)
                if action.tag == "answer":
                    result.final_answer = action.content
                    result.termination_reason = "answered"
                    break
                if result.num_searches >= self.max_searches:
                    result.termination_reason = "search_limit"
                    break
                retrieved = await self.retriever.search_with_docs(action.content)
                result.search_queries.append(action.content)
                result.raw_docs.extend(retrieved.raw_docs)
                result.events.append({"query": action.content, "observation": retrieved.observation,
                                      "raw_docs": retrieved.raw_docs, "cache_hit": retrieved.cache_hit})
                budget = search_budget(self.max_searches - result.num_searches)
                self.chat.user_message(trajectory, f"Search observation:\n{retrieved.observation}\n{budget}")
        except PolicyBackendError:
            result.termination_reason = "backend_error"
        except ProtocolError as exc:
            result.protocol_error_code = exc.code
            result.termination_reason = "protocol_error"
        return result
