"""Single-agent ReAct baseline using the shared ChatML interaction format."""

from envs.harness import BasePolicyBackend, ChatML, EpisodeResult
from envs.protocol import ProtocolError, SINGLE_AGENT_SYSTEM_PROMPT
from envs.retriever import BaseRetriever


class SingleAgentHarness:
    def __init__(
        self, tokenizer, backend: BasePolicyBackend, retriever: BaseRetriever, *,
        max_searches: int = 6, few_shot: bool = False,
    ):
        if max_searches < 0:
            raise ValueError("Search budget must be nonnegative")
        self.chat = ChatML(tokenizer, backend, few_shot=few_shot)
        self.retriever = retriever
        self.max_searches = max_searches

    async def run_episode(self, question: str) -> EpisodeResult:
        role = "single_agent"
        trajectory = self.chat.start(role, SINGLE_AGENT_SYSTEM_PROMPT, question)
        result = EpisodeResult({role: trajectory}, None, "", 0, 0, [])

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
                result.num_searches += 1
                result.search_queries.append(action.content)
                retrieved = await self.retriever.search_with_docs(action.content)
                result.raw_docs.extend(retrieved.raw_docs)
                result.events.append({"query": action.content, "observation": retrieved.observation,
                                      "raw_docs": retrieved.raw_docs})
                self.chat.user_message(trajectory, f"Search observation:\n{retrieved.observation}")
        except ProtocolError as exc:
            result.protocol_error_code = exc.code
            result.termination_reason = "protocol_error"
        return result
