import asyncio

import pytest

from envs.harness import Generation, MockPolicyBackend, PolicyBackendError, TwoAgentHarness
from envs.protocol import FEW_SHOT_MESSAGES, ProtocolError, has_reason_block, parse_action
from envs.retriever import SearchResult
from envs.single_agent import SingleAgentHarness
from scripts.smoke_test import MockChatMLTokenizer, ScriptedRetriever, harness_check

TOKENIZER = MockChatMLTokenizer()


class RecordingBackend(MockPolicyBackend):
    def __init__(self, turns):
        super().__init__(TOKENIZER, turns)
        self.prompts = []

    async def generate(self, role, input_ids, *, stop_token_id):
        self.prompts.append((role, TOKENIZER.decode(input_ids)))
        return await super().generate(role, input_ids, stop_token_id=stop_token_id)


def test_offline_harness_acceptance_cases():
    asyncio.run(harness_check(
        {"harness": {"max_delegations": 4, "max_searches_per_task": 2, "max_searches": 8}}, TOKENIZER,
    ))


def test_next_task_starts_with_zero_global_budget_and_no_prior_context():
    private_question = "PRIVATE GLOBAL QUESTION?"
    retriever = ScriptedRetriever()
    backend = RecordingBackend({
        "coordinator": ["<delegate>Find the observatory city.</delegate>",
                        "<delegate>Check a separate clue.</delegate>", "<answer>India</answer>"],
        "searcher": ["<search>observatory city</search>", "<report>Jaipur [Doc 1].</report>",
                     "<report>No search evidence for the separate clue.</report>"],
    })
    result = asyncio.run(TwoAgentHarness(TOKENIZER, backend, retriever, max_delegations=2,
                                         max_searches_per_task=2, max_searches=1).run_episode(private_question))
    assert result.termination_reason == "answered" and retriever.calls == [("observatory city", 1)]
    prompts = [prompt for role, prompt in backend.prompts if role == "searcher"]
    assert "Task: Check a separate clue." in prompts[-1]
    assert "[Budget: 0 searches left. You must output <report> now" in prompts[-1]
    assert "OBSERVATORY_SOURCE" not in prompts[-1] and "Jaipur" not in prompts[-1]
    assert all(private_question not in prompt for prompt in prompts)
    assert [sub.delegation_idx for sub in result.searcher_trajectories] == [1, 2]


def test_rejects_verbatim_global_question_as_delegation():
    question = "PRIVATE GLOBAL QUESTION?"
    backend = RecordingBackend({"coordinator": [f"<delegate>{question}</delegate>"]})
    result = asyncio.run(TwoAgentHarness(TOKENIZER, backend, ScriptedRetriever()).run_episode(question))
    assert result.protocol_error_code == "global_question_in_task"
    assert result.termination_reason == "protocol_error" and result.searcher_trajectories == []
    assert [role for role, _ in backend.prompts] == ["coordinator"]


def test_redacts_global_question_from_searcher_observation():
    question = "PRIVATE GLOBAL QUESTION?"

    class RepeatingRetriever(ScriptedRetriever):
        async def search_with_docs(self, query, *, doc_id_start=1):
            return SearchResult(f"[Doc {doc_id_start}] Title: Result\nSnippet: {question}",
                                [{"doc_id": doc_id_start, "content": question}])

    backend = RecordingBackend({
        "coordinator": ["<delegate>Find the observatory city.</delegate>", "<answer>India</answer>"],
        "searcher": ["<search>observatory city</search>", "<report>Evidence missing.</report>"],
    })
    result = asyncio.run(TwoAgentHarness(TOKENIZER, backend, RepeatingRetriever()).run_episode(question))
    assert result.raw_docs[0]["content"] == question
    assert all(question not in prompt for role, prompt in backend.prompts if role == "searcher")
    assert "Snippet: [redacted]" in TOKENIZER.decode(result.searcher_trajectories[0].trajectory.input_ids)


@pytest.mark.parametrize("error", ["protocol_error", "backend_error"])
def test_failed_searcher_subtrajectory_is_preserved(error):
    class FailedBackend(RecordingBackend):
        async def generate(self, role, input_ids, *, stop_token_id):
            if role == "searcher" and error == "backend_error":
                return Generation([], [], finish_reason="backend_error")
            return await super().generate(role, input_ids, stop_token_id=stop_token_id)

    backend = FailedBackend({"coordinator": ["<delegate>Find the city.</delegate>"], "searcher": ["<answer>Jaipur</answer>"]})
    result = asyncio.run(TwoAgentHarness(TOKENIZER, backend, ScriptedRetriever()).run_episode("Global question?"))
    assert result.termination_reason == error
    [sub] = result.searcher_trajectories
    assert sub.termination_reason == error and sub.report_text is None


@pytest.mark.parametrize("last,reason", [("<answer>India</answer>", "answered"),
                                         ("<search>Jaipur country</search>", "search_limit")])
def test_single_agent_budget_after_search(last, reason):
    backend = RecordingBackend({"single_agent": ["<search>observatory city</search>", last]})
    retriever = ScriptedRetriever()
    result = asyncio.run(SingleAgentHarness(TOKENIZER, backend, retriever, max_searches=1).run_episode("Global question?"))
    assert result.termination_reason == reason and result.num_searches == 1
    assert "[Budget: 1 searches left]" in backend.prompts[0][1]
    assert "[Budget: 0 searches left. You must output <answer> now.]" in backend.prompts[-1][1]
    assert retriever.calls == [("observatory city", 1)]


def test_single_agent_handles_raised_policy_backend_error():
    class FailedBackend(RecordingBackend):
        async def generate(self, role, input_ids, *, stop_token_id):
            raise PolicyBackendError("unavailable")

    result = asyncio.run(SingleAgentHarness(TOKENIZER, FailedBackend({}), ScriptedRetriever())
                         .run_episode("Global question?"))
    assert result.termination_reason == "backend_error" and result.final_answer is None


def test_few_shots_preserve_role_boundaries_and_thought_blocks():
    for role, examples in FEW_SHOT_MESSAGES.items():
        assert [speaker for speaker, _ in examples] == ["user", "assistant"] * (len(examples) // 2)
        for speaker, message in examples:
            if speaker == "user":
                assert "[Budget:" in message
                continue
            assert message.startswith("<reason>") and "</reason>" in message
            parse_action(role, message)
    searcher_examples = [text for speaker, text in FEW_SHOT_MESSAGES["searcher"] if speaker == "user"]
    assert sum(message.startswith("Task:") for message in searcher_examples) == 2
    assert all("Question:" not in message for message in searcher_examples)
    assert all(f"[Doc {i}]" in searcher_examples[-1] for i in (4, 5, 6))


def test_empty_first_search_leaves_first_doc_number_available():
    class EmptyFirst(ScriptedRetriever):
        async def search_with_docs(self, query, *, doc_id_start=1):
            if query == "empty":
                self.calls.append((query, doc_id_start))
                return SearchResult("[No search results]")
            return await super().search_with_docs(query, doc_id_start=doc_id_start)

    retriever = EmptyFirst()
    backend = RecordingBackend({
        "coordinator": ["<delegate>Locate the observatory city.</delegate>", "<answer>Jaipur</answer>"],
        "searcher": ["<search>empty</search>", "<search>observatory city</search>", "<report>Jaipur [Doc 1].</report>"],
    })
    result = asyncio.run(TwoAgentHarness(TOKENIZER, backend, retriever).run_episode("Global question?"))
    assert result.final_answer == "Jaipur"
    assert retriever.calls == [("empty", 1), ("observatory city", 1)]
    [sub] = result.searcher_trajectories
    assert [doc["doc_id"] for doc in sub.raw_docs] == [1, 2, 3]
    context = TOKENIZER.decode(sub.trajectory.input_ids)
    assert "[No search results]\n[Budget: 1 searches left for this task]" in context



@pytest.mark.parametrize(("response", "coverage"), [
    ("<reason>Evidence supports this.</reason><answer>India</answer>", True),
    ("<reason>  </reason><answer>India</answer>", False),
    ("<reason>Unclosed block<answer>India</answer>", False),
    ("<think>Legacy tag</think><answer>India</answer>", False),
])
def test_reason_coverage_requires_nonempty_closed_protocol_block(response, coverage):
    assert has_reason_block(response) is coverage
    if coverage:
        assert parse_action("coordinator", response).content == "India"
    else:
        with pytest.raises(ProtocolError):
            parse_action("coordinator", response)
