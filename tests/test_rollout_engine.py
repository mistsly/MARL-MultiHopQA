import asyncio
from types import SimpleNamespace

import pytest

from envs.harness import BasePolicyBackend, ChatML
from envs.protocol import SYSTEM_PROMPTS
from scripts.smoke_test import MockChatMLTokenizer
from train.rollout_engine import QWEN_STOP_IDS, align_completion


def completion(ids, stop, scored_ids):
    return SimpleNamespace(
        token_ids=ids, stop_reason=stop, finish_reason="stop",
        logprobs=[{token: SimpleNamespace(logprob=-0.5)} for token in scored_ids],
    )


@pytest.mark.parametrize(("ids", "stop", "scored", "expected"), [
    ([20, 151645], 151645, [20, 151645], [20, 151645]),
    ([20, 151643], None, [20, 151643], [20, 151643]),
    ([20], 151645, [20, 151645], [20, 151645]),
    ([20], 151645, [20], [20]),
])
def test_stop_alignment(ids, stop, scored, expected):
    generation = align_completion(completion(ids, stop, scored))
    assert generation.token_ids == expected
    assert generation.logprobs == [-0.5] * len(expected)
    assert generation.stop_token_id in QWEN_STOP_IDS


def test_omitted_stop_is_only_chatml_context():
    tokenizer = MockChatMLTokenizer()

    class OmittedStopBackend(BasePolicyBackend):
        async def generate(self, role, input_ids, *, stop_token_id):
            ids = tokenizer.encode("<answer>Tokyo</answer>")
            return align_completion(completion(ids, 151645, ids))

    chat = ChatML(tokenizer, OmittedStopBackend())
    trajectory = chat.start("coordinator", SYSTEM_PROMPTS["coordinator"], "Question: Which city?")
    action = asyncio.run(chat.act(trajectory, []))
    assert action.content == "Tokyo"
    start, end = trajectory.turn_spans[0]
    assert all(trajectory.loss_mask[start:end]) and trajectory.loss_mask[end] == 0
    assert trajectory.input_ids[end] == chat.im_end and trajectory.logprobs[end] is None
