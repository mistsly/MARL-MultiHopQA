import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import yaml

from envs.harness import IM_END, MockPolicyBackend, TwoAgentHarness
from envs.protocol import SYSTEM_PROMPTS, TEACHER_SYSTEM_PROMPTS
from scripts.build_sft_dataset import export_dataset
from scripts.collect_sft_raw import build_record
from scripts.smoke_test import MockChatMLTokenizer, ScriptedRetriever
from train import run_sft


@pytest.fixture
def teacher_record():
    tokenizer = MockChatMLTokenizer()
    row = {"id": "warmup", "question": "Which city contains the observatory?",
           "answer": "Jaipur", "answer_aliases": ["Jaipur"], "hops": 2}
    replies = {
        "coordinator": [
            "<reason>Locate it in an atlas.</reason><delegate>Find the observatory city.</delegate>",
            "<reason>The report gives the name.</reason><answer>Jaipur</answer>",
        ],
        "searcher": [
            "<reason>Find a source.</reason><search>observatory city</search>",
            "<reason>The source locates it.</reason><report>Jaipur [Doc 1].</report>",
        ],
    }

    def record(searcher=None, final=None):
        scripted = {**replies}
        if searcher is not None:
            scripted["searcher"] = searcher
        if final is not None:
            scripted["coordinator"] = [replies["coordinator"][0], final]
        backend = MockPolicyBackend(tokenizer, scripted)
        harness = TwoAgentHarness(tokenizer, backend, ScriptedRetriever(), few_shot=True,
                                  system_prompts=TEACHER_SYSTEM_PROMPTS)
        episode = asyncio.run(harness.run_episode(row["question"]))
        metadata = SimpleNamespace(config=SimpleNamespace(model="teacher"), temperature=0.2)
        return build_record(row, episode, metadata, tokenizer, 0.1)

    return tokenizer, record


def test_zero_shot_replay_ignores_teacher_ids_and_masks(teacher_record):
    tokenizer, record = teacher_record
    raw = record()
    teacher_context = raw["coordinator_trajectory"]["chatml_context"]
    assert teacher_context.count("assistant\n") > 2
    for trajectory in (raw["coordinator_trajectory"], raw["searcher_trajectories"][0]["trajectory"]):
        trajectory["input_ids"] = [-1]
        trajectory["loss_mask"] = [1]
    coord, search, summary = export_dataset([raw], tokenizer, max_length=6144)
    assert len(coord) == len(search) == 1
    for sample in coord + search:
        role = sample["role"]
        context = tokenizer.decode(sample["input_ids"])
        masked = tokenizer.decode([token for token, mask in zip(sample["input_ids"], sample["loss_mask"]) if mask])
        expected = [turn["raw_content"] + IM_END for turn in raw["turns"] if turn["role"] == role]
        assert context.startswith(f"<|im_start|>system\n{SYSTEM_PROMPTS[role]}{IM_END}\n")
        assert context.count("assistant\n") == 2
        assert masked == "".join(expected)
        assert not any(text in masked for text in (raw["question"], "[Budget:", "Search observation:", "Searcher report:"))
        assert context.count("[Budget:") == 2
        if role == "searcher":
            assert raw["question"] not in context
            assert "OBSERVATORY_SOURCE_1" in context and "OBSERVATORY_SOURCE_1" not in masked
    assert summary["mask_validation"]["checked"] == 2
    assert summary["mask_validation"]["failed"] == 0


def test_asymmetric_filter_and_empty_cap(teacher_record):
    tokenizer, record = teacher_record
    wrong = record(final="<reason>I misread the location.</reason><answer>Delhi</answer>")
    miss = record(
        searcher=["<reason>Look up the site.</reason><search>broad query</search>",
                  "<reason>The source is unhelpful.</reason><report>Insufficient evidence to answer.</report>"],
        final="<reason>The source did not answer.</reason><answer>Unknown</answer>",
    )
    bad_citation = deepcopy(wrong)
    bad_citation["searcher_trajectories"][0]["report_text"] = "Jaipur [Doc 7]."
    raw = [deepcopy(row) for row in [wrong] * 4 + [miss] * 2 + [bad_citation]]
    for index, row in enumerate(raw):
        row["question_id"] = str(index)
    coord, search, summary = export_dataset(raw, tokenizer, max_length=6144)
    assert not coord
    assert len(search) == 5
    assert sum(row["honest_empty_report"] for row in search) == 1
    assert summary["searcher"]["honest_empty_rate"] == 0.2
    assert {step["stage"]: step["rejected"] for step in summary["searcher"]["stages"]}["invalid_doc_citation"] == 1


@pytest.mark.parametrize(("change", "stage"), [
    ({"termination_reason": "backend_error"}, "not_answered"),
    ({"protocol_error_code": "role_violation"}, "protocol_or_backend_error"),
    ({"has_overlength_truncation": True}, "overlength"),
])
def test_global_filter_applies_to_both_roles(teacher_record, change, stage):
    tokenizer, record = teacher_record
    coord, search, summary = export_dataset([{**record(), **change}], tokenizer, max_length=6144)
    assert not coord and not search
    assert {step["stage"]: step["rejected"] for step in summary["global"]["stages"]}[stage] == 1


def test_missing_reason_eliminates_episode(teacher_record):
    tokenizer, record = teacher_record
    raw = record(final="<answer>Jaipur</answer>")
    coord, search, summary = export_dataset([raw], tokenizer, max_length=6144)
    assert not coord and not search and summary["global"]["stages"][-1]["rejected"] == 1


def test_warmup_cosine_steps_and_one_step_training():
    import torch

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=0.2)
    scheduler, warmup = run_sft.make_scheduler(optimizer, total_steps=8, warmup_ratio=0.25)
    rates = []
    for _ in range(8):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert warmup == 2 and rates[:3] == pytest.approx([0.1, 0.2, 0.2])
    assert all(a > b > 0 for a, b in zip(rates[2:], rates[3:]))
    assert scheduler.get_last_lr() == [0.0]
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=0.2)
    scheduler, warmup = run_sft.make_scheduler(optimizer, total_steps=1, warmup_ratio=0.08)
    assert warmup == 0 and scheduler.get_last_lr() == [0.2]


def test_cpu_sft_forward_backward_and_peft_export(tmp_path, monkeypatch, capsys):
    import torch
    from peft import PeftModel
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         max_position_embeddings=64, pad_token_id=0, eos_token_id=2)
    base = Qwen3ForCausalLM(config)
    base_path = tmp_path / "base"
    base.save_pretrained(base_path)
    base_config = run_sft.load_config(run_sft.DEFAULT_CONFIG)
    base_config["model_name_or_path"] = str(base_path)
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(base_config), encoding="utf-8")
    warmup = yaml.safe_load(run_sft.DEFAULT_SFT_CONFIG.read_text())
    sft_path = tmp_path / "sft.yaml"
    sft_path.write_text(yaml.safe_dump(warmup), encoding="utf-8")
    samples = [
        {"role": "coordinator", "input_ids": [1, 7, 5, 2, 9], "loss_mask": [0, 0, 1, 1, 0], "turn_spans": [[2, 4]]},
        {"role": "coordinator", "input_ids": [1, 6, 2], "loss_mask": [0, 1, 1], "turn_spans": [[1, 3]]},
    ]
    data_path = tmp_path / "data.jsonl"
    data_path.write_text("".join(json.dumps(sample) + "\n" for sample in samples), encoding="utf-8")
    assert run_sft.collate(samples, 0)["labels"].tolist() == [
        [-100, -100, 5, 2, -100], [-100, 6, 2, -100, -100],
    ]
    monkeypatch.setattr(run_sft, "load_tokenizer",
                        lambda *args, **kwargs: SimpleNamespace(pad_token_id=0, encode=lambda *a, **k: [2]))

    def forbid_full_head(*args, **kwargs):
        pytest.fail("Training invoked the full language-model head")

    base_attach = run_sft.attach_adapter

    def attach_with_head_guard(base_model, settings):
        base_model.get_output_embeddings().register_forward_pre_hook(forbid_full_head)
        adapter = base_attach(base_model, settings)
        assert base_model.is_gradient_checkpointing
        return adapter

    monkeypatch.setattr(run_sft, "attach_adapter", attach_with_head_guard)
    output = tmp_path / "coordinator"
    run_sft.run(SimpleNamespace(config=path, sft_config=sft_path, device="cpu", role="coordinator",
                                data=data_path, output_dir=output, epochs=1, lr=0.0001))
    stats = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert stats["supervised_tokens"] == 4 and stats["optimizer_steps"] == 1 and stats["loss"] > 0
    assert stats["warmup_steps"] == 0 and stats["last_update_lr"] == stats["peak_lr"] == 0.0001
    restored = PeftModel.from_pretrained(base, output)
    assert restored.peft_config["default"].r == 32 and restored.peft_config["default"].lora_alpha == 64
    assert any(torch.count_nonzero(weight) > 0 for name, weight in restored.named_parameters() if "lora_B" in name)
    assert not base.get_output_embeddings().weight.requires_grad
