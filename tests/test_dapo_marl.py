import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
import yaml

from envs.harness import EOS_TOKEN, IM_END, IM_START, Generation, MockPolicyBackend, TwoAgentHarness
from rewards.base import RewardComposer, RewardConfig
from scripts.smoke_test import ScriptedRetriever
from train import run_dapo_marl as dapo


def settings(**updates):
    return {**yaml.safe_load((dapo.ROOT / "configs/dapo_marl.yaml").read_text()), **updates}


class ByteTokenizer:
    specials = {IM_START: 256, IM_END: 257, EOS_TOKEN: 258}

    def encode(self, text, **kwargs):
        pattern = "|".join(map(re.escape, self.specials))
        return [token for part in re.split(f"({pattern})", text)
                for token in ([self.specials[part]] if part in self.specials else part.encode())]

    def decode(self, ids, **kwargs):
        decoded, pending = [], bytearray()
        specials = {token: text for text, token in self.specials.items()}
        for token in ids:
            if token in specials:
                decoded.extend((pending.decode(), specials[token]))
                pending.clear()
            else:
                pending.append(token)
        return "".join(decoded) + pending.decode()


def make_base():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=259, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=4096, eos_token_id=258, pad_token_id=0,
    ))


def make_adapters(tmp, mode):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(10)
    base = make_base()
    base.config.save_pretrained(tmp / "base")
    base.name_or_path = str(tmp / "base")
    start = get_peft_model(deepcopy(base), LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    paths = {}
    for role in dapo.ROLES:
        # Give both references nonzero and different weights.
        with torch.no_grad():
            for name, p in start.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.01)
        paths[role] = tmp / role
        start.save_pretrained(paths[role])
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return dapo.load_adapters(base, paths, settings(adapter_mode=mode))


def test_chunked_logprob_entropy_and_gradient_against_full_float32(monkeypatch):
    torch.manual_seed(3)
    states = torch.randn(11, 8, requires_grad=True)
    weight = torch.randn(37, 8)
    targets = torch.randint(37, (11,))
    full = F.log_softmax(states @ weight.T, dim=-1)
    expected = full.gather(1, targets[:, None]).squeeze(1)
    expected_entropy = -(full.exp() * full).sum(-1)
    expected_gradient, = torch.autograd.grad(expected.sum(), states)
    calls = []
    linear = F.linear

    def narrow(chunk, weights):
        calls.append(chunk.shape[0])
        return linear(chunk, weights)

    monkeypatch.setattr(F, "linear", narrow)
    actual, entropy = dapo.chunked_logprobs_entropy(states, targets, weight, chunk_size=4)
    actual.sum().backward()
    assert (actual - expected).abs().max() < 1e-5
    assert (entropy - expected_entropy).abs().max() < 1e-5
    assert (states.grad - expected_gradient).abs().max() < 1e-5
    assert calls == [4, 4, 3, 3, 4, 4]


def test_clip_higher_and_turn_normalization():
    new = torch.tensor([1.25, 1.30, 0.75, 0.85]).log().requires_grad_()
    objective, clipped = dapo.clipped_objective(new, torch.zeros(4), torch.tensor([1., 1., -1., -1.]), .2, .28)
    assert objective.tolist() == pytest.approx([1.25, 1.28, -0.8, -0.85])
    assert clipped.tolist() == [False, True, True, False]
    objective.sum().backward()
    assert new.grad.tolist() == pytest.approx([1.25, 0., 0., -0.85])
    vals = torch.tensor([1., 2., 3., 10.])
    token, nt = dapo.reduce_token_loss(vals, [3, 1], "token")
    turn, ns = dapo.reduce_token_loss(vals, [3, 1], "turn")
    assert (token.item() / nt, turn.item() / ns) == (4., 6.)


def test_zero_variance_filter_respects_attempt_budget():
    tokenizer = ByteTokenizer()
    rows = [{"id": str(i), "question": f"Question {i}?", "answer_aliases": ["India"], "hops": 2}
            for i in range(4)]
    opts = settings(questions_per_step=1, group_size=2, dynamic_sampling_max_resample_factor=3,
                    hop_weights={2: 1, 3: 0, 4: 0})
    sampler = dapo.HopSampler(rows, opts["hop_weights"], 42)
    called = []

    def harness_factory():
        backend = MockPolicyBackend(tokenizer, {"coordinator": ["<answer>Peru</answer>"]})
        harness = TwoAgentHarness(tokenizer, backend, ScriptedRetriever())

        class RecordingHarness:
            async def run_episode(self, q):
                called.append(q)
                return await harness.run_episode(q)
        return RecordingHarness()

    groups, samples, stat = asyncio.run(dapo.collect_groups(
        sampler, harness_factory, RewardComposer(RewardConfig()), opts, dapo.ROLES,
        asyncio.Semaphore(2), sampler.rng,
    ))
    assert groups == samples == []
    assert stat["zero_var_skip_rate"] == 1 and stat["groups_attempted"] == 3
    assert len(called) == 6 and len(set(called)) == 3
    assert dapo.standardized([[1], [1]]) == [[0], [0]]


def test_role_selection_and_lora_ids():
    cfg = settings(update_schedule="alternating", alternating_interval=2)
    assert [dapo.active_roles(cfg, i) for i in range(5)] == [
        ("coordinator",), ("coordinator",), ("searcher",), ("searcher",), ("coordinator",),
    ]
    assert dapo.active_roles(settings(), 3) == dapo.ROLES
    assert [list(dapo.adapter_ids(v, "multi").values()) for v in range(3)] == [[1, 2], [3, 4], [5, 6]]
    assert dapo.adapter_ids(2, "shared") == dict.fromkeys(dapo.ROLES, 5)
    backend = dapo.VLLMPolicyBackend(None, stop_token_ids=[151643])
    sampled = backend.with_sampling(temperature=1.0, top_p=1.0, seed=0)
    assert sampled.stop_token_ids == (151643,)


class MockEngine:
    def __init__(self, adapters):
        self.adapters = adapters
        self.engine = self
        self.lora_requests = {}
        self.loaded = set()
        self.history = []
        self.asleep = False

    async def add_lora(self, request):
        assert not self.asleep and request.lora_int_id not in self.loaded
        assert (Path(request.lora_path) / "adapter_model.safetensors").is_file()
        self.loaded.add(request.lora_int_id)
        self.history.append(request.lora_int_id)
        return True

    async def remove_lora(self, adapter_id):
        self.loaded.remove(adapter_id)
        return True

    async def sleep(self, level):
        assert level == 1 and not self.asleep
        self.asleep = True

    async def wake_up(self):
        assert self.asleep
        self.asleep = False


class LikelihoodMock(MockPolicyBackend):
    async def generate(self, role, input_ids, *, stop_token_id):
        raw = await super().generate(role, input_ids, stop_token_id=stop_token_id)
        assert not self.engine.asleep and self.engine.lora_requests[role].lora_int_id in self.engine.loaded
        adapters = self.engine.adapters
        adapters.activate(role)
        model = adapters.model.get_base_model()
        model.eval()
        input_tensor = torch.tensor([list(input_ids) + list(raw.token_ids)])
        with torch.no_grad():
            hidden = model.get_decoder()(input_ids=input_tensor, use_cache=False).last_hidden_state
            relevant = hidden[0, len(input_ids) - 1:-1]
            logits = relevant @ model.get_output_embeddings().weight.T
            old = F.log_softmax(logits.float(), -1).gather(1, torch.tensor(raw.token_ids)[:, None]).flatten()
        return Generation(raw.token_ids, old.tolist(), finish_reason="stop")


@pytest.mark.parametrize(("schedule", "stage", "mode", "norm"), [
    ("sync", "R3", "multi", "token"),
    ("alternating", "R0", "multi", "token"),
    ("sync", "R0", "shared", "turn"),
])
def test_two_step_tiny_qwen_cpu_dapo(tmp_path, schedule, stage, mode, norm, monkeypatch):
    adapters = make_adapters(tmp_path, mode)
    engine = MockEngine(adapters)
    tokenizer = ByteTokenizer()
    cfg = settings(update_schedule=schedule, reward_stage=stage, adapter_mode=mode, loss_norm=norm,
                   group_size=2, questions_per_step=1,
                   max_steps=2, cf_prob=1.0, cf_rollouts=2, save_every_steps=1, eval_every_steps=1,
                   hop_weights={2: 1, 3: 0, 4: 0}, chunk_size=19)
    snapshots = dapo.AdapterSnapshots(
        tmp_path / "runtime", adapters,
        lambda name, adapter_id, path: SimpleNamespace(lora_int_id=adapter_id, lora_path=path),
    )
    calls = []
    retriever = ScriptedRetriever()
    raw_search = ["<search>Jaipur country</search>", "<report>Jaipur is in India [Doc 1].</report>"]

    class Harness(TwoAgentHarness):
        async def run_episode(self, question):
            calls.append(("episode", question))
            return await super().run_episode(question)

        async def run_searcher_task(self, delegation, **kwargs):
            calls.append(("cf", delegation, kwargs["prior_searches"]))
            return await super().run_searcher_task(delegation, **kwargs)

    def factory():
        trial = sum(call[0] == "episode" for call in calls)
        # CF resamples only the searcher; every normal rollout still contains search.
        backend = LikelihoodMock(tokenizer, {
            "coordinator": ["<delegate>Identify the country containing Jaipur.</delegate>",
                            "<answer>India</answer>" if trial % 2 == 0 else "<answer>Peru</answer>"],
            "searcher": raw_search,
        })
        backend.engine = engine
        return Harness(tokenizer, backend, retriever)

    def forbidden_head(*args):
        pytest.fail("DAPO materialized the complete LM head")

    adapters.model.get_base_model().get_output_embeddings().register_forward_pre_hook(forbidden_head)
    previous = [(key, p.detach().clone()) for key, p in adapters.model.named_parameters()]
    learned = []
    original_step = dapo.train_step

    def track_step(*args, **kwargs):
        output = original_step(*args, **kwargs)
        learned.append({key: p.detach().clone() for key, p in adapters.model.named_parameters()})
        return output

    monkeypatch.setattr(dapo, "train_step", track_step)
    rows = [{"id": f"q{i}", "question": "What country is Jaipur located in?",
             "hops": 2, "answer_aliases": ["India"]} for i in range(3)]
    device = torch.device("cpu")
    updates = asyncio.run(dapo.run_training(
        settings=cfg, adapters=adapters, backend=engine, harness_factory=factory,
        sampler=dapo.HopSampler(rows, cfg["hop_weights"], 42), snapshots=snapshots,
        output=tmp_path, device=device, pad_token_id=0, eval_rows=rows[:1], eval_factory=factory,
    ))
    assert updates == 2 and engine.history == ([1, 3, 5] if mode == "shared" else [1, 2, 3, 4, 5, 6])
    assert [p.name for p in snapshots.root.iterdir()] == ["step_000002"]
    assert all((tmp_path / "checkpoints/step_000001" / name / "adapter_config.json").exists()
               for name in adapters.parameters)
    metrics = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [m["optimizer_steps"] for m in metrics] == [1, 2]
    assert all(m["logprob_diff_vllm_pt"] < 1e-5 and m["entropy"] > 0 and "eval_em" in m for m in metrics)
    assert [m["cf_rollouts"] for m in metrics] == ([4, 4] if stage == "R3" else [0, 0])
    assert all(call[1:] == ("Identify the country containing Jaipur.", 0) for call in calls if call[0] == "cf")
    for i, current in enumerate(learned):
        before = dict(previous) if i == 0 else learned[i - 1]
        active = dapo.active_roles(cfg, i)
        for role, name in adapters.current.items():
            changed = any(not torch.equal(before[key], tensor) for key, tensor in current.items()
                          if f".{name}." in key)
            assert changed == (role in active)
    for key, tensor in previous:
        if "sft_ref_" in key or "lora_" not in key:
            assert torch.equal(tensor, learned[-1][key])


def test_shared_trainable_is_same_but_role_refs_are_distinct(tmp_path):
    adapters = make_adapters(tmp_path, "shared")
    assert adapters.trainable_parameters(("coordinator",)) == adapters.trainable_parameters(("searcher",))
    for role in dapo.ROLES:
        adapters.activate(role, reference=True)
        assert adapters.model.active_adapter == dapo.REFERENCE_ADAPTERS[role]
        assert not any(p.requires_grad for p in adapters.model.parameters())


def test_logprob_mismatch_aborts_before_optimizer_update(tmp_path):
    adapters = make_adapters(tmp_path, "multi")
    parameters = adapters.trainable_parameters()
    before = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.AdamW(parameters)
    trajectory = dapo.AgentTrajectory("coordinator", input_ids=[256, 65, 258], loss_mask=[0, 1, 1],
                                      logprobs=[None, -0.01, -0.01], turn_spans=[(1, 3)])
    with pytest.raises(RuntimeError, match="logprob mismatch"):
        dapo.train_step(adapters, optimizer, [dapo.Sample(trajectory, 1.0)], settings(),
                        torch.device("cpu"), 0)
    assert all(torch.equal(p, initial) and p.grad is None for p, initial in zip(parameters, before, strict=True))
    assert not optimizer.state


def test_cuda_guard_lifecycle_with_cpu_stubs(monkeypatch):
    events = []

    class Guard:
        def __del__(self):
            events.append("release")

    class Backend:
        async def sleep(self, level):
            assert level == 1
            events.append("sleep")

        async def wake_up(self):
            events.append("wake")

    limit, used = 48 * dapo.GIB, 20 * dapo.GIB
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (limit - used, limit))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: used)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: used + 8 * dapo.GIB)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("trim"))

    allocated_bytes = 0

    def allocate(size, **kwargs):
        nonlocal allocated_bytes
        assert kwargs["device"].type == "cuda"
        allocated_bytes += size
        if "guard" not in events:
            events.append("guard")
        return Guard()

    monkeypatch.setattr(torch, "empty", allocate)
    budget = dapo.MemoryBudget(torch.device("cuda"), settings())

    async def failure():
        async with budget.training(Backend()):
            events.append("update")
            raise RuntimeError("optimizer failed")

    with pytest.raises(RuntimeError, match="optimizer failed"):
        asyncio.run(failure())
    assert allocated_bytes == int(16.5 * dapo.GIB)
    assert events[0] == "sleep" and events[1] == "guard"
    assert events[-3:] == ["update", "trim", "wake"]
    assert "release" in events[2:-3]
    assert budget.peak_gib == 28


def test_dynamic_vram_floor_and_reset_from_reference(tmp_path, monkeypatch):
    cfg = settings(target_vram_floor_gib=36.5, sleep_vram_guard_gib=0.0, vram_limit_gib=42.0)
    budget = dapo.MemoryBudget(torch.device("cuda"), cfg)
    assert budget._sleep_guard_bytes(int(18.5 * dapo.GIB)) == int(18.0 * dapo.GIB)
    assert budget._sleep_guard_bytes(int(40.0 * dapo.GIB)) == 0
    # Respects limit - 4.0 GiB safety cap even if target_vram_floor_gib is higher.
    high_cfg = settings(target_vram_floor_gib=41.0, sleep_vram_guard_gib=0.0, vram_limit_gib=42.0)
    high_budget = dapo.MemoryBudget(torch.device("cuda"), high_cfg)
    assert high_budget._sleep_guard_bytes(int(18.5 * dapo.GIB)) == int(19.5 * dapo.GIB)

    # Verify reset_from_reference restores mutated trainable adapters from frozen sft_ref.
    adapters = make_adapters(tmp_path, "multi")
    with torch.no_grad():
        for param in adapters.trainable_parameters():
            param.add_(5.0)
    copied = adapters.reset_from_reference()
    assert copied > 0
    named = dict(adapters.model.named_parameters())
    for role, target in dapo.ROLE_ADAPTERS.items():
        ref = dapo.REFERENCE_ADAPTERS[role]
        for key, param in named.items():
            if f".{target}." in key:
                assert torch.equal(param, named[key.replace(f".{target}.", f".{ref}.")])

    # Verify --runs parser.
    parsed = dapo.parse_run_specs(SimpleNamespace(
        runs=["configs/r0.yaml:outputs/r0", "configs/r1.yaml:outputs/r1"],
        config=Path("configs/dapo_marl.yaml"), output_dir=Path("outputs/default"),
    ))
    assert parsed == [(Path("configs/r0.yaml"), Path("outputs/r0")),
                      (Path("configs/r1.yaml"), Path("outputs/r1"))]
    # Verify auto residency mode selection.
    assert dapo.select_residency_mode(46.0, "auto") == "locked"
    assert dapo.select_residency_mode(41.0, "auto") == "locked"
    assert dapo.select_residency_mode(38.5, "auto") == "offload"
    assert dapo.select_residency_mode(38.5, "coresident") == "coresident"
    assert dapo.select_residency_mode(38.5, "locked") == "locked"

    # Verify locked mode never calls sleep(), wake_up(), or empty_cache().
    locked_events = []

    class ForbiddenBackend:
        async def sleep(self, level):
            locked_events.append("sleep")

        async def wake_up(self):
            locked_events.append("wake")

    locked_budget = dapo.MemoryBudget(torch.device("cpu"), cfg, residency_mode="locked")

    async def locked_step():
        async with locked_budget.training(ForbiddenBackend()):
            locked_events.append("update")

    asyncio.run(locked_step())
    assert locked_events == ["update"]

    # Verify Dr.GRPO advantage centering (no std amplification) and outcome-gated dynamic sampling.
    dr = dapo.standardized([[0.0], [0.04]], mode="dr_grpo")
    assert dr == [[pytest.approx(-0.02)], [pytest.approx(0.02)]]
    grpo = dapo.standardized([[0.0], [0.04]], mode="grpo")
    assert grpo == [[pytest.approx(-1.0)], [pytest.approx(1.0)]]

    def fake_rollout(em, team):
        return dapo.Rollout(None, dapo.EpisodeRewards(team, [team], {"team_reward": team}), em, team)

    assert not dapo.has_outcome_contrast([fake_rollout(0.0, 0.0), fake_rollout(0.0, 0.15)], min_spread=0.35)
    assert dapo.has_outcome_contrast([fake_rollout(0.0, 0.0), fake_rollout(1.0, 1.0)], min_spread=0.35)
    assert dapo.has_outcome_contrast([fake_rollout(0.0, 0.0), fake_rollout(0.0, 0.5)], min_spread=0.35)
    assert not dapo.has_outcome_contrast([fake_rollout(1.0, 1.0), fake_rollout(1.0, 1.0)], min_spread=0.35)

    # Verify episode-level loss_norm cancels length & subtask-count bias to exact 0.0 at ratio=1.
    win_coord = torch.full((10,), 0.75)
    fail_coord = torch.full((30,), -0.25)
    ep_loss_win, w1 = dapo.reduce_token_loss(-win_coord, [10], "episode", weight=1.0)
    ep_loss_fail, w2 = dapo.reduce_token_loss(-fail_coord, [10, 10, 10], "episode", weight=1.0)
    # 1 winning episode + 3 failing episodes (each 3x longer) -> exact 0.0 net loss under episode norm!
    assert (ep_loss_win + 3 * ep_loss_fail).item() == pytest.approx(0.0, abs=1e-6)
    assert w1 == 1.0 and w2 == 1.0
    tok_win, _ = dapo.reduce_token_loss(-win_coord, [10], "token")
    tok_fail, _ = dapo.reduce_token_loss(-fail_coord, [10, 10, 10], "token")
    # Under token norm, longer failing episodes produce a strictly positive (unlearning!) net loss.
    assert (tok_win + 3 * tok_fail).item() > 0.0
