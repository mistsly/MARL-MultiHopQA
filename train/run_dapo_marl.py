"""Single-device MARL DAPO using versioned vLLM rollouts and a resident PEFT trainer."""

import argparse
import asyncio
import gc
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random
from shutil import rmtree
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.harness import EOS_TOKEN, AgentTrajectory, EpisodeResult, TwoAgentHarness
from envs.retriever import build_retriever
from rewards.base import EpisodeRewards, RewardComposer, RewardConfig
from rewards.metrics import compute_em, compute_token_f1
from rewards.multihop_rewards import apply_counterfactual_credit, score_searcher_grounding
from scripts.probe_baseline import balanced_sample, load_config, load_tokenizer
from train.rollout_engine import VLLMPolicyBackend
from train.run_sft import causal_assistant_states, collate

ROLES = ("coordinator", "searcher")
ROLE_ADAPTERS = dict(zip(ROLES, ("adapter_coord", "adapter_search")))
REFERENCE_ADAPTERS = dict(zip(ROLES, ("sft_ref_coord", "sft_ref_search")))
GIB = 2**30


def chunked_logprobs_entropy(states, targets, weight, chunk_size=128):
    """Keep at most one [chunk_size, vocab] projection live on forward/backward."""
    def project(chunk, labels):
        logits = F.linear(chunk, weight).float()
        log_probs = F.log_softmax(logits, dim=-1)
        selected = log_probs.gather(1, labels[:, None]).squeeze(1)
        with torch.no_grad():
            entropy = -(log_probs.exp() * log_probs).sum(-1)
        return selected, entropy

    pieces = zip(states.split(chunk_size), targets.split(chunk_size), strict=True)
    results = [checkpoint(project, chunk, labels, use_reentrant=False)
               if torch.is_grad_enabled() and chunk.requires_grad else project(chunk, labels)
               for chunk, labels in pieces]
    logprobs, entropy = zip(*results, strict=True)
    return torch.cat(logprobs), torch.cat(entropy)


def clipped_objective(new, old, advantage, eps_low, eps_high):
    ratio = (new - old).clamp(-20.0, 20.0).exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return torch.minimum(ratio * advantage, clipped * advantage), ratio != clipped


def reduce_token_loss(values, turn_lengths, mode, weight=1.0):
    if mode == "token":
        return values.sum(), values.numel()
    if mode == "episode":
        return values.mean() * weight, weight
    return torch.stack([turn.mean() for turn in values.split(turn_lengths)]).sum(), len(turn_lengths)


def active_roles(settings, update_index):
    if settings["update_schedule"] == "sync":
        return ROLES
    return (ROLES[(update_index // settings["alternating_interval"]) % len(ROLES)],)


def standardized(rows, *, mode="grpo"):
    """Weight episodes equally. Each row may contain several independently scored subtasks."""
    center = mean(mean(row) for row in rows)
    if mode == "dr_grpo":
        return [[reward - center for reward in row] for row in rows]
    spread = sqrt(mean(mean((reward - center)**2 for reward in row) for row in rows))
    return [[(reward - center) / spread if spread >= 1e-6 else 0.0 for reward in row] for row in rows]


def has_outcome_contrast(rollouts, min_spread=0.35):
    """Require real team-outcome contrast so dense local shaping cannot bypass dynamic sampling."""
    ems = [row.em for row in rollouts]
    if 0 < sum(ems) < len(ems):
        return True
    teams = [row.reward.breakdown["team_reward"] for row in rollouts]
    return (max(teams) - min(teams)) >= min_spread


@dataclass
class Rollout:
    episode: EpisodeResult
    reward: EpisodeRewards
    em: float
    f1: float


@dataclass
class Sample:
    trajectory: AgentTrajectory
    advantage: float
    weight: float = 1.0


def group_samples(rollouts, *, advantage_norm="grpo"):
    coord_adv = standardized([[row.reward.coordinator] for row in rollouts], mode=advantage_norm)
    search_adv = standardized([
        row.reward.searchers or [row.reward.breakdown["team_reward"]] for row in rollouts
    ], mode=advantage_norm)
    samples = []
    for row, coord, search in zip(rollouts, coord_adv, search_adv, strict=True):
        episode = row.episode
        if episode.coordinator_trajectory.turn_spans:
            samples.append(Sample(episode.coordinator_trajectory, coord[0], weight=1.0))
        valid_subs = [
            (sub, advantage)
            for sub, advantage in zip(episode.searcher_trajectories,
                                      search[:len(episode.searcher_trajectories)], strict=True)
            if sub.trajectory.turn_spans
        ]
        if valid_subs:
            sub_weight = 1.0 / len(valid_subs)
            samples.extend(Sample(sub.trajectory, advantage, weight=sub_weight)
                           for sub, advantage in valid_subs)
    return samples


class HopSampler:
    """Draw from shuffled hop buckets without repeating questions in a collection step."""
    def __init__(self, rows, weights, seed):
        self.rng = Random(seed)
        self.weights = weights
        self.buckets = {hop: [row for row in rows if row["hops"] == hop] for hop in weights}
        if any(weight > 0 and not self.buckets[hop] for hop, weight in weights.items()):
            raise ValueError("Every positively weighted hop requires questions")
        for bucket in self.buckets.values():
            self.rng.shuffle(bucket)

    def draw(self, excluded):
        choices = [(hop, next((row for row in bucket if row["id"] not in excluded), None))
                   for hop, bucket in self.buckets.items() if self.weights[hop] > 0]
        choices = [(hop, row) for hop, row in choices if row is not None]
        if not choices:
            return None
        chosen, row = self.rng.choices(choices, weights=[self.weights[hop] for hop, _ in choices])[0]
        bucket = self.buckets[chosen]
        bucket.remove(row)
        bucket.append(row)
        return row


async def gather_rollouts(harness_factory, rows, *, count, semaphore):
    async def one(row):
        async with semaphore:
            result = await harness_factory().run_episode(row["question"])
        aliases = row["answer_aliases"]
        return result, compute_em(result.final_answer, aliases), compute_token_f1(result.final_answer, aliases)

    return await asyncio.gather(*(one(row) for row in rows for _ in range(count)))


async def add_counterfactuals(row, rollouts, config, settings, harness_factory, semaphore, rng):
    if config.stage != "R3" or not 0 < sum(out.em for out in rollouts) < len(rollouts):
        return 0

    async def resample(sub, prior):
        async with semaphore:
            result, events = await harness_factory().run_searcher_task(
                sub.delegation_text, question=row["question"], prior_searches=prior,
                delegation_idx=sub.delegation_idx,
            )
        if result.termination_reason != "reported":
            return 0.0
        grounding = score_searcher_grounding(
            result.report_text, result.raw_docs, row["answer_aliases"], config,
            outputs=(event["output"] for event in events if event.get("role") == "searcher"),
        )
        return config.lambda_searcher * grounding["quality"]

    selected = []
    for i, out in enumerate(rollouts):
        if out.reward.breakdown["gate"]:
            continue
        prior = 0
        for sub in out.episode.searcher_trajectories:
            if rng.random() < settings["cf_prob"]:
                selected.append((i, sub, prior))
            prior += len(sub.search_queries)
    if not selected:
        return 0
    repeats = settings["cf_rollouts"]
    samples = await asyncio.gather(*(resample(sub, prior) for _, sub, prior in selected for _ in range(repeats)))
    baselines = defaultdict(dict)
    for offset, (i, sub, _) in enumerate(selected):
        baselines[i][sub.delegation_idx] = mean(samples[offset * repeats:(offset + 1) * repeats])
    for i, scores in baselines.items():
        rollouts[i].reward = apply_counterfactual_credit(rollouts[i].reward, scores, config)
    return len(samples)


async def collect_groups(sampler, harness_factory, composer, settings, roles, semaphore, rng):
    wanted = settings["questions_per_step"]
    group_size = settings["group_size"]
    budget = wanted * settings["dynamic_sampling_max_resample_factor"]
    accepted, training, excluded = [], [], set()
    attempts = skipped = skipped_all_zero = skipped_all_win = cf_samples = 0
    while len(accepted) < wanted and attempts < budget:
        proposed = []
        for _ in range(min(wanted - len(accepted), budget - attempts)):
            row = sampler.draw(excluded)
            if row is None:
                break
            proposed.append(row)
            excluded.add(row["id"])
        if not proposed:
            break
        results = await gather_rollouts(harness_factory, proposed, count=group_size, semaphore=semaphore)
        for i, row in enumerate(proposed):
            attempts += 1
            rollouts = [Rollout(result, composer.score(result, answer_aliases=row["answer_aliases"],
                                                        question=row["question"]), em, f1)
                        for result, em, f1 in results[i * group_size:(i + 1) * group_size]]
            cf_samples += await add_counterfactuals(row, rollouts, composer.config, settings, harness_factory,
                                                     semaphore, rng)
            outcome_ok = (
                has_outcome_contrast(rollouts, settings.get("min_outcome_spread", 0.35))
                if settings.get("outcome_gated_dynamic_sampling", False) else True
            )
            samples = [sample for sample in group_samples(
                rollouts, advantage_norm=settings.get("advantage_norm", "grpo"),
            ) if sample.trajectory.role in roles]
            if not outcome_ok or not any(sample.advantage for sample in samples):
                skipped += 1
                if all(r.em == 0.0 for r in rollouts):
                    skipped_all_zero += 1
                elif all(r.em == 1.0 for r in rollouts):
                    skipped_all_win += 1
                continue
            accepted.append(rollouts)
            training.extend(samples)
    return accepted, training, {"groups_attempted": attempts, "groups_accepted": len(accepted),
                                "zero_var_skip_rate": skipped / attempts if attempts else 0.0,
                                "all_zero_group_rate": skipped_all_zero / attempts if attempts else 0.0,
                                "all_win_group_rate": skipped_all_win / attempts if attempts else 0.0,
                                "cf_rollouts": cf_samples}


class RoleAdapters:
    def __init__(self, model, mode):
        self.model = model
        self.current = ROLE_ADAPTERS if mode == "multi" else dict.fromkeys(ROLES, "adapter_shared")
        names = set(self.current.values())
        self.parameters = {name: tuple(p for key, p in model.named_parameters() if f".{name}." in key)
                           for name in names}
        if not all(self.parameters.values()):
            raise ValueError("Missing trainable adapter parameters")

    def activate(self, role, *, reference=False):
        name = REFERENCE_ADAPTERS[role] if reference else self.current[role]
        self.model.set_adapter(name)
        # PEFT set_adapter itself can unfreeze an adapter, including a frozen reference.
        for key, parameter in self.model.named_parameters():
            parameter.requires_grad_(not reference and f".{name}." in key)

    def trainable_parameters(self, roles=ROLES):
        names = dict.fromkeys(self.current[role] for role in roles)
        return [parameter for name in names for parameter in self.parameters[name]]

    def reset_from_reference(self, shared_init_role="coordinator"):
        """Reset trainable LoRA weights in-place from frozen Stage 1 SFT reference adapters."""
        named = dict(self.model.named_parameters())
        copied = 0
        seen = set()
        for role in ROLES:
            target_name = self.current[role]
            if target_name in seen:
                continue
            seen.add(target_name)
            ref_role = role if target_name in ROLE_ADAPTERS.values() else shared_init_role
            ref_name = REFERENCE_ADAPTERS[ref_role]
            with torch.no_grad():
                for key, param in named.items():
                    marker = f".{target_name}."
                    if marker in key:
                        ref_key = key.replace(marker, f".{ref_name}.")
                        if ref_key not in named:
                            raise KeyError(f"Missing reference parameter {ref_key} for {key}")
                        param.copy_(named[ref_key])
                        copied += 1
        if copied == 0:
            raise ValueError("No trainable adapter parameters were reset from reference")
        return copied


def load_adapters(base, paths, settings):
    from peft import PeftModel

    mode = settings["adapter_mode"]
    first = "coordinator" if mode == "multi" else settings["shared_init_role"]
    first_name = ROLE_ADAPTERS[first] if mode == "multi" else "adapter_shared"
    model = PeftModel.from_pretrained(base, paths[first], adapter_name=first_name, is_trainable=True)
    if mode == "multi":
        model.load_adapter(paths["searcher"], adapter_name=ROLE_ADAPTERS["searcher"], is_trainable=True)
    for role in ROLES:
        model.load_adapter(paths[role], adapter_name=REFERENCE_ADAPTERS[role], is_trainable=False)
    if any(getattr(config, "lora_dropout", 0) != 0 for config in model.peft_config.values()):
        raise ValueError("DAPO rollout parity requires zero adapter dropout")
    return RoleAdapters(model, mode)


def train_step(adapters, optimizer, samples, settings, device, pad_token_id):
    optimizer.zero_grad(set_to_none=True)
    mode = settings["loss_norm"]
    denominator = sum(
        sum(s.trajectory.loss_mask) if mode == "token"
        else (len(s.trajectory.turn_spans) if mode == "turn" else s.weight)
        for s in samples
    )
    metrics = dict.fromkeys(("loss", "entropy", "kl_sft", "clip_frac", "logprob_diff_vllm_pt"), 0.0)
    role_metrics = {role: dict.fromkeys(("entropy", "kl_sft", "clip_frac", "tokens"), 0.0) for role in ROLES}
    total_tokens = 0
    for sample in samples:
        trajectory = sample.trajectory
        spans = trajectory.turn_spans
        lengths = [end - start for start, end in spans]
        scores = [trajectory.logprobs[i] for start, end in spans for i in range(start, end)]
        expected = [i for start, end in spans for i in range(start, end)]
        if (not expected or expected[0] == 0
                or expected != [i for i, flag in enumerate(trajectory.loss_mask) if flag]
                or any(value is None or not isfinite(value) for value in scores)):
            raise ValueError("Trajectory mask, span or sampled logprob mismatch")
        old = torch.tensor(scores, dtype=torch.float32, device=device)
        batch = collate([{"input_ids": trajectory.input_ids, "loss_mask": trajectory.loss_mask}], pad_token_id)
        batch = {key: value.to(device) for key, value in batch.items()}

        if settings["kl_beta"]:
            adapters.activate(trajectory.role, reference=True)
            adapters.model.eval()
            with torch.no_grad():
                ref, _ = chunked_logprobs_entropy(*causal_assistant_states(adapters.model, batch),
                                                  chunk_size=settings["chunk_size"])
        adapters.activate(trajectory.role)
        adapters.model.train()
        new, entropy = chunked_logprobs_entropy(*causal_assistant_states(adapters.model, batch),
                                                chunk_size=settings["chunk_size"])
        objective, clipped = clipped_objective(new, old, sample.advantage, settings["eps_low"], settings["eps_high"])
        kl = torch.zeros_like(new)
        if settings["kl_beta"]:
            delta = (ref - new).clamp(-20.0, 20.0)
            kl = torch.expm1(delta) - delta
        loss, _ = reduce_token_loss(-objective + settings["kl_beta"] * kl, lengths, mode, weight=sample.weight)
        # Backpropagate before switching adapters so recomputation uses the same adapter.
        (loss / denominator).backward()
        ent_sum = entropy.sum().item()
        kl_sum = kl.detach().sum().item()
        clip_sum = clipped.sum().item()
        metrics["loss"] += loss.detach().item()
        metrics["entropy"] += ent_sum
        metrics["kl_sft"] += kl_sum
        metrics["clip_frac"] += clip_sum
        metrics["logprob_diff_vllm_pt"] += (new.detach() - old).abs().sum().item()
        rm = role_metrics[trajectory.role]
        rm["entropy"] += ent_sum
        rm["kl_sft"] += kl_sum
        rm["clip_frac"] += clip_sum
        rm["tokens"] += len(scores)
        total_tokens += len(scores)

    result = {key: value / (denominator if key == "loss" else total_tokens) for key, value in metrics.items()}
    diff = result["logprob_diff_vllm_pt"]
    if not isfinite(diff) or diff > settings["logprob_diff_limit"]:
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(f"vLLM/PyTorch logprob mismatch ({diff:.6f}); update aborted")
    if not all(isfinite(value) for value in result.values()):
        raise RuntimeError("Nonfinite DAPO metric; update aborted")
    # AdamW skips unused adapters because zero_grad used set_to_none=True.
    grad_norm = torch.nn.utils.clip_grad_norm_(
        adapters.trainable_parameters(), settings["max_grad_norm"], error_if_nonfinite=True,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    result["grad_norm"] = float(grad_norm)
    for role, prefix in (("coordinator", "coord"), ("searcher", "search")):
        rm = role_metrics[role]
        toks = rm["tokens"]
        for metric_name in ("entropy", "kl_sft", "clip_frac"):
            result[f"{prefix}_{metric_name}"] = rm[metric_name] / toks if toks else None
    return result


def adapter_ids(version, mode):
    if mode == "shared":
        return dict.fromkeys(ROLES, 2 * version + 1)
    return {role: 2 * version + i for i, role in enumerate(ROLES, 1)}


class AdapterSnapshots:
    def __init__(self, root, adapters, request_factory):
        self.root = root
        self.adapters = adapters
        self.request_factory = request_factory
        self.previous = None

    def save(self, directory, *, overwrite=False):
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as staging:
            path = Path(staging) / "adapters"
            self.adapters.model.save_pretrained(path, selected_adapters=list(self.adapters.parameters),
                                               safe_serialization=True)
            if overwrite and directory.exists():
                rmtree(directory)
            path.rename(directory)
        return directory

    def prepare(self, version):
        path = self.save(self.root / f"step_{version:06d}")
        mode = "multi" if len(self.adapters.parameters) == 2 else "shared"
        ids = adapter_ids(version, mode)
        by_name = {}
        for role, name in self.adapters.current.items():
            if name not in by_name:
                by_name[name] = self.request_factory(name, ids[role], str((path / name).resolve()))
        return path, {role: by_name[name] for role, name in self.adapters.current.items()}

    async def publish(self, snapshot, backend):
        path, requests = snapshot
        if self.previous:
            old_path, old_requests = self.previous
            for adapter_id in {request.lora_int_id for request in old_requests.values()}:
                if not await backend.engine.remove_lora(adapter_id):
                    raise RuntimeError(f"Failed to retire rollout adapter {adapter_id}")
        unique = {request.lora_int_id: request for request in requests.values()}
        for request in unique.values():
            if not await backend.engine.add_lora(request):
                raise RuntimeError(f"Failed to load rollout adapter {request.lora_int_id}")
        backend.lora_requests = requests
        if self.previous:
            rmtree(self.previous[0])
        self.previous = (path, requests)


def select_residency_mode(free_gib, configured="auto"):
    if configured not in ("auto", "locked", "coresident", "offload"):
        raise ValueError(f"Invalid residency_mode: {configured}")
    if configured != "auto":
        return configured
    return "locked" if free_gib >= 40.5 else "offload"


def _move_optimizer_state(optimizer, device):
    if optimizer is None:
        return
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


class MemoryBudget:
    def __init__(self, device, settings, *, residency_mode="coresident", external_baseline_gib=0.0):
        self.device = device
        self.cuda = device.type == "cuda"
        self.residency_mode = residency_mode
        self.locked = residency_mode == "locked"
        self.offload = residency_mode == "offload"
        self.floor_bytes = int(settings.get("target_vram_floor_gib", 0.0) * GIB)
        self.guard_bytes = int(settings.get("sleep_vram_guard_gib", 0.0) * GIB)
        self.limit = settings["vram_limit_gib"]
        if self.cuda and (self.offload or self.locked) and external_baseline_gib > 1.0:
            _, total = torch.cuda.mem_get_info(self.device)
            self.limit = min(total / GIB - 1.5, max(self.limit, external_baseline_gib + 38.0))
        self.peak_gib = 0.0

    def observe(self, external_bytes=None):
        if self.cuda:
            free, total = torch.cuda.mem_get_info(self.device)
            used = total - free
            if external_bytes is not None:
                used = max(used, external_bytes + torch.cuda.max_memory_reserved(self.device))
            self.peak_gib = max(self.peak_gib, used / GIB)
            if used / GIB >= self.limit:
                print(f"WARN: VRAM high: {used / GIB:.3f} GiB >= {self.limit:.3f} GiB", flush=True)

    def rollout_fraction(self, desired, parameters):
        free, total = torch.cuda.mem_get_info(self.device)
        if self.locked:
            # Zero-sleep permanent co-residency: PyTorch stays on GPU forever, vLLM stays awake forever.
            # Reserve 6.0 GiB below free for PyTorch backward/AdamW pool + hardware margin.
            target_vllm_gib = max(0.0, min(total / GIB * 0.46, free / GIB - 6.0))
            if target_vllm_gib < 17.5:
                raise RuntimeError(
                    f"Insufficient free VRAM after PyTorch ({free / GIB:.2f} GiB) for zero-sleep locked vLLM"
                )
            return target_vllm_gib / (total / GIB)
        if self.offload:
            # Trainer is offloaded to CPU during rollout; leave >= 6 GiB margin for shared-GPU neighbor spikes.
            target_vllm_gib = max(0.0, min(total / GIB * 0.52, free / GIB - 6.0))
            if target_vllm_gib < 18.0:
                raise RuntimeError(f"Insufficient free VRAM ({free / GIB:.2f} GiB) for offload vLLM rollout")
            return target_vllm_gib / (total / GIB)
        adam_bytes = 2 * sum(p.numel() * p.element_size() for p in parameters)
        used = total - free
        # Reserve both lazy AdamW moments and headroom for CUDA context/allocator rounding.
        remaining = min(free, int(self.limit * GIB) - used) - adam_bytes - GIB // 2
        if remaining <= 0:
            raise RuntimeError("VRAM budget leaves no room for the vLLM worker")
        return min(desired, remaining / total)

    def _sleep_guard_bytes(self, current_used):
        if self.floor_bytes > 0:
            # Dynamically top up to target_vram_floor_gib while leaving generous headroom for backward.
            safe_cap = max(0, int((self.limit - 4.0) * GIB) - current_used)
            return min(max(0, self.floor_bytes - current_used), safe_cap)
        return self.guard_bytes

    def warm_locked_pool(self):
        """Pre-warm PyTorch's CUDACachingAllocator once after vLLM init and never release it."""
        if not (self.cuda and self.locked):
            return 0
        free, _ = torch.cuda.mem_get_info(self.device)
        # Keep >= 2.5 GiB hardware headroom while locking ~3.5-4.5 GiB inside PyTorch's caching pool.
        pool_bytes = min(int(4.5 * GIB), max(0, free - int(2.5 * GIB)))
        if pool_bytes > 0:
            warm = torch.empty(pool_bytes, dtype=torch.uint8, device=self.device)
            del warm  # intentionally retained in CUDACachingAllocator for the entire run
        self.observe()
        return pool_bytes

    @asynccontextmanager
    async def training(self, backend, adapters=None, optimizer=None):
        if self.locked:
            if self.cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
                self.observe()
            try:
                yield
            finally:
                if self.cuda:
                    torch.cuda.synchronize(self.device)
                    self.observe()
            return
        await backend.sleep(level=1)
        external_bytes = None
        try:
            if self.cuda:
                # Warm PyTorch's CUDACachingAllocator pool in 1 GiB chunks immediately after
                # vLLM sleep so driver VRAM stays locked (<0.1s handoff) while preventing any
                # small surviving tensor from pinning a single monolithic multi-GiB segment.
                free, total = torch.cuda.mem_get_info(self.device)
                current_used = total - free
                pool_bytes = self._sleep_guard_bytes(current_used)
                if pool_bytes > 0:
                    if (current_used + pool_bytes) / GIB >= self.limit:
                        raise RuntimeError("CUDA pool warmup would exceed the VRAM budget")
                    chunks = []
                    remaining = pool_bytes
                    while remaining > 0:
                        chunk_size = min(GIB, remaining)
                        chunks.append(torch.empty(chunk_size, dtype=torch.uint8, device=self.device))
                        remaining -= chunk_size
                    del chunks  # intentionally retained in PyTorch CUDACachingAllocator
                if self.offload and adapters is not None:
                    adapters.model.to(self.device)
                    _move_optimizer_state(optimizer, self.device)
                free, total = torch.cuda.mem_get_info(self.device)
                current_used = total - free
                external_bytes = max(0, current_used - torch.cuda.memory_reserved(self.device))
                torch.cuda.reset_peak_memory_stats(self.device)
                self.observe()
            yield
        finally:
            try:
                if self.cuda:
                    torch.cuda.synchronize(self.device)
                    self.observe(external_bytes)
            finally:
                if self.cuda and self.offload:
                    if optimizer is not None:
                        optimizer.zero_grad(set_to_none=True)
                        _move_optimizer_state(optimizer, "cpu")
                    if adapters is not None:
                        adapters.model.to("cpu")
                if self.cuda:
                    gc.collect()
                    torch.cuda.empty_cache()
                    rem_res = torch.cuda.memory_reserved(self.device) / GIB
                    if self.offload and rem_res > 2.0:
                        rem_alloc = torch.cuda.memory_allocated(self.device) / GIB
                        print(f"WARN: pre-wake PyTorch reserved={rem_res:.2f} GiB allocated={rem_alloc:.2f} GiB", flush=True)
                await backend.wake_up()
                self.observe()


def rollout_behavior_metrics(flat):
    searcher_rewards = [r for row in flat for r in row.reward.searchers]
    turn_lens = [
        end - start
        for row in flat
        for traj in (row.episode.coordinator_trajectory, *(s.trajectory for s in row.episode.searcher_trajectories))
        for start, end in traj.turn_spans
    ]
    sub_breakdowns = [
        sub_b for row in flat for sub_b in (row.reward.breakdown.get("searchers") or [])
    ]
    coord_breakdowns = [row.reward.breakdown.get("coordinator") or {} for row in flat]
    groundings = [sb["grounding"]["quality"] for sb in sub_breakdowns if isinstance(sb.get("grounding"), dict)]
    return {
        "mean_reward": mean(row.reward.coordinator for row in flat),
        "coord_mean_reward": mean(row.reward.coordinator for row in flat),
        "searcher_mean_reward": mean(searcher_rewards) if searcher_rewards else None,
        "em": mean(row.em for row in flat),
        "token_f1": mean(row.f1 for row in flat),
        "answered_rate": mean(row.episode.termination_reason == "answered" for row in flat),
        "protocol_error_rate": mean(row.episode.termination_reason == "protocol_error" for row in flat),
        "mean_delegations": mean(row.episode.num_delegations for row in flat),
        "mean_searches": mean(row.episode.num_searches for row in flat),
        "mean_turn_tokens": mean(turn_lens) if turn_lens else 0.0,
        "repeat_query_rate": mean(bool(sb.get("repeat_penalty", 0.0) > 0) for sb in sub_breakdowns) if sub_breakdowns else 0.0,
        "repeat_delegation_rate": mean(bool(cb.get("repeat_penalty", 0.0) > 0) for cb in coord_breakdowns),
        "mean_searcher_grounding": mean(groundings) if groundings else None,
    }


async def evaluate(harness_factory, rows, semaphore):
    evaluations = await gather_rollouts(harness_factory, rows, count=1, semaphore=semaphore)
    report = {
        "eval_em": mean(em for _, em, _ in evaluations),
        "eval_token_f1": mean(f1 for _, _, f1 in evaluations),
        "eval_answered_rate": mean(ep.termination_reason == "answered" for ep, _, _ in evaluations),
        "eval_mean_delegations": mean(ep.num_delegations for ep, _, _ in evaluations),
        "eval_mean_searches": mean(ep.num_searches for ep, _, _ in evaluations),
    }
    for hop in (2, 3, 4):
        hop_items = [(em, f1) for row, (_, em, f1) in zip(rows, evaluations, strict=True) if row.get("hops") == hop]
        if hop_items:
            report[f"eval_em_{hop}hop"] = mean(em for em, _ in hop_items)
            report[f"eval_f1_{hop}hop"] = mean(f1 for _, f1 in hop_items)
    return report


async def run_training(*, settings, adapters, backend, harness_factory, sampler, snapshots, output,
                       device, pad_token_id, eval_rows=(), eval_factory=None, memory=None, initial_version=0):
    memory = memory if memory is not None else MemoryBudget(device, settings)
    optimizer = torch.optim.AdamW(adapters.trainable_parameters(), lr=settings["learning_rate"], foreach=False)
    composer = RewardComposer(RewardConfig(stage=settings["reward_stage"]))
    semaphore = asyncio.Semaphore(settings["rollout_concurrency"])
    rng = Random(settings["seed"])
    output.mkdir(parents=True, exist_ok=True)
    version = initial_version
    best_eval = (-1.0, -1.0)
    await snapshots.publish(snapshots.prepare(version), backend)
    with (output / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for index in range(settings["max_steps"]):
            started = perf_counter()
            memory.peak_gib = 0.0
            memory.observe()
            roles = active_roles(settings, index)
            groups, samples, stats = await collect_groups(
                sampler, harness_factory, composer, settings, roles, semaphore, rng,
            )
            memory.observe()
            metrics = dict.fromkeys(("mean_reward", "em", "token_f1", "entropy", "kl_sft", "clip_frac",
                                     "logprob_diff_vllm_pt", "loss"))
            step = index + 1
            if groups:
                flat = [rollout for group in groups for rollout in group]
                metrics.update(rollout_behavior_metrics(flat))
                async with memory.training(backend, adapters, optimizer=optimizer):
                    metrics.update(train_step(adapters, optimizer, samples, settings, device, pad_token_id))
                    version += 1
                    next_snapshot = snapshots.prepare(version)
                await snapshots.publish(next_snapshot, backend)
                if settings["save_every_steps"] and version % settings["save_every_steps"] == 0:
                    snapshots.save(output / "checkpoints" / f"step_{version:06d}")
            if eval_rows and eval_factory and settings["eval_every_steps"] and step % settings["eval_every_steps"] == 0:
                eval_report = await evaluate(eval_factory, eval_rows, semaphore)
                metrics.update(eval_report)
                score = (eval_report["eval_em"], eval_report["eval_token_f1"])
                if score > best_eval:
                    best_eval = score
                    snapshots.save(output / "checkpoints" / "best", overwrite=True)
            memory.observe()
            record = {**metrics, **stats, "step": step, "optimizer_steps": version,
                      "step_skipped": not groups, "active_roles": roles, "adapter_ids": {
                          role: request.lora_int_id for role, request in backend.lora_requests.items()
                      }, "peak_vram_gib": memory.peak_gib, "step_sec": perf_counter() - started}
            log.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps(record, allow_nan=False), flush=True)
    if version and (not settings["save_every_steps"] or version % settings["save_every_steps"] != 0):
        snapshots.save(output / "checkpoints" / f"step_{version:06d}")
    return version


def validate_settings(settings):
    for key, choices in (("adapter_mode", ("multi", "shared")), ("loss_norm", ("token", "turn", "episode")),
                         ("update_schedule", ("sync", "alternating")), ("shared_init_role", ROLES)):
        if settings[key] not in choices:
            raise ValueError(f"Invalid {key}: {settings[key]}")
    if settings.get("advantage_norm", "grpo") not in ("grpo", "dr_grpo"):
        raise ValueError(f"Invalid advantage_norm: {settings.get('advantage_norm')}")
    RewardConfig(stage=settings["reward_stage"])
    for key in ("alternating_interval", "questions_per_step", "dynamic_sampling_max_resample_factor",
                "cf_rollouts", "rollout_concurrency", "chunk_size", "max_steps", "eval_limit"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings["chunk_size"] > 128:
        raise ValueError("chunk_size must be at most 128 to bound vocabulary projection memory")
    if type(settings["group_size"]) is not int or settings["group_size"] < 2:
        raise ValueError("group_size must be at least 2")
    for key in ("eval_every_steps", "save_every_steps"):
        if type(settings[key]) is not int or settings[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("kl_beta", "eps_high"):
        if not isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("sleep_vram_guard_gib", "target_vram_floor_gib"):
        value = settings.get(key, 0.0)
        if not isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("learning_rate", "max_grad_norm", "vram_limit_gib", "logprob_diff_limit"):
        if not isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not 0 <= settings["eps_low"] < 1 or not 0 <= settings["cf_prob"] <= 1:
        raise ValueError("Invalid eps_low or cf_prob")
    if not 0 < settings["vllm_gpu_memory_utilization"] < 1 or settings["vram_limit_gib"] > 42.0:
        raise ValueError("Invalid rollout utilization or VRAM budget above 42 GiB")
    weights = settings["hop_weights"]
    if set(weights) != {2, 3, 4} or any(not isfinite(w) or w < 0 for w in weights.values()) or not any(weights.values()):
        raise ValueError("hop_weights needs finite nonnegative weights for 2, 3 and 4 hops")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


async def claim_vram_staged(device, target_gib, *, cushion_gib=3.0, streak_required=4):
    """Incrementally claim free VRAM in 1 GiB chunks until held + free >= target_gib."""
    chunks = []
    streak = 0
    started = perf_counter()
    last_log = -300.0
    while True:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        held_bytes = len(chunks) * GIB
        avail_gib = (held_bytes + free_bytes) / GIB
        if avail_gib >= target_gib:
            streak += 1
            if streak >= streak_required:
                print(
                    f"[claim] Ready: held={held_bytes / GIB:.1f}GiB free={free_bytes / GIB:.1f}GiB "
                    f"avail={avail_gib:.1f}GiB >= {target_gib:.1f}GiB",
                    flush=True,
                )
                return chunks
        else:
            streak = 0
            can_claim = int(free_bytes / GIB - cushion_gib)
            need_more = int(max(0.0, target_gib - held_bytes / GIB))
            to_claim = min(can_claim, need_more)
            if to_claim > 0:
                claimed_now = 0
                for _ in range(to_claim):
                    try:
                        chunks.append(torch.empty(GIB, dtype=torch.uint8, device=device))
                        claimed_now += 1
                    except torch.cuda.OutOfMemoryError:
                        break
                if claimed_now > 0:
                    free_after, _ = torch.cuda.mem_get_info(device)
                    print(
                        f"[claim] +{claimed_now}GiB -> held={len(chunks)}GiB, free={free_after / GIB:.1f}GiB, "
                        f"avail={len(chunks) + free_after / GIB:.1f}/{target_gib:.1f}GiB",
                        flush=True,
                    )
                    last_log = perf_counter() - started
            elapsed = perf_counter() - started
            if elapsed - last_log >= 300.0:
                print(
                    f"[claim] Waiting ({int(elapsed)}s): held={len(chunks)}GiB, "
                    f"free={free_bytes / GIB:.1f}GiB, avail={avail_gib:.1f}/{target_gib:.1f}GiB",
                    flush=True,
                )
                last_log = elapsed
        await asyncio.sleep(0.25)


def parse_run_specs(args):
    if args.runs:
        specs = []
        for item in args.runs:
            cfg_str, sep, out_str = item.partition(":")
            if not sep or not cfg_str or not out_str:
                raise ValueError(f"Invalid --runs entry {item!r}; expected CONFIG_PATH:OUTPUT_DIR")
            specs.append((Path(cfg_str), Path(out_str)))
        return specs
    return [(args.config, args.output_dir)]


async def run(args):
    from transformers import AutoModelForCausalLM, set_seed
    from vllm.lora.request import LoRARequest

    run_specs = parse_run_specs(args)
    loaded_runs = []
    for cfg_path, out_dir in run_specs:
        settings = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if args.max_steps is not None:
            settings["max_steps"] = args.max_steps
        validate_settings(settings)
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory must be empty: {out_dir}")
        loaded_runs.append((settings, out_dir))
    first_settings = loaded_runs[0][0]
    if any(s["adapter_mode"] != first_settings["adapter_mode"] for s, _ in loaded_runs):
        raise ValueError("Multi-run queue requires identical adapter_mode across queued runs")
    project = load_config(args.base_config)
    paths = {"coordinator": args.coord_sft, "searcher": args.search_sft}
    for path in paths.values():
        if not (path / "adapter_config.json").is_file():
            raise ValueError(f"Stage 1 adapter missing at {path}")
    train_rows = [] if args.preflight_only else read_jsonl(args.train_split)
    eval_data = [] if args.preflight_only else read_jsonl(args.eval_split)

    device = torch.device("cuda:0")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("MARL DAPO requires hardware bf16")
    set_seed(first_settings["seed"])
    tokenizer = load_tokenizer(project, mock=False)
    base = AutoModelForCausalLM.from_pretrained(
        project["model_name_or_path"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapters = load_adapters(base, paths, first_settings)
    held_chunks = []
    if args.wait_claim_gib and args.wait_claim_gib > 0:
        held_chunks = await claim_vram_staged(device, args.wait_claim_gib, cushion_gib=3.0)
    free_raw, total_start = torch.cuda.mem_get_info(device)
    held_bytes = len(held_chunks) * GIB
    free_start_gib = (free_raw + held_bytes) / GIB
    external_start_gib = max(0.0, (total_start - free_raw - held_bytes) / GIB)
    residency_mode = select_residency_mode(free_start_gib, first_settings.get("residency_mode", "auto"))
    print(f"residency_mode={residency_mode} free_start_gib={free_start_gib:.2f} external_start_gib={external_start_gib:.2f}", flush=True)
    if residency_mode in ("coresident", "locked"):
        # Hand ~18 GiB directly into PyTorch's CUDACachingAllocator with 0s VRAM drop.
        drop_for_pt = min(len(held_chunks), 18)
        del held_chunks[:drop_for_pt]
        adapters.model.to(device)
    if held_chunks:
        del held_chunks
        torch.cuda.empty_cache()
    memory = MemoryBudget(device, first_settings, residency_mode=residency_mode,
                          external_baseline_gib=external_start_gib)
    memory.observe()
    fraction = memory.rollout_fraction(first_settings["vllm_gpu_memory_utilization"], adapters.trainable_parameters())
    print(f"vllm_gpu_memory_utilization={fraction:.5f} effective_vram_limit_gib={memory.limit:.2f}", flush=True)
    project["vllm"]["gpu_memory_utilization"] = fraction
    eos_ids = tokenizer.encode(EOS_TOKEN, add_special_tokens=False)
    if eos_ids != [151643]:
        raise ValueError("Phase 4 requires the Qwen3 native EOS token 151643")
    project["vllm"]["stop_token_ids"] = eos_ids
    backend = VLLMPolicyBackend.from_config(project, seed=first_settings["seed"])
    try:
        if residency_mode == "locked":
            warmed = memory.warm_locked_pool()
            print(f"locked_pool_warmed_gib={warmed / GIB:.2f}", flush=True)
        memory.observe()
        if args.preflight_only:
            for _ in range(3):
                async with memory.training(backend, adapters):
                    pass
            print(json.dumps({"preflight_cycles": 3, "residency_mode": residency_mode,
                              "peak_vram_gib": memory.peak_gib}), flush=True)
            return
        retriever = build_retriever(project, tokenizer)
        version = 0
        for run_idx, (settings, out_dir) in enumerate(loaded_runs):
            if run_idx > 0:
                adapters.reset_from_reference(shared_init_role=settings["shared_init_role"])
                version += 1
            set_seed(settings["seed"])
            rng = Random(settings["seed"])
            eval_rows = (
                balanced_sample(eval_data, min(len(eval_data), settings["eval_limit"]), settings["seed"])
                if settings["eval_every_steps"] else []
            )
            memory = MemoryBudget(device, settings, residency_mode=residency_mode,
                                  external_baseline_gib=external_start_gib)

            def harness(temperature, top_p=1.0, _rng=rng):
                policy = backend.with_sampling(temperature=temperature, top_p=top_p, seed=_rng.randrange(2**31))
                return TwoAgentHarness(tokenizer, policy, retriever, **project["harness"])

            out_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out_dir, prefix=".rollout-") as temp:
                snapshots = AdapterSnapshots(Path(temp), adapters, LoRARequest)
                sampler = HopSampler(train_rows, settings["hop_weights"], settings["seed"])
                rollout_temp = settings.get("rollout_temperature", 0.8)
                rollout_top_p = settings.get("rollout_top_p", 0.95)
                print(f"=== Starting queued run {run_idx + 1}/{len(loaded_runs)}: stage={settings['reward_stage']} out={out_dir} ===", flush=True)
                version = await run_training(
                    settings=settings, adapters=adapters, backend=backend,
                    harness_factory=lambda t=rollout_temp, p=rollout_top_p: harness(t, p),
                    sampler=sampler, snapshots=snapshots, output=out_dir, device=device,
                    pad_token_id=tokenizer.pad_token_id or 0, eval_rows=eval_rows,
                    eval_factory=lambda: harness(0.0, 1.0),
                    memory=memory, initial_version=version,
                )
    finally:
        backend.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dapo_marl.yaml")
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/base_qwen3_8b.yaml")
    parser.add_argument("--train-split", type=Path, default=ROOT / "data/splits/split_b_rl.jsonl")
    parser.add_argument("--eval-split", type=Path, default=ROOT / "data/splits/split_d_eval.jsonl")
    stage1 = ROOT / "outputs/checkpoints/stage1_sft_v2_eos"
    parser.add_argument("--coord-sft", type=Path, default=stage1 / "adapter_coord")
    parser.add_argument("--search-sft", type=Path, default=stage1 / "adapter_search")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/phase4b_dapo")
    parser.add_argument("--runs", nargs="+",
                        help="Optional multi-run queue in CONFIG_PATH:OUTPUT_DIR format sharing one resident GPU session.")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--wait-claim-gib", type=float, default=0.0,
                        help="Incrementally claim free VRAM in 1 GiB chunks until held+free reaches this GiB target.")
    parser.add_argument("--preflight-only", action="store_true")
    asyncio.run(run(parser.parse_args()))
