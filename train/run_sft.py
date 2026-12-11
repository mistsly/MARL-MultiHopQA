"""Train one Qwen3 PEFT LoRA adapter on masked, zero-shot SFT rollouts."""

import argparse
import json
from math import ceil, cos, isfinite, pi
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.harness import EOS_TOKEN, IM_END
from scripts.probe_baseline import load_config, load_tokenizer

IGNORE_INDEX = -100
DEFAULT_CONFIG = ROOT / "configs/base_qwen3_8b.yaml"
DEFAULT_SFT_CONFIG = ROOT / "configs/sft_warmup.yaml"


def read_examples(path, role, max_length, im_end):
    examples = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            ids, mask = sample["input_ids"], sample["loss_mask"]
            if sample["role"] != role or not 1 < len(ids) == len(mask) <= max_length:
                raise ValueError(f"{path}:{line_number}: role, mask or context length mismatch")
            expected = [0] * len(ids)
            preceding_end = 0
            for start, end in sample["turn_spans"]:
                if not max(1, preceding_end) <= start < end <= len(ids) or ids[end - 1] != im_end:
                    raise ValueError(f"{path}:{line_number}: invalid assistant span or stop token")
                expected[start:end] = [1] * (end - start)
                preceding_end = end
            if mask != expected or not any(mask):
                raise ValueError(f"{path}:{line_number}: loss_mask must match the nonempty assistant spans")
            examples.append(sample)
    if not examples:
        raise ValueError(f"No SFT samples in {path}")
    return examples


def collate(examples, pad_token_id):
    size = (len(examples), max(len(row["input_ids"]) for row in examples))
    input_ids = torch.full(size, pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros(size, dtype=torch.long)
    labels = torch.full(size, IGNORE_INDEX, dtype=torch.long)
    for index, row in enumerate(examples):
        count = len(row["input_ids"])
        tokens = torch.tensor(row["input_ids"], dtype=torch.long)
        supervised = torch.tensor(row["loss_mask"], dtype=torch.bool)
        input_ids[index, :count] = tokens
        attention_mask[index, :count] = 1
        labels[index, :count] = tokens.masked_fill(~supervised, IGNORE_INDEX)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def attach_adapter(base_model, lora):
    from peft import LoraConfig, TaskType, get_peft_model

    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return get_peft_model(base_model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=lora["r"], lora_alpha=lora["alpha"],
        target_modules=lora["target_modules"], bias="none",
    ))


def make_fused_loss():
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    return LigerFusedLinearCrossEntropyLoss(reduction="sum", ignore_index=IGNORE_INDEX)


def cpu_reference_loss(weight, hidden, targets):
    """Checkpoint small vocabulary projections for tiny CPU development runs."""
    def chunk_loss(states, labels):
        return F.cross_entropy(F.linear(states, weight).float(), labels, reduction="sum")

    return sum(checkpoint(chunk_loss, states, labels, use_reentrant=False)
               for states, labels in zip(hidden.split(16), targets.split(16), strict=True))


def causal_assistant_states(model, batch):
    base = model.get_base_model()
    decoder = base.get_decoder()
    hidden = decoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                     use_cache=False, return_dict=True).last_hidden_state
    # The token at position p is predicted by the hidden state at p-1.
    labels = batch["labels"][:, 1:]
    supervised = labels.ne(IGNORE_INDEX)
    targets = labels[supervised].contiguous()
    if targets.numel() == 0:
        raise ValueError("Batch contains no causal assistant targets")
    states = hidden[:, :-1, :][supervised].contiguous()
    return states, targets, base.get_output_embeddings().weight


def loss_for_batch(model, batch, fused_loss=None):
    states, targets, weight = causal_assistant_states(model, batch)
    if fused_loss is not None:
        loss = fused_loss(weight, states, targets)
    elif states.device.type == "cpu":
        loss = cpu_reference_loss(weight, states, targets)
    else:
        raise RuntimeError("GPU training requires the Liger fused linear cross-entropy loss")
    return loss, targets.numel()


def make_scheduler(optimizer, total_steps, warmup_ratio):
    # The first update uses a nonzero LR. The final scheduler step reaches zero.
    warmup_steps = min(ceil(total_steps * warmup_ratio), total_steps - 1)

    def multiplier(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return (1.0 + cos(pi * progress)) / 2.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier), warmup_steps


def train_adapter(model, loader, settings, device):
    fused_loss = make_fused_loss() if device.type == "cuda" else None
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=settings["learning_rate"], weight_decay=settings["weight_decay"], foreach=False,
    )
    accumulation = settings["gradient_accumulation_steps"]
    total_steps = ((len(loader) + accumulation - 1) // accumulation) * settings["epochs"]
    scheduler, warmup_steps = make_scheduler(optimizer, total_steps, settings["warmup_ratio"])
    print(f"optimizer_steps={total_steps} warmup_steps={warmup_steps} peak_lr={settings['learning_rate']:.6g}",
          flush=True)
    model.train()
    total_loss, tokens, steps = 0.0, 0, 0
    for epoch in range(settings["epochs"]):
        accumulated_tokens, epoch_tokens, epoch_loss = 0, 0, 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            loss, count = loss_for_batch(model, batch, fused_loss)
            loss.backward()
            accumulated_tokens += count
            epoch_tokens += count
            epoch_loss += loss.detach().item()
            if step % accumulation == 0 or step == len(loader):
                for parameter in trainable:
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated_tokens)
                torch.nn.utils.clip_grad_norm_(trainable, settings["max_grad_norm"], error_if_nonfinite=True)
                last_update_lr = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_tokens = 0
                steps += 1
        total_loss += epoch_loss
        tokens += epoch_tokens
        print(f"epoch={epoch+1} assistant_tokens={epoch_tokens} loss={epoch_loss/epoch_tokens:.6f} "
              f"last_update_lr={last_update_lr:.6g}", flush=True)
    return {"supervised_tokens": tokens, "optimizer_steps": steps, "warmup_steps": warmup_steps,
            "loss": total_loss / tokens, "peak_lr": settings["learning_rate"], "last_update_lr": last_update_lr}


def save_adapter(model, output_dir):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Adapter output directory is not empty: {output_dir}")
    with TemporaryDirectory(prefix=".sft-adapter-", dir=output_dir.parent) as temp:
        candidate = Path(temp) / "adapter"
        model.save_pretrained(candidate, safe_serialization=True)
        candidate.rename(output_dir)


def run(args):
    from transformers import AutoModelForCausalLM, set_seed

    config = load_config(args.config)
    settings = yaml.safe_load(args.sft_config.read_text(encoding="utf-8"))
    epochs = settings["epochs"]
    settings["epochs"] = args.epochs if args.epochs is not None else (
        epochs[args.role] if isinstance(epochs, dict) else epochs
    )
    if args.lr is not None:
        settings["learning_rate"] = args.lr
    settings.setdefault("warmup_ratio", 0.08)
    if any(not isinstance(settings[key], int) or settings[key] <= 0
           for key in ("epochs", "batch_size", "gradient_accumulation_steps")) or any(
        not isfinite(settings[key]) or settings[key] <= 0 for key in ("learning_rate", "max_grad_norm")
    ):
        raise ValueError("SFT batch, epochs, accumulation, learning rate and clipping must be positive")
    if not 0.0 <= settings["warmup_ratio"] < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Adapter output directory is not empty: {args.output_dir}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("SFT requires a GPU with hardware bf16 support")
    set_seed(settings["seed"])
    tokenizer = load_tokenizer(config, mock=False)
    eos_ids = tokenizer.encode(EOS_TOKEN, add_special_tokens=False)
    turn_stop = (
        eos_ids[0]
        if len(eos_ids) == 1 and hasattr(tokenizer, "decode")
        and tokenizer.decode(eos_ids, skip_special_tokens=False) == EOS_TOKEN
        else tokenizer.encode(IM_END, add_special_tokens=False)[0]
    )
    examples = read_examples(args.data, args.role, config["vllm"]["max_model_len"], turn_stop)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else turn_stop
    loader = DataLoader(examples, batch_size=settings["batch_size"], shuffle=True,
                        collate_fn=lambda rows: collate(rows, pad))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    base = AutoModelForCausalLM.from_pretrained(
        config["model_name_or_path"], local_files_only=True,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )
    model = attach_adapter(base, config["lora"]).to(device)
    floor_guard = None
    floor_gib = getattr(args, "vram_floor_gib", 0.0) or 0.0
    if device.type == "cuda" and floor_gib > 0:
        free, total = torch.cuda.mem_get_info(device)
        current_used = total - free
        target_bytes = int(floor_gib * 2**30)
        safe_cap = max(0, int(39.5 * 2**30) - current_used)
        alloc_bytes = min(max(0, target_bytes - current_used), safe_cap)
        if alloc_bytes > 0:
            floor_guard = torch.empty(alloc_bytes, dtype=torch.uint8, device=device)
    print(f"Training role={args.role} samples={len(examples)} epochs={settings['epochs']} device={device}", flush=True)
    try:
        stats = train_adapter(model, loader, settings, device)
    finally:
        del floor_guard
    if device.type == "cuda":
        peak_bytes = torch.cuda.max_memory_allocated(device)
        stats["cuda_peak_allocated_bytes"] = peak_bytes
        stats["cuda_peak_allocated_gib"] = round(peak_bytes / 2**30, 3)
        print(f"CUDA peak allocated: {stats['cuda_peak_allocated_gib']:.3f} GiB ({peak_bytes} bytes)", flush=True)
    save_adapter(model, args.output_dir)
    print(json.dumps({**stats, "adapter": str(args.output_dir)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("coordinator", "searcher"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sft-config", type=Path, default=DEFAULT_SFT_CONFIG)
    parser.add_argument("--epochs", type=int, help="Override the configured epoch count for this role")
    parser.add_argument("--lr", type=float, help="Override the peak learning rate")
    parser.add_argument("--vram-floor-gib", type=float, default=0.0,
                        help="Optional dynamic VRAM floor in GiB on shared GPUs (0 disables).")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(parser.parse_args())
