"""Supervised instruction-tuning stage for a Neuron scratch-pretrained checkpoint.

Input JSONL format (one object per line): {"prompt": "...", "response": "..."}
The aliases {"instruction": "...", "input": "...", "output": "..."} are accepted too.
"""

import argparse
import json
import math
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig, count_parameters, write_model_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/neuron-sft"))
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--min-learning-rate", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--min-parameters", type=int, default=200_000_000)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_examples(path: Path, tokenizer: Tokenizer, eos_id: int, block_size: int):
    if not path.is_file():
        raise FileNotFoundError(f"Missing instruction data: {path}")
    examples = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            prompt = row.get("prompt", row.get("instruction", ""))
            extra_input = row.get("input", "")
            response = row.get("response", row.get("output", ""))
            if not isinstance(prompt, str) or not isinstance(extra_input, str) or not isinstance(response, str):
                raise ValueError(f"Expected string prompt/input/response in {path}:{line_number}")
            if not prompt.strip() or not response.strip():
                continue
            if extra_input.strip():
                prompt = f"{prompt.strip()}\n\nContext:\n{extra_input.strip()}"
            formatted_prompt = f"### User:\n{prompt.strip()}\n\n### Assistant:\n"
            prompt_ids = tokenizer.encode(formatted_prompt, add_special_tokens=False).ids
            response_ids = tokenizer.encode(response.strip(), add_special_tokens=False).ids
            if not response_ids:
                continue
            # Leave room for EOS. Trim the response tail only for overlong answers,
            # then retain the most recent prompt context that fits the fixed window.
            if len(response_ids) >= block_size:
                response_ids = response_ids[: block_size - 1]
            target_ids = response_ids + [eos_id]
            prompt_budget = max(1, block_size + 1 - len(target_ids))
            if len(prompt_ids) > prompt_budget:
                prompt_ids = prompt_ids[-prompt_budget:]
            if not prompt_ids:
                prompt_ids = [eos_id]
            sequence = prompt_ids + target_ids
            input_ids = torch.tensor(sequence[:-1], dtype=torch.int32)
            labels = torch.tensor(sequence[1:], dtype=torch.int32)
            labels[: max(0, len(prompt_ids) - 1)] = -100
            examples.append((input_ids, labels))
    if not examples:
        raise ValueError(f"No usable instruction examples found in {path}")
    return examples


def get_batch(examples, batch_size, pad_id, device):
    picks = [examples[random.randrange(len(examples))] for _ in range(batch_size)]
    max_length = max(input_ids.numel() for input_ids, _ in picks)
    x = torch.full((batch_size, max_length), pad_id, dtype=torch.long)
    y = torch.full((batch_size, max_length), -100, dtype=torch.long)
    for row, (input_ids, labels) in enumerate(picks):
        length = input_ids.numel()
        x[row, :length] = input_ids.long()
        y[row, :length] = labels.long()
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def autocast_context(device, amp_dtype, enabled):
    return torch.autocast(device_type=device.type, dtype=amp_dtype) if enabled else nullcontext()


def evaluate(model, examples, args, device, amp_dtype, amp_enabled, pad_id):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for _ in range(args.eval_iters):
            x, y = get_batch(examples, args.batch_size, pad_id, device)
            valid_tokens = int((y != -100).sum().item())
            with autocast_context(device, amp_dtype, amp_enabled):
                _, loss = model(x, y)
            total_loss += loss.float().item() * valid_tokens
            total_tokens += valid_tokens
    model.train()
    return total_loss / max(1, total_tokens)


def get_lr(step, args):
    if args.warmup_steps and step < args.warmup_steps:
        return args.learning_rate * (step + 1) / args.warmup_steps
    decay_steps = max(1, args.max_steps - args.warmup_steps)
    progress = min(1.0, max(0.0, (step - args.warmup_steps) / decay_steps))
    return args.min_learning_rate + 0.5 * (args.learning_rate - args.min_learning_rate) * (
        1 + math.cos(math.pi * progress)
    )


def save_checkpoint(path, model, optimizer, config, step, best_val, eos_id, args):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config.to_dict(),
            "eos_token_id": eos_id,
            "step": step,
            "best_val_loss": best_val,
            "stage": "supervised-instruction-tuning",
            "training_args": {
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "seed": args.seed,
            },
        },
        path,
    )


def main():
    args = parse_args()
    if args.max_steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("max-steps, batch-size, and grad-accum must be positive")
    if args.eval_interval < 1 or args.eval_iters < 1:
        raise SystemExit("eval-interval and eval-iters must be positive")
    if not args.tokenizer.is_file():
        raise SystemExit(f"Tokenizer not found: {args.tokenizer}")
    if not args.base_checkpoint.is_file():
        raise SystemExit(f"Base checkpoint not found: {args.base_checkpoint}")
    base = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)
    config = GPTConfig(**base["config"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos_id = int(base["eos_token_id"])
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise SystemExit("Tokenizer vocabulary size does not match the base checkpoint")

    train_examples = read_examples(args.train_jsonl, tokenizer, eos_id, config.block_size)
    val_examples = read_examples(args.val_jsonl, tokenizer, eos_id, config.block_size)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    if not amp_enabled:
        amp_dtype = torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)

    model = GPT(config).to(device)
    model.load_state_dict(base["model"])
    parameter_count = count_parameters(model)
    if parameter_count < args.min_parameters:
        raise SystemExit(f"Base checkpoint has only {parameter_count:,} parameters")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_copy = args.out_dir / "tokenizer.json"
    if args.tokenizer.resolve() != tokenizer_copy.resolve():
        shutil.copy2(args.tokenizer, tokenizer_copy)
    write_model_config(args.out_dir, config, parameter_count)
    latest = args.out_dir / "latest.pt"
    start_step = 0
    best_val = float("inf")
    if args.resume and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config.to_dict():
            raise SystemExit("SFT checkpoint architecture differs from the base checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        best_val = float(state.get("best_val_loss", float("inf")))
        print(f"Resumed at SFT step {start_step}")

    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        print(f"GPU: {gpu.name} ({gpu.total_memory / (1024**3):.1f} GiB)")
    print(f"Stage: supervised instruction tuning; model parameters: {parameter_count:,}")
    print(f"Examples: train={len(train_examples):,}, held-out validation={len(val_examples):,}")
    print(f"Precision: {amp_dtype if amp_enabled else 'off'}; device: {device}")
    if start_step >= args.max_steps:
        print("Checkpoint already reached --max-steps; nothing to do.")
        return

    started = time.perf_counter()
    session_examples = 0
    model.train()
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = get_batch(train_examples, args.batch_size, eos_id, device)
            with autocast_context(device, amp_dtype, amp_enabled):
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            session_examples += args.batch_size
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        finished_step = step + 1
        if finished_step % args.eval_interval == 0 or finished_step == args.max_steps:
            val_loss = evaluate(model, val_examples, args, device, amp_dtype, amp_enabled, eos_id)
            elapsed = max(time.perf_counter() - started, 1e-9)
            print(
                f"SFT step {finished_step}/{args.max_steps} | val answer-token loss {val_loss:.4f} | "
                f"examples seen this session ~{session_examples:,} | {session_examples / elapsed:,.1f} examples/s | lr {lr:.2e}",
                flush=True,
            )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(args.out_dir / "best.pt", model, optimizer, config, finished_step, best_val, eos_id, args)
            save_checkpoint(latest, model, optimizer, config, finished_step, best_val, eos_id, args)
            model.train()
    save_checkpoint(latest, model, optimizer, config, args.max_steps, best_val, eos_id, args)
    print(f"SFT complete. Best held-out loss: {best_val:.4f}; checkpoints: {args.out_dir}")


if __name__ == "__main__":
    main()
