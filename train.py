"""Train a compact GPT model from random initialization."""

import argparse
import json
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from model import GPT, GPTConfig, count_parameters, write_model_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/neuron-local-run"))
    parser.add_argument("--max-steps", type=int, default=2000, help="Total optimizer steps, including resumed steps")
    parser.add_argument("--batch-size", type=int, default=1, help="Micro-batch; keep small on free GPUs")
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--n-layer", type=int, default=14)
    parser.add_argument("--n-head", type=int, default=16)
    parser.add_argument("--n-kv-head", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=1024)
    parser.add_argument("--intermediate-size", type=int, default=2560)
    parser.add_argument("--conv-kernel-size", type=int, default=4)
    parser.add_argument("--min-parameters", type=int, default=200_000_000)
    parser.add_argument(
        "--activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Trade extra compute for lower activation memory (disable with --no-activation-checkpointing)",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true", help="Resume from out-dir/latest.pt if present")
    return parser.parse_args()


def load_token_ids(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing token file {path}; run prepare.py first")
    size = path.stat().st_size
    if size % 2:
        raise ValueError(f"{path} is not a valid uint16 token file")
    raw = bytearray(size)
    with path.open("rb") as source:
        source.readinto(raw)
    # Keep token IDs compact in host RAM; cast only the sampled minibatch to int64.
    return torch.frombuffer(raw, dtype=torch.uint16)


def get_batch(data, batch_size, block_size, device):
    max_start = data.numel() - block_size - 1
    if max_start <= 0:
        raise ValueError(f"Need more than block_size + 1 tokens ({block_size + 1}); found {data.numel()}")
    starts = torch.randint(max_start, (batch_size,))
    offsets = torch.arange(block_size)
    indices = starts[:, None] + offsets[None, :]
    x = data[indices].to(dtype=torch.long).to(device, non_blocking=True)
    y = data[indices + 1].to(dtype=torch.long).to(device, non_blocking=True)
    return x, y


def get_lr(step, args):
    if args.warmup_steps > 0 and step < args.warmup_steps:
        return args.learning_rate * (step + 1) / args.warmup_steps
    decay_steps = max(1, args.max_steps - args.warmup_steps)
    progress = min(1.0, max(0.0, (step - args.warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.min_learning_rate + cosine * (args.learning_rate - args.min_learning_rate)


def autocast_context(device, amp_dtype, enabled):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def evaluate(model, train_data, val_data, args, device, amp_dtype, amp_enabled):
    model.eval()
    results = {}
    with torch.inference_mode():
        for name, data in (("train", train_data), ("val", val_data)):
            losses = torch.empty(args.eval_iters)
            for index in range(args.eval_iters):
                x, y = get_batch(data, args.batch_size, args.block_size, device)
                with autocast_context(device, amp_dtype, amp_enabled):
                    _, loss = model(x, y)
                losses[index] = loss.float().cpu()
            results[name] = losses.mean().item()
    model.train()
    return results


def save_checkpoint(path, model, optimizer, config, step, best_val, args, eos_token_id):
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.to_dict(),
        "eos_token_id": eos_token_id,
        "step": step,
        "best_val_loss": best_val,
        "training_args": {
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "block_size": args.block_size,
            "seed": args.seed,
        },
    }
    torch.save(payload, path)


def main():
    args = parse_args()
    if args.max_steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("max-steps, batch-size, and grad-accum must be positive")
    if args.block_size < 2 or args.eval_iters < 1 or args.eval_interval < 1:
        raise SystemExit("block-size must be at least 2; eval-iters and eval-interval must be positive")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Missing {metadata_path}; run prepare.py first")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    train_data = load_token_ids(args.data_dir / "train.bin")
    val_data = load_token_ids(args.data_dir / "val.bin")
    if train_data.numel() <= args.block_size + 1 or val_data.numel() <= args.block_size + 1:
        raise SystemExit("Train/validation files must each contain more than block-size + 1 tokens")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    if not amp_enabled:
        amp_dtype = torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)

    config = GPTConfig(
        vocab_size=metadata["vocab_size"],
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_embd=args.n_embd,
        intermediate_size=args.intermediate_size,
        conv_kernel_size=args.conv_kernel_size,
        dropout=args.dropout,
        activation_checkpointing=args.activation_checkpointing,
    )
    model = GPT(config).to(device)
    parameter_count = count_parameters(model)
    if parameter_count < args.min_parameters:
        raise SystemExit(
            f"This configuration has {parameter_count:,} parameters, below the requested minimum "
            f"{args.min_parameters:,}. Increase vocabulary/model width/depth or use --min-parameters 0 explicitly."
        )
    tokenizer_source = args.data_dir / "tokenizer.json"
    tokenizer_copy = args.out_dir / "tokenizer.json"
    if tokenizer_source.resolve() != tokenizer_copy.resolve():
        shutil.copy2(tokenizer_source, tokenizer_copy)
    write_model_config(args.out_dir, config, parameter_count)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    start_step = 0
    best_val = float("inf")
    latest_path = args.out_dir / "latest.pt"
    if args.resume and latest_path.exists():
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config.to_dict():
            raise SystemExit(
                "Checkpoint model config differs from current arguments. Reuse the original architecture settings."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        best_val = float(checkpoint.get("best_val_loss", float("inf")))
        print(f"Resumed {latest_path} at optimizer step {start_step}")

    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        print(f"GPU: {gpu.name} ({gpu.total_memory / (1024**3):.1f} GiB)")
    print(f"Device: {device}; mixed precision: {amp_dtype if amp_enabled else 'off'}")
    print(f"Model parameters: {count_parameters(model):,}; vocabulary: {config.vocab_size:,}")
    print(f"Dataset tokens: train={train_data.numel():,}, validation={val_data.numel():,}")
    print(
        f"Effective batch: {args.batch_size * args.grad_accum} sequences; "
        f"context={args.block_size}; max steps={args.max_steps}"
    )

    if start_step >= args.max_steps:
        print("Checkpoint has already reached --max-steps; nothing to do.")
        return

    started = time.perf_counter()
    session_tokens = 0
    model.train()
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.block_size, device)
            with autocast_context(device, amp_dtype, amp_enabled):
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            loss_value += loss.detach().float().item()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        finished_step = step + 1
        session_tokens += args.batch_size * args.grad_accum * args.block_size
        should_eval = finished_step % args.eval_interval == 0 or finished_step == args.max_steps
        if should_eval:
            losses = evaluate(model, train_data, val_data, args, device, amp_dtype, amp_enabled)
            elapsed = time.perf_counter() - started
            seen_tokens = finished_step * args.batch_size * args.grad_accum * args.block_size
            tokens_per_sec = session_tokens / max(elapsed, 1e-9)
            if device.type == "cuda":
                peak_memory = torch.cuda.max_memory_allocated(device) / (1024**3)
                memory_text = f"; peak GPU memory={peak_memory:.2f} GiB"
            else:
                memory_text = ""
            print(
                f"step {finished_step:>6}/{args.max_steps} | "
                f"train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | "
                f"step loss {loss_value:.4f} | lr {lr:.2e} | "
                f"tokens seen {seen_tokens:,} | ~{tokens_per_sec:,.0f} positions/s this session{memory_text}",
                flush=True,
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(
                    args.out_dir / "best.pt", model, optimizer, config, finished_step, best_val, args,
                    metadata["eos_token_id"],
                )
            save_checkpoint(
                latest_path, model, optimizer, config, finished_step, best_val, args, metadata["eos_token_id"]
            )
            model.train()

    # Always leave a resumable checkpoint, including when max_steps is not an eval boundary.
    save_checkpoint(
        latest_path, model, optimizer, config, args.max_steps, best_val, args, metadata["eos_token_id"]
    )
    print(f"Done. Best validation loss: {best_val:.4f}; checkpoints: {args.out_dir}")


if __name__ == "__main__":
    main()
