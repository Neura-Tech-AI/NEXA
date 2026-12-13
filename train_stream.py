"""Pretrain Neuron from streamed Hugging Face datasets with optional HF Bucket backups.

Create a small JSON source manifest; see README.md for the schema and examples.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from model import GPT, GPTConfig, count_parameters, write_model_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="Small JSON manifest of streaming data sources")
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/neuron/tokenizer.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/neuron/checkpoints"))
    parser.add_argument("--tokenizer-vocab-size", type=int, default=65536)
    parser.add_argument("--tokenizer-sample-docs", type=int, default=50000)
    parser.add_argument("--validation-docs-per-source", type=int, default=1000)
    parser.add_argument("--eval-sequences", type=int, default=512)
    parser.add_argument("--shuffle-buffer", type=int, default=1000)
    parser.add_argument("--max-doc-chars", type=int, default=100000)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--n-layer", type=int, default=14)
    parser.add_argument("--n-head", type=int, default=16)
    parser.add_argument("--n-kv-head", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=1024)
    parser.add_argument("--intermediate-size", type=int, default=2560)
    parser.add_argument("--conv-kernel-size", type=int, default=4)
    parser.add_argument("--min-parameters", type=int, default=200_000_000)
    parser.add_argument("--checkpoint-interval", type=int, default=200, help="Write local latest.pt every N optimizer steps")
    parser.add_argument("--remote-checkpoint-interval", type=int, default=500, help="Upload full latest.pt to the HF bucket every N optimizer steps")
    parser.add_argument("--hf-bucket", type=str, default=None, help="Hugging Face bucket owner/name for rolling checkpoints")
    parser.add_argument("--hf-prefix", type=str, default="neuron-hi-en-v1", help="Run folder inside the HF bucket")
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10, help="Print training progress every N optimizer steps")
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true", help="Continue model, optimizer, and stream from out-dir/latest.pt")
    parser.add_argument("--init-from", type=Path, default=None, help="Start with weights from a checkpoint but reset optimizer/step")
    return parser.parse_args()


def read_sources(path):
    if not path.is_file():
        raise SystemExit(f"Source manifest not found: {path}")
    try:
        sources = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in source manifest: {exc}") from exc
    if not isinstance(sources, list) or not sources:
        raise SystemExit("Source manifest must be a non-empty JSON array")
    for index, source in enumerate(sources):
        if not isinstance(source, dict) or not source.get("dataset") or not source.get("split"):
            raise SystemExit(f"Source {index} needs at least 'dataset' and 'split'")
        source.setdefault("text_field", "text")
        source.setdefault("weight", 1.0)
        source.setdefault("config", None)
        if not isinstance(source["weight"], (int, float)) or source["weight"] <= 0:
            raise SystemExit(f"Source {index} weight must be a positive number")
    return sources


def load_hf_stream(source):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Streaming needs the 'datasets' package. Run: pip install -r requirements.txt") from exc
    load_kwargs = {
        "name": source.get("config"),
        "split": source["split"],
        "streaming": True,
        "revision": source.get("revision"),
    }
    if source.get("data_files") is not None:
        load_kwargs["data_files"] = source["data_files"]
    return load_dataset(source["dataset"], **load_kwargs)


def get_text(example, field, source_name):
    value = example.get(field)
    if value is None:
        available = ", ".join(example.keys())
        raise ValueError(f"Text field {field!r} missing from {source_name}; available fields: {available}")
    if not isinstance(value, str):
        return ""
    return value.strip()


class WeightedTextStream:
    """Mix remote sources by document, keeping only each source's shuffle buffer in RAM."""

    def __init__(self, sources, seed, shuffle_buffer, validation_docs, training=True):
        self.sources = sources
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.validation_docs = validation_docs
        self.training = training
        self.rng = random.Random(seed)
        self.epochs = [0] * len(sources)
        self.datasets = [self._new_dataset(i) for i in range(len(sources))]
        self.iterators = [iter(dataset) for dataset in self.datasets]
        self.active = [True] * len(sources)

    def _new_dataset(self, index):
        source = self.sources[index]
        stream = load_hf_stream(source)
        if self.training:
            # Reserve a deterministic prefix for validation before shuffling training data.
            if self.validation_docs:
                stream = stream.skip(self.validation_docs)
            stream = stream.shuffle(
                seed=self.seed + index + 1009 * self.epochs[index],
                buffer_size=self.shuffle_buffer,
            )
        else:
            stream = stream.take(self.validation_docs)
        return stream

    def state_dict(self):
        return {
            "rng_state": self.rng.getstate(),
            "epochs": self.epochs,
            "active": self.active,
            "datasets": [dataset.state_dict() for dataset in self.datasets],
        }

    def load_state_dict(self, state):
        if len(state["datasets"]) != len(self.sources):
            raise ValueError("Saved streaming state does not match the number of configured sources")
        self.rng.setstate(state["rng_state"])
        self.epochs = list(state["epochs"])
        self.active = list(state["active"])
        for index, dataset_state in enumerate(state["datasets"]):
            dataset = self._new_dataset(index)
            dataset.load_state_dict(dataset_state)
            self.datasets[index] = dataset
            self.iterators[index] = iter(dataset)

    def __iter__(self):
        return self

    def __next__(self):
        while any(self.active):
            live_indices = [i for i, live in enumerate(self.active) if live]
            live_weights = [self.sources[i]["weight"] for i in live_indices]
            index = self.rng.choices(live_indices, weights=live_weights, k=1)[0]
            try:
                example = next(self.iterators[index])
            except StopIteration:
                if not self.training:
                    self.active[index] = False
                    continue
                self.epochs[index] += 1
                dataset = self._new_dataset(index)
                self.datasets[index] = dataset
                self.iterators[index] = iter(dataset)
                try:
                    example = next(self.iterators[index])
                except StopIteration:
                    self.active[index] = False
                    continue
            text = get_text(example, self.sources[index]["text_field"], self.sources[index]["dataset"])
            if text:
                return text
        raise StopIteration


def make_tokenizer(stream, vocab_size, sample_docs, max_doc_chars):
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=True,
    )

    def samples():
        for index, text in enumerate(stream):
            if index >= sample_docs:
                break
            yield text[:max_doc_chars]

    tokenizer.train_from_iterator(samples(), trainer=trainer, length=sample_docs)
    return tokenizer


class PackedSequenceStream:
    """Pack document tokens into fixed context windows and preserve the unconsumed tail."""

    def __init__(self, text_stream, tokenizer, eos_id, block_size, max_doc_chars, state=None):
        self.text_stream = text_stream
        self.tokenizer = tokenizer
        self.eos_id = eos_id
        self.block_size = block_size
        self.max_doc_chars = max_doc_chars
        self.pending = []
        self.cursor = 0
        if state is not None:
            self.text_stream.load_state_dict(state["text_stream"])
            self.pending = list(state["pending"])

    def state_dict(self):
        return {"text_stream": self.text_stream.state_dict(), "pending": self.pending[self.cursor :]}

    def next_sequence(self):
        while len(self.pending) - self.cursor < self.block_size + 1:
            text = next(self.text_stream)
            ids = self.tokenizer.encode(text[: self.max_doc_chars], add_special_tokens=False).ids
            if ids:
                self.pending.extend(ids)
                self.pending.append(self.eos_id)
        sequence = self.pending[self.cursor : self.cursor + self.block_size + 1]
        self.cursor += self.block_size
        if self.cursor >= self.block_size * 4:
            del self.pending[: self.cursor]
            self.cursor = 0
        return torch.tensor(sequence[:-1], dtype=torch.long), torch.tensor(sequence[1:], dtype=torch.long)

    def next_batch(self, batch_size, device):
        pairs = [self.next_sequence() for _ in range(batch_size)]
        return (
            torch.stack([pair[0] for pair in pairs]).to(device, non_blocking=True),
            torch.stack([pair[1] for pair in pairs]).to(device, non_blocking=True),
        )


def make_packed_stream(sources, args, tokenizer, eos_id, state=None, training=True):
    text_stream = WeightedTextStream(
        sources,
        seed=args.seed,
        shuffle_buffer=args.shuffle_buffer if training else 1,
        validation_docs=args.validation_docs_per_source,
        training=training,
    )
    return PackedSequenceStream(
        text_stream, tokenizer, eos_id, args.block_size, args.max_doc_chars, state=state
    )


def build_validation_sequences(sources, args, tokenizer, eos_id):
    packed_stream = make_packed_stream(sources, args, tokenizer, eos_id, training=False)
    result = []
    for _ in range(args.eval_sequences):
        try:
            result.append(packed_stream.next_sequence())
        except StopIteration:
            break
    if not result:
        raise SystemExit(
            "No full validation sequences found. Increase --validation-docs-per-source or use longer validation documents."
        )
    return result


def get_lr(step, args):
    if args.warmup_steps > 0 and step < args.warmup_steps:
        return args.learning_rate * (step + 1) / args.warmup_steps
    decay_steps = max(1, args.max_steps - args.warmup_steps)
    progress = min(1.0, max(0.0, (step - args.warmup_steps) / decay_steps))
    return args.min_learning_rate + 0.5 * (args.learning_rate - args.min_learning_rate) * (
        1.0 + math.cos(math.pi * progress)
    )


def autocast_context(device, enabled, amp_dtype):
    return torch.autocast(device_type=device.type, dtype=amp_dtype) if enabled else nullcontext()


def evaluate(model, validation_sequences, args, device, amp_enabled, amp_dtype):
    model.eval()
    losses = []
    with torch.inference_mode():
        for _ in range(args.eval_iters):
            indices = torch.randint(len(validation_sequences), (args.batch_size,)).tolist()
            x = torch.stack([validation_sequences[i][0] for i in indices]).to(device)
            y = torch.stack([validation_sequences[i][1] for i in indices]).to(device)
            with autocast_context(device, amp_enabled, amp_dtype):
                _, loss = model(x, y)
            value = loss.float().mean().item()
            if not math.isfinite(value):
                raise RuntimeError("Validation loss is non-finite; preserving the last saved checkpoint and stopping.")
            losses.append(value)
    model.train()
    return sum(losses) / len(losses)


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def save_checkpoint(path, model, optimizer, config, step, best_val, args, eos_id, data_state=None):
    payload = {
        "model": unwrap_model(model).state_dict(),
        "config": config.to_dict(),
        "eos_token_id": eos_id,
        "step": step,
        "best_val_loss": best_val,
        "stage": "streaming-pretraining",
        "training_args": {
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "block_size": args.block_size,
            "seed": args.seed,
            "sources": str(args.sources),
            "sources_sha256": args.sources_sha256,
            "tokenizer_sha256": args.tokenizer_sha256,
        },
    }
    if data_state is not None:
        payload["optimizer"] = optimizer.state_dict()
        payload["data_state"] = data_state
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def hf_bucket_file(name, args):
    prefix = args.hf_prefix.strip("/")
    return f"hf://buckets/{args.hf_bucket}/{prefix}/{name}"


def sync_hf_bucket_file(path, args):
    if not args.hf_bucket:
        return
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot upload missing checkpoint artifact: {path}")
    destination = hf_bucket_file(path.name, args)
    print(f"Uploading {path.name} to Hugging Face Bucket: {destination}", flush=True)
    subprocess.run(["hf", "buckets", "cp", str(path), destination], check=True)


def restore_hf_bucket_file(name, destination, args, required=False):
    if not args.hf_bucket:
        return False
    source = hf_bucket_file(name, args)
    result = subprocess.run(
        ["hf", "buckets", "cp", source, str(destination)],
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode == 0:
        print(f"Restored {name} from Hugging Face Bucket: {destination}", flush=True)
        return True
    if required:
        detail = (result.stderr or result.stdout).strip()
        raise SystemExit(f"Could not restore required {name} from {source}: {detail}")
    return False


def main():
    args = parse_args()
    if args.resume and args.init_from is not None:
        raise SystemExit("Use either --resume or --init-from, not both")
    if args.max_steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("max-steps, batch-size, and grad-accum must be positive")
    if args.log_interval < 1 or args.eval_interval < 1 or args.eval_iters < 1 or args.eval_sequences < 1:
        raise SystemExit("log interval, eval interval, eval iterations, and eval sequences must be positive")
    if args.checkpoint_interval < 1 or args.remote_checkpoint_interval < 1:
        raise SystemExit("checkpoint intervals must be positive")
    if args.hf_bucket:
        if shutil.which("hf") is None:
            raise SystemExit("--hf-bucket needs the Hugging Face CLI; install requirements.txt")
        if not os.environ.get("HF_TOKEN"):
            raise SystemExit("Set HF_TOKEN from a Kaggle Secret with write access to the bucket; do not hardcode it")
        if not args.hf_prefix.strip("/") or ".." in Path(args.hf_prefix).parts:
            raise SystemExit("hf-prefix must be a non-empty relative run folder without '..'")
    if args.tokenizer_sample_docs < 1 or args.validation_docs_per_source < 1:
        raise SystemExit("tokenizer sample and validation document counts must be positive")
    if args.block_size < 2 or args.shuffle_buffer < 1 or args.max_doc_chars < 1:
        raise SystemExit("block-size must be at least 2; shuffle-buffer and max-doc-chars must be positive")

    args.sources_sha256 = hashlib.sha256(args.sources.read_bytes()).hexdigest()
    sources = read_sources(args.sources)
    weight_sum = sum(source["weight"] for source in sources)
    for source in sources:
        source["weight"] /= weight_sum
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
    if args.hf_bucket and args.resume:
        latest = args.out_dir / "latest.pt"
        if not latest.is_file():
            restore_hf_bucket_file("latest.pt", latest, args, required=True)
        if not args.tokenizer.is_file():
            restore_hf_bucket_file("tokenizer.json", args.tokenizer, args, required=True)
        best = args.out_dir / "best.pt"
        if not best.is_file():
            restore_hf_bucket_file("best.pt", best, args, required=False)

    if args.tokenizer.exists():
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        print(f"Loaded tokenizer: {args.tokenizer}")
    else:
        print("Training BPE tokenizer from a bounded streaming sample; corpus is not written to disk.", flush=True)
        tokenizer_stream = WeightedTextStream(
            sources,
            seed=args.seed,
            shuffle_buffer=args.shuffle_buffer,
            validation_docs=args.validation_docs_per_source,
            training=True,
        )
        tokenizer = make_tokenizer(
            tokenizer_stream, args.tokenizer_vocab_size, args.tokenizer_sample_docs, args.max_doc_chars
        )
        tokenizer.save(str(args.tokenizer))
        print(f"Saved tokenizer: {args.tokenizer}; vocab={tokenizer.get_vocab_size():,}")

    args.tokenizer_sha256 = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise SystemExit("Tokenizer is missing <|endoftext|>; remove it and let train_stream.py create it")
    validation_sequences = build_validation_sequences(sources, args, tokenizer, eos_id)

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

    config = GPTConfig(
        vocab_size=tokenizer.get_vocab_size(),
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_embd=args.n_embd,
        intermediate_size=args.intermediate_size,
        conv_kernel_size=args.conv_kernel_size,
        activation_checkpointing=args.activation_checkpointing,
    )
    base_model = GPT(config).to(device)
    parameter_count = count_parameters(base_model)
    if parameter_count < args.min_parameters:
        raise SystemExit(
            f"Model has {parameter_count:,} parameters, below --min-parameters {args.min_parameters:,}. "
            "Use a larger tokenizer vocabulary or architecture."
        )
    tokenizer_copy = args.out_dir / "tokenizer.json"
    if args.tokenizer.resolve() != tokenizer_copy.resolve():
        shutil.copy2(args.tokenizer, tokenizer_copy)
    write_model_config(args.out_dir, config, parameter_count)
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    use_data_parallel = gpu_count > 1 and args.batch_size >= gpu_count
    model = torch.nn.DataParallel(base_model) if use_data_parallel else base_model
    if gpu_count > 1 and not use_data_parallel:
        print(
            f"Detected {gpu_count} GPUs but batch-size={args.batch_size}; increase micro-batch to at least {gpu_count} to use them all."
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    latest_path = args.out_dir / "latest.pt"
    start_step = 0
    best_val = float("inf")
    resume_data_state = None
    if args.init_from is not None:
        if not args.init_from.is_file():
            raise SystemExit(f"Initialization checkpoint not found: {args.init_from}")
        if latest_path.exists():
            raise SystemExit("--init-from requires a fresh --out-dir so an old run is not overwritten")
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
        saved_config = dict(checkpoint["config"])
        current_config = config.to_dict()
        saved_config.pop("activation_checkpointing", None)
        current_config.pop("activation_checkpointing", None)
        if saved_config != current_config:
            raise SystemExit("Initialization checkpoint architecture does not match this run")
        if int(checkpoint.get("eos_token_id", -1)) != int(eos_id):
            raise SystemExit("Initialization checkpoint was trained with a different tokenizer")
        saved_hash = checkpoint.get("training_args", {}).get("sources_sha256")
        if saved_hash and saved_hash != args.sources_sha256:
            raise SystemExit("Source manifest differs from the initialization checkpoint")
        saved_tokenizer_hash = checkpoint.get("training_args", {}).get("tokenizer_sha256")
        if saved_tokenizer_hash and saved_tokenizer_hash != args.tokenizer_sha256:
            raise SystemExit("Tokenizer differs from the initialization checkpoint")
        base_model.load_state_dict(checkpoint["model"])
        print(f"Initialized from {args.init_from}; optimizer and step count are fresh.")
    elif args.resume and not latest_path.exists():
        raise SystemExit(f"Cannot resume; missing checkpoint {latest_path}")
    elif args.resume:
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True)
        saved_config = dict(checkpoint["config"])
        current_config = config.to_dict()
        # Activation checkpointing changes memory/speed only, not the learned parameter layout.
        saved_config.pop("activation_checkpointing", None)
        current_config.pop("activation_checkpointing", None)
        if saved_config != current_config:
            raise SystemExit("Checkpoint architecture differs; keep vocabulary, context, and model dimensions unchanged")
        saved_hash = checkpoint.get("training_args", {}).get("sources_sha256")
        if saved_hash and saved_hash != args.sources_sha256:
            raise SystemExit("Source manifest changed; use the exact same manifest when resuming")
        saved_tokenizer_hash = checkpoint.get("training_args", {}).get("tokenizer_sha256")
        if saved_tokenizer_hash and saved_tokenizer_hash != args.tokenizer_sha256:
            raise SystemExit("Tokenizer changed; use the exact same tokenizer when resuming")
        base_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        best_val = float(checkpoint.get("best_val_loss", float("inf")))
        resume_data_state = checkpoint.get("data_state")
        print(f"Resumed model/optimizer at step {start_step}; restoring streaming cursor when available.")

    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        print(f"GPU: {gpu.name} ({gpu.total_memory / (1024**3):.1f} GiB)")
    parallel_text = "DataParallel across all visible GPUs" if use_data_parallel else "single-GPU execution"
    print(
        f"Device={device}; visible GPUs={gpu_count}; {parallel_text}; "
        f"precision={amp_dtype if amp_enabled else 'off'}; parameters={parameter_count:,}"
    )
    print(f"Tokenizer vocab={config.vocab_size:,}; sources={len(sources)}; validation sequences={len(validation_sequences):,}")
    print("Full corpus is streamed; only the shuffle buffer, tokenizer, validation sample, and checkpoints use local storage.")
    if start_step >= args.max_steps:
        print("Checkpoint has already reached --max-steps; nothing to do.")
        return

    packed_stream = make_packed_stream(
        sources, args, tokenizer, eos_id, state=resume_data_state, training=True
    )
    if start_step == 0:
        # Write a recoverable starting point before the first expensive optimizer update.
        save_checkpoint(
            latest_path, model, optimizer, config, 0, best_val, args, eos_id,
            data_state=packed_stream.state_dict(),
        )
        for artifact in (tokenizer_copy, args.out_dir / "config.json", latest_path):
            sync_hf_bucket_file(artifact, args)
    started = time.perf_counter()
    best_dirty = bool(args.resume and (args.out_dir / "best.pt").is_file())
    session_tokens = 0
    log_loss_sum = 0.0
    log_steps = 0
    model.train()
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            x, y = packed_stream.next_batch(args.batch_size, device)
            with autocast_context(device, amp_enabled, amp_dtype):
                _, loss = model(x, y)
                loss = loss.float().mean() / args.grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at optimizer step {step + 1}; "
                    "the previous atomic checkpoint is preserved. Lower --learning-rate and inspect data/precision."
                )
            loss_sum += loss.detach().float().item()
            scaler.scale(loss).backward()
            session_tokens += args.batch_size * args.block_size
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        finished_step = step + 1
        log_loss_sum += loss_sum
        log_steps += 1
        if finished_step % args.log_interval == 0 or finished_step == args.max_steps:
            elapsed = max(time.perf_counter() - started, 1e-9)
            seen_positions = finished_step * args.batch_size * args.grad_accum * args.block_size
            print(
                f"step {finished_step}/{args.max_steps} | train loss {log_loss_sum / log_steps:.4f} | "
                f"positions seen ~{seen_positions:,} | {session_tokens / elapsed:,.0f} positions/s this session | lr {lr:.2e}",
                flush=True,
            )
            log_loss_sum = 0.0
            log_steps = 0

        should_evaluate = finished_step % args.eval_interval == 0 or finished_step == args.max_steps
        if should_evaluate:
            val_loss = evaluate(model, validation_sequences, args, device, amp_enabled, amp_dtype)
            print(f"validation at step {finished_step}: loss {val_loss:.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                best_path = args.out_dir / "best.pt"
                save_checkpoint(best_path, model, optimizer, config, finished_step, best_val, args, eos_id)
                best_dirty = True
            model.train()

        should_upload_remote = bool(args.hf_bucket) and (
            finished_step % args.remote_checkpoint_interval == 0 or finished_step == args.max_steps
        )
        should_save_latest = (
            finished_step % args.checkpoint_interval == 0
            or should_upload_remote
            or finished_step == args.max_steps
        )
        if should_save_latest:
            save_checkpoint(
                latest_path, model, optimizer, config, finished_step, best_val, args, eos_id,
                data_state=packed_stream.state_dict(),
            )
            if should_upload_remote:
                sync_hf_bucket_file(latest_path, args)
                best_path = args.out_dir / "best.pt"
                if best_dirty and best_path.is_file():
                    sync_hf_bucket_file(best_path, args)
                    best_dirty = False

    # Keep a final atomic local checkpoint even if the loop exits on the last update.
    save_checkpoint(
        latest_path, model, optimizer, config, args.max_steps, best_val, args, eos_id,
        data_state=packed_stream.state_dict(),
    )
    if args.hf_bucket:
        sync_hf_bucket_file(latest_path, args)
        best_path = args.out_dir / "best.pt"
        if best_dirty and best_path.is_file():
            sync_hf_bucket_file(best_path, args)
    print(f"Finished. Best validation loss={best_val:.4f}; checkpoints in {args.out_dir}")


if __name__ == "__main__":
    main()
