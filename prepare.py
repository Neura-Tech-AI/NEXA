"""Train a byte-level BPE tokenizer and encode a UTF-8 text corpus."""

import argparse
import json
import random
import sys
from array import array
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="UTF-8 text file; one document per line")
    parser.add_argument("--out-dir", default=Path("data/processed"), type=Path)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--batch-lines", type=int, default=256)
    return parser.parse_args()


def write_encoded_batch(tokenizer, lines, is_validation, train_file, val_file, eos_id):
    encodings = tokenizer.encode_batch(lines, add_special_tokens=False)
    train_tokens = val_tokens = 0
    for encoding, use_validation in zip(encodings, is_validation):
        ids = encoding.ids
        if eos_id is not None:
            ids = ids + [eos_id]
        # vocab sizes above 256 need 16-bit IDs. Token IDs are always nonnegative.
        packed = array("H", ids)
        target = val_file if use_validation else train_file
        packed.tofile(target)
        if use_validation:
            val_tokens += len(ids)
        else:
            train_tokens += len(ids)
    return train_tokens, val_tokens


def main():
    args = parse_args()
    if not args.input.is_file():
        sys.exit(f"Input file does not exist: {args.input}")
    if args.vocab_size < 300 or args.vocab_size > 65535:
        sys.exit("--vocab-size must be between 300 and 65535 (token files use uint16 IDs)")
    if not 0.0 < args.val_fraction < 0.5:
        sys.exit("--val-fraction must be between 0 and 0.5")
    if args.batch_lines < 1:
        sys.exit("--batch-lines must be positive")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = args.out_dir / "tokenizer.json"
    print(f"Training byte-level BPE tokenizer from {args.input} ...", flush=True)
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=True,
    )
    tokenizer.train(files=[str(args.input)], trainer=trainer)
    tokenizer.save(str(tokenizer_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        sys.exit("Tokenizer did not create the end-of-document token")

    train_path = args.out_dir / "train.bin"
    val_path = args.out_dir / "val.bin"
    rng = random.Random(args.seed)
    train_count = val_count = lines_count = 0
    lines, split = [], []
    print("Encoding corpus (uint16 token IDs)...", flush=True)
    with args.input.open("r", encoding="utf-8", errors="replace") as source, \
            train_path.open("wb") as train_file, val_path.open("wb") as val_file:
        for line in source:
            # Each input line is treated as a document; EOS prevents accidental joins.
            lines.append(line.rstrip("\r\n"))
            split.append(rng.random() < args.val_fraction)
            lines_count += 1
            if len(lines) >= args.batch_lines:
                n_train, n_val = write_encoded_batch(tokenizer, lines, split, train_file, val_file, eos_id)
                train_count += n_train
                val_count += n_val
                lines, split = [], []
        if lines:
            n_train, n_val = write_encoded_batch(tokenizer, lines, split, train_file, val_file, eos_id)
            train_count += n_train
            val_count += n_val

    if train_count == 0 or val_count == 0:
        sys.exit(
            "Train or validation split is empty. Add more documents/lines or adjust --val-fraction, then rerun."
        )

    metadata = {
        "vocab_size": tokenizer.get_vocab_size(),
        "eos_token_id": eos_id,
        "train_tokens": train_count,
        "validation_tokens": val_count,
        "documents": lines_count,
        "tokenizer": tokenizer_path.name,
        "token_dtype": "uint16",
        "seed": args.seed,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Prepared data in {args.out_dir}")


if __name__ == "__main__":
    main()
