"""Generate a sample from a Neuron checkpoint."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be positive")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint does not exist: {args.checkpoint}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested, but this runtime has no CUDA GPU")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = GPTConfig(**checkpoint["config"])
    if args.tokenizer is None:
        candidates = [args.checkpoint.parent / "tokenizer.json", Path("data/processed/tokenizer.json")]
        args.tokenizer = next((path for path in candidates if path.is_file()), candidates[0])
    if not args.tokenizer.is_file():
        raise SystemExit(
            f"Tokenizer not found at {args.tokenizer}. Pass its path with --tokenizer. "
            "It must be the tokenizer used to create this checkpoint."
        )
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    token_ids = tokenizer.encode(args.prompt).ids
    if not token_ids:
        token_ids = [checkpoint["eos_token_id"]]
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    print(tokenizer.decode(output[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
