"""End-to-end CPU stream/checkpoint/resume smoke test using a temporary JSONL corpus."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory(prefix="neuron-stream-smoke-") as temp:
        work = Path(temp)
        corpus = work / "tiny.jsonl"
        rows = [
            {"text": f"Document {index}: Neuron learns Hindi नमस्ते and English patterns number {index}. " * 6}
            for index in range(24)
        ]
        corpus.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
        manifest = work / "sources.json"
        manifest.write_text(
            json.dumps([{"dataset": "json", "data_files": {"train": str(corpus)}, "split": "train", "text_field": "text", "weight": 1.0}]),
            encoding="utf-8",
        )
        output = work / "checkpoints"
        tokenizer = work / "tokenizer.json"
        common = [
            sys.executable, str(ROOT / "train_stream.py"),
            "--sources", str(manifest), "--tokenizer", str(tokenizer), "--out-dir", str(output),
            "--tokenizer-vocab-size", "512", "--tokenizer-sample-docs", "12",
            "--validation-docs-per-source", "4",
            "--shuffle-buffer", "8", "--max-doc-chars", "2000",
            "--batch-size", "1", "--grad-accum", "1", "--block-size", "16",
            "--n-layer", "3", "--n-head", "4", "--n-kv-head", "2", "--n-embd", "64",
            "--intermediate-size", "128", "--min-parameters", "0", "--warmup-steps", "1",
            "--eval-interval", "1", "--eval-iters", "1", "--eval-sequences", "4",
            "--log-interval", "1", "--checkpoint-interval", "1", "--no-activation-checkpointing",
        ]
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
        subprocess.run(common + ["--max-steps", "1"], cwd=ROOT, env=environment, check=True)
        latest = output / "latest.pt"
        best = output / "best.pt"
        assert latest.is_file() and best.is_file() and tokenizer.is_file()
        subprocess.run(common + ["--max-steps", "2", "--resume"], cwd=ROOT, env=environment, check=True)
        print("Neuron streaming smoke test passed: local streamed data, one optimizer step, atomic latest/best, and resume.")


if __name__ == "__main__":
    main()
