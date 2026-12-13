# Neuron — scratch-trained compact language-model project

**Neuron** is a from-scratch Hindi/English language-model research project. The model, generated configs, checkpoints, and user-facing project name are **Neuron**. The model is randomly initialized; it does not load or copy Liquid AI weights.

The current target is a compact, approximately **230M-parameter** text model with an efficient hybrid layout inspired by published edge-model ideas: 14 layers, 8 causal gated-convolution blocks, 6 grouped-query-attention blocks, a 65,536-token vocabulary, and a 512-token context for initial experiments. Exact parameter count is printed and written to `config.json` at startup. The implementation is its own model, **not a reproduction of LFM2.5**.

## Honest goal and limits

The ambition is to challenge LFM2.5-230M **on a defined Hindi/English evaluation suite**, where a language-specific data mix may be a useful differentiator. We cannot promise that a scratch-trained model will beat LFM2.5 on general benchmarks. Liquid AI's model card reports 230M parameters, 14 layers (8 double-gated convolutions + 6 GQA), 65,536 vocabulary entries, 32,768 context, and 19T pretraining tokens; it also describes SFT, DPO, and multi-domain RL post-training. That data and optimization scale is not something two free T4s can reproduce. Compare only on fixed, held-out prompts and report every benchmark result honestly. See [`RESEARCH.md`](RESEARCH.md).

Kaggle/Colab are useful to test code, train small experiments, and build a domain-specific prototype—not to guarantee parity with a commercially trained model. The first milestone is stable loss, useful held-out Hindi/English perplexity, persistent checkpoints, and measured generation quality. Build a clean, licensed data mixture and instruction set before attempting long runs.

## Architecture

- `NeuronForCausalLM`, `model_type: "neuron"`, `model_family: "Neuron"`.
- From-scratch 14-layer hybrid: 8 depthwise causal gated-convolution blocks and 6 grouped-query attention blocks, in an interleaved pattern.
- SwiGLU feed-forward blocks, RMSNorm, RoPE, tied token/output embeddings, and activation checkpointing.
- The compact default configuration aims near 230M parameters. `train_stream.py` checks the actual count against `--min-parameters` before training.
- This is a text-only model. Image/video encoders, tool execution, long-context extension, quantization-aware training, and RL are not yet implemented.

## Streamed pretraining

Training streams from Hugging Face datasets; it does not download the whole corpus. The example manifest mixes Hindi IndicCorpV2 and English FineWeb. Check each dataset's current license/card and use pinned revisions for reproducibility. The configured weights are document-sampling weights, not guaranteed token percentages.

```bash
pip install -r requirements.txt
python train_stream.py \
  --sources examples/stream_sources.hi-en.json \
  --tokenizer /kaggle/working/neuron-run/tokenizer.json \
  --out-dir /kaggle/working/neuron-run/checkpoints \
  --max-steps 1000 \
  --batch-size 2 --grad-accum 8 --block-size 512 \
  --eval-interval 200 --eval-iters 10 --log-interval 10 \
  --checkpoint-interval 200 \
  --learning-rate 1.5e-4 --min-learning-rate 1.5e-5 --warmup-steps 500
```

The command above is a short **pipeline/stability run**, not enough training to compete with a 19T-token model. Run a 5-step smoke test first by reducing `--max-steps` and `--eval-interval`, but retain the real architecture unless you deliberately override dimensions. The actual model has about 230M parameters and may run slowly or hit memory limits on a T4; reduce micro-batch/context if needed and measure throughput. Gradient accumulation can recover effective batch size, but it does not make training compute free. This architecture is intentionally different from the earlier GPT-style experiment, so old GPT checkpoints are not compatible; start a fresh Neuron output directory.

`latest.pt` is a full resume checkpoint: model, optimizer and streamed-data cursor. `best.pt` contains the best validation weights so far. Both are written atomically. By default `latest.pt` is saved every **200 optimizer steps**; set `--checkpoint-interval 500` if Drive upload time or quota is a concern. These two files are overwritten rather than retaining every historical multi-gigabyte copy; Drive storage stays bounded. `best.pt` is synced when validation improves. The tokenizer and config are also backed up.

## Save and resume on Google Drive from Kaggle

Kaggle does not automatically mount a personal Google Drive. The optional `--drive-remote` uses `rclone`, so configure Drive once without putting OAuth credentials in this repository or notebook output:

1. Install `rclone` in the Kaggle session (`apt-get update -qq && apt-get install -y rclone`).
2. On a trusted computer, create an `rclone` Google Drive remote using `rclone config`. Point its `root_folder_id` at the private **Neuron Checkpoints** folder in your Drive. Do not make the folder public.
3. Store the complete `rclone.conf` as a **Kaggle Secret** named `RCLONE_CONF_B64` (base64-encode it on your trusted machine; never paste the OAuth token into chat or commit it). In a notebook cell, write the secret to the runtime config file:

```python
import base64, os
from pathlib import Path
from kaggle_secrets import UserSecretsClient

encoded = UserSecretsClient().get_secret("RCLONE_CONF_B64")
config_dir = Path.home() / ".config" / "rclone"
config_dir.mkdir(parents=True, exist_ok=True)
config_path = config_dir / "rclone.conf"
config_path.write_bytes(base64.b64decode(encoded))
os.chmod(config_path, 0o600)
```

4. Confirm the remote in the notebook with `!rclone lsd gdrive:`. Use the remote name from your `rclone.conf` if it is not `gdrive`.
5. Add `--drive-remote gdrive:run-001` to the training command. The path is relative to the configured Drive folder. Each save uploads `latest.pt`; the improved `best.pt`, tokenizer, and config are also uploaded. A Drive upload is synchronous, so training pauses until that checkpoint upload finishes.

After a lost Kaggle session, recreate the same Drive remote and run the same command with `--resume --drive-remote gdrive:run-001`. If the local output/tokenizer is missing, the trainer restores `latest.pt`, `best.pt` (if present), and `tokenizer.json` from Drive before loading. Keep the same source manifest, tokenizer location, and architecture arguments; resume rejects incompatible sources/tokenizers/configs. If no valid local or Drive checkpoint exists, this command will stop rather than silently start from scratch.

A Drive copy is still not a second independent backup. Verify the files exist in Drive before ending a session, and keep a second copy of important runs if storage allows. Large full-state checkpoints may take time and Drive quota; use 500 steps between uploads if needed.

## Recovery and training-health checks

- Watch training **and** validation loss. A few noisy steps can fluctuate; a sustained validation-loss increase is a reason to stop and inspect the run, not to keep going blindly.
- `best.pt` is the checkpoint to use for a fresh-optimizer recovery. Start a new output directory with `--init-from path/to/best.pt`; do **not** combine `--init-from` and `--resume`.
- `--resume` restores model, optimizer, and stream state. `--init-from` restores weights only and begins a new optimizer/step schedule.
- Compare generations and fixed held-out evaluation examples before claiming quality improvements. Training loss by itself is not a capability benchmark.

## Post-training and evaluation roadmap

After stable base pretraining: create licensed and reviewed Hindi/English instruction data; split train/dev/test before tuning; run supervised fine-tuning with `sft.py`; evaluate held-out instruction following, extraction, factual QA, and tool-call formatting; only then consider preference/RL methods with verifiable reward signals. Keep training data and benchmark/test prompts separate. There is no SFT dataset bundled with this project.

## Sandbox smoke tests

These tests use tiny temporary data/models and CPU only; they verify code paths, not language quality or T4 throughput:

```bash
python tests/smoke_model.py
python tests/smoke_stream_train.py
python tests/smoke_drive_sync.py
```

## Other files

- `model.py` — Neuron hybrid model, config, initialization, and parameter counter.
- `train_stream.py` — streamed pretraining, validation, atomic checkpoints, optional rclone/Drive sync and restore.
- `train.py`, `prepare.py` — local-corpus alternative.
- `sft.py` — supervised instruction-tuning starter.
- `generate.py` — checkpoint generation.
- `examples/stream_sources.hi-en.json` — editable Hindi/English stream manifest.
- `RESEARCH.md` — comparison, compute limits, data and evaluation plan.
