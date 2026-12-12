# NEXA — 100M-class streaming language-model experiments

NEXA is a research starter for training a multilingual, text-only causal language model from random initialization on Kaggle/Colab-class GPUs. **The default architecture is over 100M trainable parameters** (about 105.4M with the full 16K tokenizer vocabulary). The trainer checks the actual parameter count and stops if it is below 100M.

This is not a DeepSeek-V4.1 clone. DeepSeek-V4.1-Flash is a reported 552B-parameter MoE with 8B/16B active parameters and a vastly larger data and compute pipeline. A 100M dense model cannot deliver comparable general knowledge, reasoning, coding, vision, or agent performance. Read [`RESEARCH.md`](RESEARCH.md) for the research, scale comparison, data guidance, and realistic training targets.

## What is implemented

- Hugging Face dataset streaming; the full text corpus is not saved to local disk.
- Weighted mixing of multiple streamed sources and bounded document shuffle buffers.
- BPE tokenizer trained from a bounded streamed sample, then saved as a small artifact.
- 100M+ GPT-style decoder Transformer, initialized randomly; no pretrained weights.
- `config.json` with `model_type: "nexa_neuron"`, `model_family: "NEXA Neuron"`, and `architectures: ["NexaNeuronForCausalLM"]`; the matching Python model class is `NexaNeuronForCausalLM`. This is NEXA's custom config, not yet a plug-and-play Transformers `AutoModel` config.
- Gradient checkpointing, CUDA mixed precision, small micro-batches, gradient accumulation, validation, and resumable model/optimizer/data-stream checkpoints.
- Separate supervised instruction-tuning (`sft.py`) and text generation.

## Kaggle/Colab: stream the corpus

The example manifest combines Hindi IndicCorpV2 with an English FineWeb sample. Review each dataset's current card/terms before use; the manifest is only a starting point. `weight` mixes **documents**, not exact token counts. For reproducibility, add a Hub `revision` commit SHA to each source after you choose the dataset version.

Install dependencies and copy the small manifest into the runtime (or run from this repository):

```bash
pip install -r requirements.txt
```

The source manifest is `examples/stream_sources.hi-en.json`. It is metadata only; no dataset corpus is checked into Git. `train_stream.py` uses `streaming=True`, shuffles a bounded buffer, reserves a small deterministic prefix of each source for validation, and packs text into token windows online. Only the tokenizer, validation sample, shuffle buffer, and checkpoints use local storage. Hugging Face may still use small metadata / HTTP caches; this avoids downloading and keeping the entire corpus, not every byte of temporary caching.

First do a short end-to-end check (it still creates the 100M-class model; it is **not meaningful pretraining**):

```bash
python train_stream.py \
  --sources examples/stream_sources.hi-en.json \
  --tokenizer artifacts/nexa/tokenizer.json \
  --out-dir artifacts/nexa/smoke-checkpoints \
  --tokenizer-sample-docs 50000 \
  --max-steps 5 --eval-interval 5 --eval-iters 2 --eval-sequences 32 \
  --batch-size 1 --grad-accum 1 --block-size 128
```

For a larger run, the rough Chinchilla-style heuristic of ~20 training tokens per parameter suggests about 2B token positions for 100M parameters. This is not a universal law, and a full run may be impractical on free notebook hours. With batch 1 × accumulation 16 × context 512, it is about 244,141 optimizer steps:

```bash
python train_stream.py \
  --sources examples/stream_sources.hi-en.json \
  --tokenizer artifacts/nexa/tokenizer.json \
  --out-dir artifacts/nexa/checkpoints \
  --max-steps 244141 \
  --batch-size 1 --grad-accum 16 --block-size 512 \
  --eval-interval 500 --eval-iters 10
```

If a notebook session ends, rerun the same command with `--resume`. `latest.pt` stores model/optimizer state plus each Hugging Face stream cursor and the packed-token remainder; the source manifest hash is checked on resume. Hugging Face notes that shuffle-buffer contents may be refilled after restoring a streaming state, so a small amount of sample order can change. Keep the source IDs/configs/revisions and settings unchanged. Back up `artifacts/nexa/tokenizer.json`, `latest.pt`, and `best.pt` to persistent Drive/Kaggle storage—the checkpoints are large even though the corpus is not stored locally.

If validation loss starts rising sharply, stop treating the run as healthy. Compare against the saved `best.pt`; to try a lower learning rate from those weights with a fresh optimizer, start a new output directory and use `--init-from path/to/best.pt` (for example, `--learning-rate 1e-4 --warmup-steps 500`). This is different from `--resume`, which restores the optimizer and current stream position.

Generate from the best pretrained checkpoint:

```bash
python generate.py \
  --checkpoint artifacts/nexa/checkpoints/best.pt \
  --tokenizer artifacts/nexa/tokenizer.json \
  --prompt "नमस्ते! आज हम"
```

### Add or change streamed sources

Edit a JSON array like this (each dataset needs a `split`, `text_field`, and positive `weight`; `config` and pinned `revision` are optional):

```json
[
  {"dataset":"ai4bharat/IndicCorpV2", "config":"indiccorp_v2", "split":"hin_Deva", "text_field":"text", "weight":0.6},
  {"dataset":"HuggingFaceFW/fineweb", "config":"sample-10BT", "split":"train", "text_field":"text", "weight":0.4}
]
```

Use multiple IndicCorpV2 splits to add more Indic languages; give lower-resource languages sufficient sampling weight, and evaluate each language separately. Weights select documents, so token share can differ when document lengths differ. The default validation prefix is convenient, not a substitute for a carefully sampled independent test set.

## Optional instruction-tuning stage

After pretraining, prepare **separate, licensed** JSONL files with one prompt/answer per line. Keep validation examples held out. Accepted formats are `{"prompt":"...","response":"..."}` or `{"instruction":"...","input":"...","output":"..."}`.

```bash
python sft.py \
  --base-checkpoint artifacts/nexa/checkpoints/best.pt \
  --tokenizer artifacts/nexa/tokenizer.json \
  --train-jsonl data/instructions-train.jsonl \
  --val-jsonl data/instructions-val.jsonl \
  --out-dir artifacts/nexa/sft \
  --max-steps 2000
```

`generate.py` can load either pretrained or SFT checkpoints. SFT masks the prompt from the loss and trains on answer tokens. RLHF/RLAIF, tool-use training, vision, and a production safety/evaluation suite are not implemented.

## Memory, data, and quality

- OOM: reduce micro-batch first; use gradient accumulation to retain effective batch size. Reduce context if needed. Activation checkpointing is on by default and trades recomputation for lower memory. If memory permits, `--no-activation-checkpointing` can improve throughput; the streaming trainer permits toggling it on resume because it does not change model weights.
- If Kaggle exposes two GPUs, `train_stream.py` automatically uses `DataParallel` when micro-batch is at least the GPU count. Try `--batch-size 2 --grad-accum 8` instead of `1 × 16` to use both T4s while keeping the same effective batch; compare the measured `positions/s` rather than assuming a 2× speedup.
- Keep the 100M minimum guard enabled. The streaming tokenizer must see enough varied text to build the configured vocabulary; the trainer checks the real model parameter count.
- A base model predicts the next token; it is not automatically a helpful chat assistant. Language quality depends on clean, balanced data and enough optimization steps. Repeated passes are not unique tokens.
- Data rights matter. See `RESEARCH.md`; NEXA does not download/bundle third-party datasets beyond reading them through the configured streaming client.

## Local text-file alternative

For a small corpus already on disk, `prepare.py` + `train.py` remain available. That path writes token IDs locally; use `train_stream.py` when avoiding a full local corpus download is the goal.

## Files

- `train_stream.py` — multi-source streamed pretraining, tokenizer sampling, validation, and resumable stream state.
- `examples/stream_sources.hi-en.json` — editable Hindi/English source manifest.
- `prepare.py`, `train.py` — local-corpus preparation/training alternative.
- `model.py` — architecture and parameter counter.
- `sft.py` — supervised instruction tuning.
- `generate.py` — sample from a checkpoint.
- `RESEARCH.md` — research, feasibility and data notes.
- `requirements.txt` — minimal Python dependencies.
