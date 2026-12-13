# Neuron — a scratch-trained language-model experiment

Neuron is a from-scratch Hindi/English language-model research project. Its weights are randomly initialized; it does not use Liquid AI's pretrained weights. This is an **experiment**, not a claim of parity or superiority over LFM2.5-230M.

The current target is **229,766,144 parameters** at the default 65,536-token vocabulary: 14 layers, 8 causal gated-convolution blocks, 6 grouped-query-attention blocks, SwiGLU, RMSNorm, and RoPE. The initial training context is 512 tokens to make memory and loss behavior measurable on limited hardware. This original implementation is inspired by efficient hybrid-model ideas, but is not an exact LFM2 implementation.

## Research goal and honest limits

The first goal is to challenge LFM2.5-230M on a **fixed Hindi/English evaluation set**, not to claim a win on every general benchmark. Liquid AI's card reports 230M parameters and a 19T-token pretraining budget, plus post-training stages. Two free T4s cannot reproduce that training budget. See [`RESEARCH.md`](RESEARCH.md) for the model comparison, token-budget arithmetic, evaluation plan, and limitations.

A rough compute-optimal planning ratio of ~20 training tokens per parameter suggests about **4.60B token positions** for this 230M model. It is a heuristic, not a promised recipe or quality guarantee. At the current example effective batch of `2 × 8 × 512`, that is about 561,000 optimizer steps. The user's earlier 105M run measured ~7,400 positions/s on two T4s; scaling throughput inversely by parameter count gives only a rough **~3,400 positions/s** for the new model and about **16 nonstop days** for 4.60B positions. This is not a benchmark—the new architecture, 65K vocabulary, GPU load, validation, and checkpoint uploads may change it substantially. Expect more calendar time with Kaggle session interruptions. Measure the real pilot speed before committing to a long run. Data quality, deduplication, language balance, validation, and post-training matter as much as the raw token count.

## Streamed pretraining

The default workflow streams Hugging Face datasets and does not download the full corpus. The example manifest combines Hindi IndicCorpV2 and English FineWeb. Review current dataset terms/licenses and pin revisions for reproducibility. Source weights mix documents, not exact token shares.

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
  --remote-checkpoint-interval 500 \
  --hf-bucket YOUR_HF_USERNAME/neuron-checkpoints \
  --hf-prefix hindi-english-run-001 \
  --learning-rate 1.5e-4 --min-learning-rate 1.5e-5 --warmup-steps 500
```

`--max-steps 1000` is only a stability/pilot run, not meaningful pretraining. The real 230M architecture can run slowly or hit T4 memory limits. Measure GPU memory, positions/sec, train loss **and** validation loss before increasing the budget. The trainer stops on a non-finite loss and preserves the last atomic checkpoint.

## Hugging Face checkpoint bucket (Kaggle)

Use a Hugging Face **Storage Bucket** for mutable rolling checkpoints, not repeated commits of `latest.pt` to a versioned Model Repo. Buckets are non-versioned and mutable; HF positions them for checkpoints and intermediate artifacts. A Model Repo is better for the eventual documented `best`/final release. See [HF Storage Buckets](https://huggingface.co/docs/hub/storage-buckets).

1. Create a bucket in the Hugging Face UI (for example, `YOUR_HF_USERNAME/neuron-checkpoints`) and set it **public** if you want public experiment checkpoints. Public means anyone can download the model and full training state. Do not put private data, secrets, or data whose license forbids redistribution in this bucket. Public storage is not unlimited or guaranteed; check your current account/bucket quota and pricing before a long run.
2. In Hugging Face settings, create a **write** token. Add it to Kaggle Secrets as `HF_TOKEN`; never paste it into code, notebook output, Git, or chat.
3. Load it in a Kaggle notebook cell before training:

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```

4. Install the project requirements (which include a recent `huggingface_hub` CLI). Pass `--hf-bucket YOUR_HF_USERNAME/neuron-checkpoints` and a unique `--hf-prefix` for this run.

The trainer writes local `latest.pt` every 200 steps by default; the latest **full resume checkpoint** is uploaded to the bucket every 500 steps by default. `--checkpoint-interval` and `--remote-checkpoint-interval` can be changed independently. The bucket keeps the current `latest.pt` path rather than accumulating one version per upload. On a remote upload, the trainer also syncs `best.pt` if it improved since the previous remote sync; tokenizer and config are uploaded at run start. Uploads are synchronous and checkpoints are large, so training pauses while each remote transfer completes. A full latest checkpoint may be multiple GB; check bandwidth and bucket quota.

After a Kaggle session restart, set `HF_TOKEN` again, use the same `--hf-bucket`, `--hf-prefix`, source manifest, tokenizer path and architecture flags, and add `--resume`. If local `latest.pt` or tokenizer is missing, the trainer downloads it from the bucket. The source manifest and tokenizer hashes are checked. The remote interval means a crash can lose up to roughly 500 steps since the last successful upload; the latest local checkpoint is more frequent while the runtime survives.

**Experiment disclosure:** Neuron's bucket contains intermediate, unvalidated research checkpoints. Public availability is not an endorsement or a performance claim. We will publish a separately evaluated best/SFT model and model card only after training and safety/evaluation work are complete.

## Training checkpoints and recovery

- `latest.pt` stores model, optimizer and streaming cursor for same-run resume.
- `best.pt` stores the best validation weights; use it as the base for a new SFT run.
- `--resume` continues the optimizer and data stream. `--init-from path/to/best.pt` starts from weights with a fresh optimizer and must use a new output directory.
- The new Neuron hybrid architecture is incompatible with older GPT-style experiment checkpoints; start a fresh run.
- At 229,766,144 FP32 parameters, weights alone are roughly 0.92 GB. Optimizer moments make a full resume checkpoint several times larger. `best.pt` is weights-only; `latest.pt` is the large full-state file.

After a stable pretraining run, an SFT experiment can be kept separate from the base checkpoint:

```bash
python sft.py \
  --base-checkpoint /path/to/pretraining/best.pt \
  --tokenizer /path/to/tokenizer.json \
  --train-jsonl /path/to/instructions-train.jsonl \
  --val-jsonl /path/to/instructions-val.jsonl \
  --out-dir /path/to/neuron-sft
```

Use licensed, reviewed Hindi/English instruction data, keep held-out evaluation examples separate, and compare the result against the base model. This project does not ship an instruction dataset or implement DPO/RL yet. Do not use an LFM teacher checkpoint or distill its responses unless the scratch-only rule is explicitly changed.

## Sandbox smoke tests

The tests below use tiny temporary data/models on CPU. They test software paths, **not** 230M GPU performance, full-quality training, or a real Hugging Face account/bucket upload:

```bash
python tests/smoke_model.py
python tests/smoke_stream_train.py
python tests/smoke_hf_bucket.py
```

## Files

- `model.py` — Neuron hybrid model, config and parameter counter.
- `train_stream.py` — streamed pretraining, validation, atomic local checkpoints, HF Bucket upload/restore.
- `train.py`, `prepare.py` — local-corpus alternative.
- `sft.py` — supervised instruction-tuning starter.
- `generate.py` — checkpoint generation.
- `examples/stream_sources.hi-en.json` — editable Hindi/English source manifest.
- `RESEARCH.md` — feasibility, data, token budget and evaluation notes.
