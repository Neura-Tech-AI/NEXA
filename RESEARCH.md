# Neuron: research, target and feasibility notes

Research checked on **12 December 2026**. This document separates published model facts from our own implementation and goals. A target on paper is not a trained or benchmark-verified result.

## Target reference: LiquidAI/LFM2.5-230M

The official model card reports **230M parameters**, **14 layers** (8 double-gated convolution blocks and 6 grouped-query attention blocks), a **65,536-token vocabulary**, **32,768-token context**, and a **19T-token pretraining budget**. Its listed languages are English, Arabic, Chinese, French, German, Italian, Japanese, Korean, and Portuguese/Spanish. The model card describes a post-training recipe of SFT, DPO, and multi-domain RL; its 230M instruction checkpoint is distilled from LFM2.5-350M. Sources: [official LFM2.5-230M model card](https://huggingface.co/LiquidAI/LFM2.5-230M) and [official card README](https://huggingface.co/LiquidAI/LFM2.5-230M/blob/main/README.md).

The user's linked GGUF repository is a quantized inference distribution. GGUF packaging/quantization does not provide the base model's training recipe or turn its quantized weights into a scratch-training shortcut. Our rule remains: **Neuron starts from random weights**; no LFM checkpoint or distilled LFM outputs are used unless the user explicitly revises the scratch-only requirement.

## What Neuron implements now

- An original, scratch-initialized text decoder with an LFM-inspired *shape*: 14 blocks, an 8-convolution/6-GQA pattern, grouped-query attention, SwiGLU, RMSNorm and RoPE. The causal gated-convolution implementation is our own; it does not claim exact layer-for-layer equivalence with Liquid AI's implementation.
- A default target near 230M parameters, with exact count verified at training startup. The initial context is 512 tokens for memory/throughput testing, not 32K. Long-context extension has not been implemented or validated.
- Hindi/English text streaming as the first specialization. The current example manifest uses IndicCorpV2 Hindi and FineWeb English; sample by actual token counts before claiming a 50/50 mixture.
- SFT script starter only; no licensed assistant dataset, RL pipeline, multilingual benchmark harness, image/video encoder, quantization-aware training, or production serving package is bundled.

## Honest comparison goal

The project goal is to **challenge the 230M reference on a predefined Hindi/English task suite**, not to claim broad superiority on all LFM benchmarks. The LFM card does not list Hindi among its supported languages, so a Hindi-focused strength is a plausible research hypothesis—not evidence of a win. A meaningful comparison requires the same prompt formatting, decoding settings, held-out examples, scoring code, and repeated runs for both models. Publish task-level results and failures, not only a single average.

Suggested evaluation categories:

1. Language-model quality: held-out Hindi and English cross-entropy/perplexity, reported separately.
2. Instruction adherence: held-out Hindi/English prompts, structured-output validity, and human-reviewed failures.
3. Extraction and tool use: exact schema validity, argument correctness, and task success where execution is safe.
4. Knowledge/reasoning: a small, licensed or otherwise permitted, decontaminated benchmark set; do not train on its questions or answers.
5. Resource footprint: parameter count, checkpoint bytes, peak VRAM/RAM, prefill/decode tokens per second, latency, and exact quantization/runtime.

LFM reports 19T pretraining tokens. At the previously observed ~7,400 positions/second on the user's older dual-T4 run (which used a different, smaller architecture), simply dividing gives over 80 years for 19T positions; this is only a scale illustration, **not** a throughput forecast for the new model or a compute estimate. The new 230M hybrid model will have different throughput, and the previous run's measured speed must not be assumed. Achieving the full reference data budget requires a substantial distributed compute/data operation beyond the user's current free-notebook setup.

Therefore the practical milestones are:

1. **Correctness smoke test:** tiny in-code model verifies conv/attention forward, backward, generation, checkpoint round-trip, and finite loss.
2. **T4 stability test:** actual target-sized architecture at a small context and short steps; measure memory, positions/s, and loss; save/restore from Drive.
3. **Data/evaluation foundation:** pin dataset revisions; audit licenses; deduplicate; quantify token/language mixture; prepare independent validation/test sets.
4. **Useful specialization:** train in restartable sessions, track data tokens and GPU-hours, compare on fixed Hindi/English evaluation. Do not jump to 32K context before stable short-context learning.
5. **Post-training:** curate and review licensed SFT examples, then benchmark. DPO/RL only after reliable preference data or objectively verifiable reward functions exist.
6. **Scale only with evidence/resources:** if held-out quality improves and there is reliable compute/storage, extend training/context or acquire more resources; otherwise optimize a narrow task rather than inflate parameter counts.

## Stability, checkpoints and data care

- `train_stream.py` saves `latest.pt` atomically every 200 optimizer steps by default (configurable to 500) and copies it to a configured rclone Google Drive remote. A best-validation `best.pt` is uploaded only on improvement. Latest and best names overwrite in Drive rather than accumulating unbounded snapshots.
- Full resume state includes optimizer and stream cursor; `best.pt` is a weights-only initialization point. When a new Kaggle session starts, `--resume --drive-remote ...` can restore the latest checkpoint and tokenizer from Drive.
- A full-state checkpoint can be multiple gigabytes. A Kaggle runtime does not automatically mount Google Drive; configure rclone credentials as Kaggle Secrets, never commit or display them. Verify Drive uploads and preserve enough quota.
- The stream manifest hash and tokenizer hash are stored and checked on resume. Dataset licensing and provider terms still apply; streaming avoids corpus storage, not the need for permission to train.

## References

- Liquid AI, [LFM2.5-230M Hugging Face card](https://huggingface.co/LiquidAI/LFM2.5-230M).
- Liquid AI, [LFM2.5 model release notes](https://www.liquid.ai/blog/lfm2-5-230m).
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (a rough scaling reference; not a universal recipe).
- AI4Bharat, [IndicCorpV2 dataset card](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) and [paper](https://aclanthology.org/2023.acl-long.693/).
- Hugging Face, [FineWeb dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb) and [streaming guide](https://huggingface.co/docs/datasets/stream).
