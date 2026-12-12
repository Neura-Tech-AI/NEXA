# NEXA: research notes and feasibility boundaries

Research checked on **12 December 2026**. These notes guide the starter recipe; they are not a claim that NEXA matches a frontier model.

## What “like DeepSeek-V4.1” means in practice

DeepSeek's own V4.1-Flash announcement describes a **552B-parameter MoE**, with 8B parameters active per input token and 16B per generated token. The official model card describes a 40-layer causal encoder-decoder and reports pretraining on 45T tokens. Those numbers are first-party model claims, not independently reproduced by this project. Sources: [official announcement](https://www.deepseek.com/en/news/deepseek-v4-1-flash/) and [official model card/report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).

A 100M dense model has roughly **5,520× fewer total parameters** than the reported 552B backbone and 80–160× fewer than V4.1-Flash's reported active parameter count. It cannot be expected to reproduce the model's multilingual knowledge, reasoning, coding, vision, tool-use, or agent performance. MoE sparsity lowers per-token active compute; it does not make a 100M model contain the same learned capacity. NEXA's current model is text-only.

As a second scale reference, DeepSeek's V3 technical report describes 671B total / 37B activated parameters, 14.8T pretraining tokens, and 2.788M H800 GPU-hours for pretraining, context extension, and post-training. Its report also describes a 2,048-H800 training cluster. Source: [DeepSeek-V3 Technical Report](https://github.com/deepseek-ai/DeepSeek-V3) and [paper](https://arxiv.org/abs/2412.19437).

## Data and compute planning

Hoffmann et al.'s Chinchilla paper found, in its compute-optimal experiments, that model size and training-token count should scale together; the well-known 70B model used 1.4T tokens. The often-quoted ~20 training tokens per parameter is a **rough planning heuristic**, not a guarantee and not universal across later training regimes or domain-specific goals. At 100M parameters it suggests roughly **2B distinct training tokens** for a compute-balanced run. That is far beyond a short free notebook session. Source: [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556).

For a free Kaggle/Colab project, the sensible first objective is a **resumable 100M-parameter experiment**, not a promise to consume the full 2B-token target. Measure unique clean tokens, repeats/epochs, GPU-hours, validation loss by language, and held-out generation quality. Checkpoints and data must be copied to persistent storage before a hosted runtime expires.

## NEXA starter decisions

- Dense decoder-only Transformer, trained with random initialization; no pretrained weights or teacher distillation.
- Default target is over 100M trainable parameters with a 16K byte-level BPE vocabulary, 24 layers, width 576, 9 attention heads, and 512-token context. The trainer checks the actual parameter count and refuses to start below 100M unless the user deliberately overrides that guard.
- Activation checkpointing, small micro-batch, gradient accumulation, CUDA BF16/FP16, validation, and resumable checkpoints reduce memory pressure; they do not remove the arithmetic cost of training.
- `train_stream.py` streams Hugging Face `IterableDataset`s, uses a bounded shuffle buffer, and stores stream cursor state in resumable checkpoints. Hugging Face documents streaming without full local download and `state_dict`-based resume; shuffle-buffer items may be refilled after restore. Source: [Hugging Face streaming guide](https://huggingface.co/docs/datasets/stream).
- A useful assistant requires a separate instruction-tuning stage and language-specific evaluation after base pretraining. `sft.py` provides a basic supervised instruction-tuning stage; it does not make the result production-ready or add RLHF/RLAIF.
- Data quality and rights matter. AI4Bharat's IndicCorpV2 dataset card says it covers 24 Indic languages, and states CC-0 for the released dataset; inspect the current card, original paper, and terms before use, especially for commercial use. Sources: [IndicCorpV2 dataset card](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) and [ACL paper](https://aclanthology.org/2023.acl-long.693/). For English, Hugging Face's FineWeb card describes a very large Common Crawl corpus under ODC-By 1.0; use a permitted, manageable subset and follow attribution / Common Crawl terms rather than attempting to download the full corpus to a free notebook. Source: [FineWeb dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb). Balance the language mixture before tokenizer training. NEXA does not download or redistribute any third-party corpus.

## Suggested run sequence

1. Verify the full tokenizer/model/training/checkpoint/generation path with a small corpus and short run.
2. Prepare a deduplicated, documented, balanced corpus for the chosen languages; preserve source/license records and a held-out validation set.
3. Run 100M pretraining with checkpoints on persistent storage. Resume across notebook sessions; report tokens and GPU time, not just steps.
4. Evaluate language-wise perplexity and fixed prompts before changing architecture or training settings.
5. Only after the base model is stable, instruction-tune on licensed prompt/response data and compare on held-out tasks. Do not add RL or reasoning claims without suitable data, reward checks, and evaluations.

The current sandbox has no training corpus or CUDA runtime, so model weights have **not** been produced here. The code is a runnable training pipeline for the user's Kaggle/Colab environment, not an already trained model artifact.
