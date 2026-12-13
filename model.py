"""Neuron: a compact, from-scratch hybrid convolution/GQA causal language model.

The design is inspired by efficient edge-model ideas (causal gated convolutions
and grouped-query attention), but is an original implementation and does not
load or copy pretrained LFM weights.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


DEFAULT_LAYER_TYPES = [
    "conv", "conv", "attention", "conv", "attention", "conv", "attention",
    "conv", "attention", "conv", "attention", "conv", "attention", "conv",
]


@dataclass
class NeuronConfig:
    vocab_size: int
    block_size: int = 512
    n_layer: int = 14
    n_head: int = 16
    n_kv_head: int = 8
    n_embd: int = 1024
    intermediate_size: int = 2560
    conv_kernel_size: int = 4
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    activation_checkpointing: bool = True
    layer_types: Optional[list] = None

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [DEFAULT_LAYER_TYPES[index % len(DEFAULT_LAYER_TYPES)] for index in range(self.n_layer)]
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_head:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.n_embd // self.n_head % 2:
            raise ValueError("Attention head dimension must be even for rotary embeddings")
        if self.vocab_size < 1 or self.block_size < 1:
            raise ValueError("vocab_size and block_size must be positive")
        if self.n_layer != len(self.layer_types):
            raise ValueError("n_layer must equal the number of entries in layer_types")
        if any(layer_type not in {"conv", "attention"} for layer_type in self.layer_types):
            raise ValueError("layer_types entries must be 'conv' or 'attention'")
        if self.conv_kernel_size < 2 or self.intermediate_size < 1:
            raise ValueError("conv_kernel_size must be >= 2 and intermediate_size must be positive")

    def to_dict(self):
        return asdict(self)


# Backwards-compatible config symbol for the repository's old script names.
GPTConfig = NeuronConfig


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
        return x * self.weight


def apply_rotary(q, k, theta):
    """Apply RoPE to [batch, heads, time, head_dim] query and key tensors."""
    length, head_dim = q.size(-2), q.size(-1)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim))
    positions = torch.arange(length, device=q.device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    cos = angles.cos().to(dtype=q.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=q.dtype)[None, None, :, :]

    def rotate(x):
        even, odd = x[..., 0::2], x[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return rotated.flatten(-2)

    return rotate(q), rotate(k)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up = nn.Linear(config.n_embd, 2 * config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate, value = self.gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.down(F.silu(gate) * value))


class CausalGatedConv(nn.Module):
    """Depthwise causal temporal convolution with two learned gates."""
    def __init__(self, config):
        super().__init__()
        width = config.n_embd
        self.in_proj = nn.Linear(width, 3 * width, bias=False)
        self.depthwise = nn.Conv1d(
            3 * width, 3 * width, kernel_size=config.conv_kernel_size,
            groups=3 * width, bias=False,
        )
        self.out_proj = nn.Linear(width, width, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.kernel_size = config.conv_kernel_size

    def forward(self, x):
        value, gate_a, gate_b = self.in_proj(x).chunk(3, dim=-1)
        joined = torch.cat((value, gate_a, gate_b), dim=-1).transpose(1, 2)
        joined = F.pad(joined, (self.kernel_size - 1, 0))
        value, gate_a, gate_b = self.depthwise(joined).transpose(1, 2).chunk(3, dim=-1)
        mixed = value * torch.sigmoid(gate_a) * torch.sigmoid(gate_b)
        return self.dropout(self.out_proj(mixed))


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.rope_theta = config.rope_theta
        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = config.dropout

    def forward(self, x):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = apply_rotary(q, k, self.rope_theta)
        repeat = self.n_head // self.n_kv_head
        if repeat > 1:
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        result = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        result = result.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.out_proj(result)


class NeuronBlock(nn.Module):
    def __init__(self, config, layer_type):
        super().__init__()
        self.norm_mixer = RMSNorm(config.n_embd, config.norm_eps)
        self.mixer = CausalGatedConv(config) if layer_type == "conv" else GroupedQueryAttention(config)
        self.norm_mlp = RMSNorm(config.n_embd, config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x):
        x = x + self.mixer(self.norm_mixer(x))
        x = x + self.mlp(self.norm_mlp(x))
        return x


class NeuronForCausalLM(nn.Module):
    def __init__(self, config: NeuronConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([NeuronBlock(config, kind) for kind in config.layer_types])
        self.final_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        residual_scale = 1.0 / math.sqrt(2 * config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.mixer.out_proj.weight, mean=0.0, std=0.02 * residual_scale)
            nn.init.normal_(block.mlp.down.weight, mean=0.0, std=0.02 * residual_scale)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        _, length = input_ids.shape
        if length > self.config.block_size:
            raise ValueError(f"Input length {length} exceeds block size {self.config.block_size}")
        x = self.dropout(self.token_embedding(input_ids))
        for block in self.blocks:
            if self.training and self.config.activation_checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, temperature=0.8, top_k=50):
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.block_size :]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, k).values[:, [-1]]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            input_ids = torch.cat((input_ids, next_token), dim=1)
        return input_ids


# Old imports still resolve, but generated/public config uses the Neuron identity.
GPT = NeuronForCausalLM


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def write_model_config(output_dir, config: NeuronConfig, parameter_count: int, tokenizer_file="tokenizer.json"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "_name_or_path": "Neuron-230M",
        "model_type": "neuron",
        "model_family": "Neuron",
        "architectures": ["NeuronForCausalLM"],
        "vocab_size": config.vocab_size,
        "hidden_size": config.n_embd,
        "num_hidden_layers": config.n_layer,
        "num_attention_heads": config.n_head,
        "num_key_value_heads": config.n_kv_head,
        "intermediate_size": config.intermediate_size,
        "max_position_embeddings": config.block_size,
        "layer_types": config.layer_types,
        "conv_kernel_size": config.conv_kernel_size,
        "rope_theta": config.rope_theta,
        "normalization": "RMSNorm",
        "norm_eps": config.norm_eps,
        "position_embedding_type": "RoPE",
        "tie_word_embeddings": True,
        "dropout": config.dropout,
        "activation_checkpointing": config.activation_checkpointing,
        "parameter_count": int(parameter_count),
        "torch_dtype": "float32",
        "trained_from_scratch": True,
        "tokenizer_file": tokenizer_file,
        "checkpoint_format": "neuron_native_pytorch_state_dict",
        "neuron_config": config.to_dict(),
        "note": "Custom Neuron architecture; load with this repository's model.py, not Transformers AutoModel directly.",
    }
    path = output_dir / "config.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
