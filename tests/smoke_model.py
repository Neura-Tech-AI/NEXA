"""CPU correctness smoke test for Neuron; run with `python tests/smoke_model.py`."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model import NeuronConfig, NeuronForCausalLM, count_parameters, write_model_config


def main():
    torch.manual_seed(7)
    config = NeuronConfig(
        vocab_size=128,
        block_size=16,
        n_layer=3,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        intermediate_size=128,
        conv_kernel_size=4,
        activation_checkpointing=False,
        layer_types=["conv", "attention", "conv"],
    )
    model = NeuronForCausalLM(config)
    assert count_parameters(model) > 0
    ids = torch.randint(0, config.vocab_size, (2, 12))
    logits, loss = model(ids, ids)
    assert logits.shape == (2, 12, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())

    model.eval()
    generated = model.generate(ids[:1, :3], max_new_tokens=2, temperature=1.0, top_k=8)
    assert generated.shape == (1, 5)

    with tempfile.TemporaryDirectory() as directory:
        out_dir = Path(directory)
        config_path = write_model_config(out_dir, config, count_parameters(model))
        metadata = json.loads(config_path.read_text(encoding="utf-8"))
        assert metadata["model_type"] == "neuron"
        assert metadata["model_family"] == "Neuron"
        assert metadata["architectures"] == ["NeuronForCausalLM"]
        checkpoint_path = out_dir / "roundtrip.pt"
        torch.save({"model": model.state_dict(), "config": config.to_dict()}, checkpoint_path)
        restored = NeuronForCausalLM(NeuronConfig(**torch.load(checkpoint_path, weights_only=True)["config"]))
        restored.load_state_dict(torch.load(checkpoint_path, weights_only=True)["model"])
        with torch.inference_mode():
            restored_logits, _ = restored(ids)
        assert torch.allclose(logits.detach(), restored_logits, atol=1e-5, rtol=1e-5)

    print("Neuron CPU smoke test passed: conv/GQA forward+backward, generation, config identity, checkpoint round-trip.")


if __name__ == "__main__":
    main()
