"""Explicit min-max fake quantization and immutable shared-prefix helpers."""
import torch
from transformers.cache_utils import DynamicCache

from attention_geometry import AttentionAdapter, normalized_hadamard

MODES = ("bf16", "hadamard_bf16", "identity_int4", "hadamard_int4", "identity_int2", "hadamard_int2")


def mode_settings(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    return mode.startswith("hadamard"), (int(mode[-1]) if "int" in mode else None)


def quantize_affine(key, bits):
    """Per last-axis vector. Includes both endpoints, including constant vectors.

    Returns uint8 codes (NOT bit-packed) and FP32 step/minimum. Computation is
    FP32; dequantization below deliberately rounds to the original cache dtype.
    """
    if bits not in (2, 4):
        raise ValueError("Only 2 and 4 bit baselines are specified")
    x = key.float()
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    levels = 2**bits - 1
    step = torch.where(hi > lo, (hi - lo) / levels, torch.ones_like(lo))
    codes = ((x - lo) / step).round().clamp(0, levels).to(torch.uint8)
    return codes, step, lo


def fake_quantize(key, bits):
    codes, step, lo = quantize_affine(key, bits)
    return (codes.float() * step + lo).to(key.dtype)


def transform_key(key, hadamard, bits, h):
    transformed = (key.float() @ h.T).to(key.dtype) if hadamard else key
    return fake_quantize(transformed, bits) if bits else transformed


def fixed_hadamard(model, device):
    dim = model.config.hidden_size // model.config.num_attention_heads
    h = normalized_hadamard(dim).float().to(device)
    rotations = h.expand(model.config.num_hidden_layers, model.config.num_key_value_heads, dim, dim)
    return h, rotations


def adapter_for(model, mode, rotations, observer=None):
    had, bits = mode_settings(mode)
    transform = (lambda key, layer: fake_quantize(key, bits)) if bits else None
    return AttentionAdapter(model, rotations, None, "rotation_bf16" if had else "identity",
                            observer=observer, key_transform=transform)


def clone_prefix_to_device(prefix, device):
    """Every question gets independent cache tensors, even on the same device."""
    return DynamicCache.from_legacy_cache(tuple((k.to(device).clone(), v.to(device).clone()) for k, v in prefix))


def prefix_unchanged(cache, initial, length):
    return [torch.equal(cache[i][0][:, :, :length], k) and
            torch.equal(cache[i][1][:, :, :length], v) for i, (k, v) in enumerate(initial)]


def continue_greedy(model, suffix_ids, cache, max_new_tokens, eos_ids, *, after_prefill=None):
    """Explicit cached greedy loop with full-length masks and automatic positions."""
    if suffix_ids.shape[1] == 0:
        raise ValueError("Question suffix must be nonempty")
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    eos_ids = set(eos_ids)
    length = cache.get_seq_length()
    inputs = suffix_ids
    generated = []
    first_logits = None
    for step in range(max_new_tokens):
        length += inputs.shape[1]
        result = model(input_ids=inputs, attention_mask=torch.ones(1, length, dtype=torch.long, device=inputs.device),
                       past_key_values=cache, use_cache=True, logits_to_keep=1)
        if step == 0:
            first_logits = result.logits[0, -1].float().cpu()
            if after_prefill is not None:
                after_prefill()
        token = result.logits[0, -1].argmax().item()
        generated.append(token)
        if token in eos_ids:
            return generated, first_logits, True
        inputs = torch.tensor([[token]], device=inputs.device)
    return generated, first_logits, False
