"""Qwen2-specific post-RoPE instrumentation, GQA-aware rotations and replay.

Column convention: R = B H and x' = R x. Tensors store row vectors, so
apply x @ R.T. V is never rotated. Keys are transformed BEFORE cache.update.
The adapter is scoped to model instances and restores each original forward.
"""
from contextlib import AbstractContextManager
from types import MethodType

import torch
from transformers.models.qwen2.modeling_qwen2 import (
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)


def normalized_hadamard(dim):
    if dim <= 0 or dim & (dim - 1):
        raise ValueError("Hadamard dimension must be a positive power of two")
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < dim:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h / dim**0.5


def make_rotations(layers, kv_heads, dim, block_size, seed):
    if dim % block_size:
        raise ValueError("Block size must divide the head dimension")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    h = normalized_hadamard(dim)
    matrices = []
    for _ in range(layers):
        heads = []
        for _ in range(kv_heads):
            blocks = []
            for _ in range(dim // block_size):
                a = torch.randn(block_size, block_size, generator=generator, dtype=torch.float64)
                q, upper = torch.linalg.qr(a)
                signs = torch.where(upper.diag() < 0, -1.0, 1.0)
                blocks.append(q * signs)
            heads.append(torch.block_diag(*blocks) @ h)
        matrices.append(torch.stack(heads))
    signs = (torch.randint(0, 2, (layers, kv_heads, dim), generator=generator) * 2 - 1).to(torch.float64)
    return torch.stack(matrices), signs


def rotate_qk(query, key, matrices):
    """Each physical KV head's R is shared by its associated query heads."""
    batch, query_heads, tokens, dim = query.shape
    kv_heads = key.shape[1]
    if query_heads % kv_heads or matrices.shape != (kv_heads, dim, dim):
        raise ValueError("Invalid GQA mapping or rotation shape")
    groups = query_heads // kv_heads
    grouped = query.reshape(batch, kv_heads, groups, tokens, dim)
    q = torch.matmul(grouped, matrices.transpose(-1, -2)[None, :, None])
    k = torch.matmul(key, matrices.transpose(-1, -2)[None])
    return q.reshape_as(query), k


def sign_qk(query, key, signs):
    groups = query.shape[1] // key.shape[1]
    return (query * signs.repeat_interleave(groups, dim=0)[None, :, None].to(query.dtype),
            key * signs[None, :, None].to(key.dtype))


def attention_replay(query, key, value, query_positions, *, native_bf16=False):
    """Selected query rows, full physical K/V heads, causal mask in absolute positions."""
    groups = query.shape[1] // key.shape[1]
    k = repeat_kv(key, groups)
    v = repeat_kv(value, groups)
    scores = torch.matmul(query, k.transpose(-1, -2)) * query.shape[-1]**-0.5
    valid = torch.arange(key.shape[-2], device=query.device)[None, :] <= query_positions[:, None]
    masked = scores.masked_fill(~valid[None, None], -torch.inf)
    if native_bf16:
        probs = torch.softmax(masked, dim=-1, dtype=torch.float32).to(query.dtype)
    else:
        probs = torch.softmax(masked, dim=-1)
    return scores, probs, torch.matmul(probs, v), valid


def error_metrics(reference, candidate, valid=None):
    ref = reference.to(torch.float64)
    candidate = candidate.to(torch.float64)
    if valid is not None:
        mask = valid[None, None].expand_as(ref)
        ref, candidate = ref[mask], candidate[mask]
    diff = candidate - ref
    return {"max_abs": diff.abs().max().item(),
            "relative_l2": (torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref).clamp_min(1e-30)).item(),
            "rms": diff.square().mean().sqrt().item()}


class AttentionAdapter(AbstractContextManager):
    """Minimal transcription of installed Qwen2Attention.forward, with explicit hooks."""

    def __init__(self, model, rotations, signs, mode="identity", observer=None, key_transform=None):
        if mode not in {"identity", "sign", "rotation_bf16"}:
            raise ValueError("Unknown adapter mode")
        if model.config._attn_implementation != "eager":
            raise ValueError("This audited adapter requires the eager attention backend")
        self.model, self.rotations, self.signs = model, rotations, signs
        self.mode, self.observer = mode, observer
        self.key_transform = key_transform
        self.originals = []
        self.check_cache = False
        self.cache_checks = []

    def __enter__(self):
        for layer in self.model.model.layers:
            module = layer.self_attn
            self.originals.append((module, module.forward))
            owner = self

            def forward(attn, hidden_states, position_embeddings, attention_mask,
                        past_key_values=None, cache_position=None, **kwargs):
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, attn.head_dim)
                q = attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                k = attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                v = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                idx = attn.layer_idx
                if owner.mode == "sign":
                    q, k = sign_qk(q, k, owner.signs[idx])
                elif owner.mode == "rotation_bf16":
                    original_dtype = q.dtype
                    q, k = rotate_qk(q.float(), k.float(), owner.rotations[idx].float())
                    q, k = q.to(original_dtype), k.to(original_dtype)
                if owner.key_transform is not None:
                    k = owner.key_transform(k, idx)
                new_key, new_value = k, v
                old_key = old_value = None
                old_length = 0
                if past_key_values is not None:
                    old_length = past_key_values.get_seq_length(idx)
                    if old_length and owner.check_cache:
                        old_key, old_value = past_key_values[idx]
                    k, v = past_key_values.update(k, v, idx, {"sin": sin, "cos": cos, "cache_position": cache_position})
                if old_key is not None:
                    owner.cache_checks.append({
                        "layer": idx, "old_length": old_length, "new_length": k.shape[-2],
                        "old_key_prefix_bitwise_unchanged": torch.equal(k[:, :, :old_length], old_key),
                        "old_value_prefix_bitwise_unchanged": torch.equal(v[:, :, :old_length], old_value),
                        "new_key_written_once": torch.equal(k[:, :, old_length:], new_key),
                        "new_value_unchanged": torch.equal(v[:, :, old_length:], new_value),
                    })
                output, weights = eager_attention_forward(
                    attn, q, k, v, attention_mask,
                    dropout=0.0 if not attn.training else attn.attention_dropout,
                    scaling=attn.scaling, sliding_window=attn.sliding_window, **kwargs,
                )
                if owner.observer is not None:
                    owner.observer(attn, q, k, v, attention_mask, output, old_length)
                output = output.reshape(*input_shape, -1).contiguous()
                return attn.o_proj(output), weights

            module.forward = MethodType(forward, module)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for module, original in self.originals:
            module.forward = original
        self.originals.clear()
        return False
