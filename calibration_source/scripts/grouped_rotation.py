"""Grouped Key quantization; new experiments leave step-4 v1 code unchanged."""
import torch

from attention_geometry import AttentionAdapter, normalized_hadamard


def grouped_quantize(x, group_size, *, ste=False):
    if group_size not in (32, 64, 128) or x.shape[-1] % group_size:
        raise ValueError("Group size must be 32/64/128 and divide the head dimension")
    shape = x.shape
    z = x.float().reshape(*shape[:-1], shape[-1] // group_size, group_size)
    lo, hi = z.amin(-1, keepdim=True), z.amax(-1, keepdim=True)
    scale = torch.where(hi > lo, (hi - lo) / 15, torch.ones_like(lo))
    u = ((z - lo) / scale).clamp(0, 15)
    code = u + (u.round() - u).detach() if ste else u.round()
    return (code * scale + lo).reshape(shape).to(x.dtype)


def rotate_key(k, r):
    return k if r is None else (k.float() @ r.transpose(-1, -2)[None]).to(k.dtype)


def cache_key(k, r, group_size):
    result = rotate_key(k, r)
    return result if group_size is None else grouped_quantize(result, group_size)


def rotation_adapter(model, rotations, group_size, observer=None):
    transform = None if group_size is None else lambda k, layer: grouped_quantize(k, group_size)
    return AttentionAdapter(model, rotations, None, "identity" if rotations is None else "rotation_bf16",
                            observer=observer, key_transform=transform)


def hadamard_rotations(device, layers=36, heads=2, dim=128):
    return normalized_hadamard(dim).float().to(device).expand(layers, heads, dim, dim).contiguous()


def storage_accounting(group_size, dim=128):
    payload = dim * 4 // 8
    metadata = (dim // group_size) * 2 * 4  # FP32 scale and FP32 minimum
    return {"group_size": group_size, "payload_bytes_per_key": payload,
        "metadata_bytes_per_key": metadata, "total_bytes_per_key_if_packed": payload + metadata,
        "effective_key_bits_per_element": 4 + 64 / group_size,
        "metadata_over_payload": metadata / payload,
        "theoretical_key_compression": (dim * 2) / (payload + metadata),
        "theoretical_kv_compression_v_bf16": (dim * 4) / (payload + metadata + dim * 2),
        "actual_implementation": "BF16 reconstructed cache; no packing or measured memory saving"}


def qr_retract(matrix):
    q, upper = torch.linalg.qr(matrix)
    signs = torch.where(upper.diagonal(dim1=-2, dim2=-1) < 0, -1., 1.)
    return q * signs.unsqueeze(-2)


def orthogonality_error(r):
    rd = r.double()
    return (rd @ rd.transpose(-1, -2) - torch.eye(r.shape[-1], device=r.device, dtype=torch.float64)).abs().max().item()
