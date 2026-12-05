"""Frozen-objective, full-calibration tangent descent with bounded hard search."""

import torch

from geometric_robust import robust_type_loss
from learn_rotations import per_type_loss
from geometry_diagnostics import tangent_projection
from grouped_rotation import qr_retract, orthogonality_error


METHODS = ("average", "worst", "geometry")


def type_losses(keys, queries, rotations, method, *, ste):
    if method not in METHODS:
        raise ValueError(method)
    function = robust_type_loss if method == "geometry" else per_type_loss
    return function(keys, queries, rotations, 32, ste=ste)


def objective(values, method):
    return values.max() if method == "worst" else values.mean()


def type_weights(full_type_values, method):
    if method == "worst":
        mask = (full_type_values == full_type_values.max()).float()
        return mask / mask.sum()
    return torch.ones_like(full_type_values) / len(full_type_values)


@torch.no_grad()
def evaluate(keys, queries, rotations, method, microbatch=8):
    total = torch.zeros(queries.shape[3], device=rotations.device)
    for start in range(0, len(keys), microbatch):
        k = keys[start : start + microbatch].to(rotations.device)
        q = queries[start : start + microbatch].to(rotations.device)
        total += type_losses(k, q, rotations, method, ste=False) * len(k)
    return total / len(keys)


def full_gradient(keys, queries, rotations, method, current_type_values, microbatch=8):
    r = torch.nn.Parameter(rotations.detach().clone())
    weights = type_weights(current_type_values, method).detach()
    accumulated = torch.zeros_like(current_type_values)
    for start in range(0, len(keys), microbatch):
        k = keys[start : start + microbatch].to(r.device)
        q = queries[start : start + microbatch].to(r.device)
        values = type_losses(k, q, r, method, ste=True)
        fraction = len(k) / len(keys)
        ((values * weights).sum() * fraction).backward()
        accumulated += values.detach() * fraction
    # The global maximum is selected BEFORE chunked backward, not per minibatch.
    torch.testing.assert_close(accumulated, current_type_values, rtol=2e-6, atol=1e-8)
    assert r.grad is not None and torch.isfinite(r.grad).all()
    gradient = r.grad.detach().clone()
    return gradient, tangent_projection(rotations, gradient), weights


def choose_candidate(current_loss, candidate_losses, tolerance):
    index = min(range(len(candidate_losses)), key=lambda i: candidate_losses[i])
    return index if candidate_losses[index] < current_loss - tolerance else None


@torch.no_grad()
def candidates(rotations, tangent, relative_steps):
    norm = tangent.norm()
    direction = -tangent / norm.clamp_min(1e-30)
    scale = rotations.norm()
    if float(norm) == 0:
        direction.zero_()
    result = [
        qr_retract(rotations + step * scale * direction).contiguous()
        for step in relative_steps
    ]
    assert all(orthogonality_error(r) < 1e-5 for r in result)
    return result
