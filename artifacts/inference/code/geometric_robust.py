"""Frozen-radius affine score robustness and calibration-only directional coverage."""

import torch
import numpy as np
from safetensors.torch import save_file
from grouped_rotation import grouped_quantize
from run_key_baselines import write_json


def robust_type_loss(keys, queries, rotations, group_size, *, ste, rho=0.05):
    k, q = keys.float(), queries.float()
    kr = (k @ rotations.transpose(-1, -2)[None]).to(torch.bfloat16)
    qr = (q @ rotations.transpose(-1, -2)[None, :, :, None]).to(torch.bfloat16).float()
    khat = grouped_quantize(kr, group_size, ste=ste).float()
    reference = q @ k.transpose(-1, -2).unsqueeze(3)
    residual = qr @ khat.transpose(-1, -2).unsqueeze(3) - reference
    error = khat @ rotations[None] - k
    radius_term = (
        rho
        * q.norm(dim=-1).unsqueeze(-1)
        * error.norm(dim=-1).unsqueeze(3).unsqueeze(3)
    )
    energy = reference.square().mean(dim=(-2, -1)).clamp_min(1e-12)
    loss = (residual.abs() + radius_term).square().mean(dim=(-2, -1)) / energy
    return loss.mean(dim=(0, 1, 2))


def projected_coverage(q, basis, ranks):
    """q [...,head,rows,dim], basis [head,dim,dim], top eigenvectors FIRST."""
    projected = q.float() @ basis.float()
    mask = torch.arange(q.shape[-1], device=q.device) < ranks[..., None]
    numerator = (projected.square() * mask.unsqueeze(-2)).sum(-1)
    denominator = q.float().square().sum(-1)
    return torch.where(
        denominator > 0, numerator / denominator.clamp_min(1e-30), 0.0
    ).clamp(0, 1)


def layer_coverage(query, basis, ranks):
    # Preserve GQA mapping, and average equally over token rows and all query heads.
    grouped = query.reshape(query.shape[0], 2, -1, query.shape[-1])
    return float(projected_coverage(grouped, basis, ranks).mean())


@torch.no_grad()
def fit_coverage(keys, queries, meta, documents, out, settings):
    assert meta["heldout"] not in meta["types"]
    # No centering: coverage concerns directions through the origin, not offsets.
    gram = torch.zeros(36, 2, 128, 128, dtype=torch.float64)
    count = 0
    for start in range(0, len(queries), 8):
        q = queries[start : start + 8].to("cuda:0").float()
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        flat = q.permute(1, 2, 0, 3, 4, 5).reshape(36, 2, -1, 128)
        gram += (flat.transpose(-1, -2) @ flat).double().cpu()
        count += flat.shape[-2]
    gram /= count
    eigenvalues, eigenvectors = torch.linalg.eigh((gram + gram.transpose(-1, -2)) / 2)
    eigenvalues = eigenvalues.flip(-1).clamp_min(0)
    basis = eigenvectors.flip(-1).float()
    cumulative = eigenvalues.cumsum(-1) / eigenvalues.sum(-1, keepdim=True).clamp_min(
        1e-30
    )
    ranks = (cumulative < settings["energy_fraction"]).sum(-1).add(1).clamp_max(128)
    assert torch.isfinite(basis).all()
    scores = []
    basis_gpu = basis.to("cuda:0")
    ranks_gpu = ranks.to("cuda:0")
    for di, doc in enumerate(documents):
        for ti, typ in enumerate(meta["types"]):
            questions = [q for q in doc["questions"] if q["type"] == typ]
            block = queries[di, :, :, ti].to("cuda:0")
            assert block.shape[-2] % len(questions) == 0
            for question, rows in zip(questions, block.chunk(len(questions), dim=-2)):
                score = float(projected_coverage(rows, basis_gpu, ranks_gpu).mean())
                scores.append({"id": question["id"], "type": typ, "coverage": score})
    assert {r["id"] for r in scores} == set(meta["question_ids"])
    threshold = float(np.quantile([r["coverage"] for r in scores], 0.10))
    save_file(
        {
            "basis": basis.contiguous(),
            "ranks": ranks.contiguous(),
            "eigenvalues": eigenvalues.contiguous(),
        },
        str(out / "coverage.safetensors"),
    )
    write_json(
        out / "coverage_calibration.json",
        {
            "status": "complete",
            "fit_question_ids": meta["question_ids"],
            "heldout": meta["heldout"],
            "definition": settings,
            "low_coverage_threshold": threshold,
            "calibration_scores": scores,
            "rank_min": int(ranks.min()),
            "rank_median": float(ranks.float().median()),
            "rank_max": int(ranks.max()),
            "test_inference": False,
        },
    )
