"""Read-only probes of a frozen quantization objective; no checkpoint selection."""

import numpy as np
import torch
from scipy.stats import rankdata

from grouped_rotation import grouped_quantize


COMPONENTS = ("score", "cross", "radius_squared", "total")


def loss_components(keys, queries, rotations, group=32, rho=0.05):
    """Return [document, layer, KV head, type, component], before averaging."""
    k, q = keys.float(), queries.float()
    kr = (k @ rotations.transpose(-1, -2)[None]).bfloat16()
    qr = (q @ rotations.transpose(-1, -2)[None, :, :, None]).bfloat16().float()
    khat = grouped_quantize(kr, group, ste=False).float()
    reference = q @ k.transpose(-1, -2).unsqueeze(3)
    z = qr @ khat.transpose(-1, -2).unsqueeze(3) - reference
    e = khat @ rotations[None] - k
    b = rho * q.norm(dim=-1).unsqueeze(-1) * e.norm(dim=-1).unsqueeze(3).unsqueeze(3)
    energy = reference.square().mean(dim=(-2, -1)).clamp_min(1e-12)
    terms = (z.square(), 2 * z.abs() * b, b.square(), (z.abs() + b).square())
    return torch.stack([t.mean(dim=(-2, -1)) / energy for t in terms], dim=-1)


def tangent_projection(r, direction):
    rtg = r.transpose(-1, -2) @ direction
    return direction - r @ ((rtg + rtg.transpose(-1, -2)) / 2)


def damage_counts(rows):
    n = len(rows)
    eligible = sum(r["bf16_correct"] for r in rows)
    damaged = sum(r["bf16_correct"] and not r["correct"] for r in rows)
    repaired = sum(not r["bf16_correct"] and r["correct"] for r in rows)
    return {
        "n": n,
        "documents": len({r["document_id"] for r in rows}),
        "bf16_correct": eligible,
        "quantized_correct": sum(r["correct"] for r in rows),
        "damaged": damaged,
        "repaired": repaired,
        "conditional_damage_rate": damaged / eligible if eligible else None,
        "net_accuracy_loss": (damaged - repaired) / n if n else None,
        "mean_coverage": float(np.mean([r["coverage"] for r in rows])) if n else None,
    }


def correlation(x, y, *, rank=False, strata=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    if rank:
        x, y = rankdata(x), rankdata(y)
    else:
        x, y = x.copy(), y.copy()
    if strata is not None:
        strata = np.asarray(strata)
        for s in np.unique(strata):
            mask = strata == s
            x[mask] -= x[mask].mean()
            y[mask] -= y[mask].mean()
    if np.std(x) < 1e-14 or np.std(y) < 1e-14:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def cluster_indices(rows, repetitions, seed):
    docs = sorted({r["document_id"] for r in rows})
    indices = [
        np.array([i for i, r in enumerate(rows) if r["document_id"] == d]) for d in docs
    ]
    rng = np.random.default_rng(seed)
    return [
        np.concatenate([indices[j] for j in draw])
        for draw in rng.integers(0, len(docs), (repetitions, len(docs)))
    ]


def interval(values):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return {
        "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if finite else None,
        "valid_replicates": len(finite),
    }


def damage_gap(rows, draws):
    eligible = np.array([r["bf16_correct"] for r in rows], bool)
    damage = np.array([r["bf16_correct"] and not r["correct"] for r in rows], bool)
    low = np.array([r["low_coverage"] for r in rows], bool)

    def estimate(ids):
        a = eligible[ids] & low[ids]
        b = eligible[ids] & ~low[ids]
        if not a.any() or not b.any():
            return None
        return float(damage[ids][a].mean() - damage[ids][b].mean())

    return {
        "low_minus_other": estimate(np.arange(len(rows))),
        **interval([estimate(i) for i in draws]),
    }


def association(rows, metric, draws, *, condition_bf16=False, adjust=False):
    eligible = np.array(
        [r["bf16_correct"] if condition_bf16 else True for r in rows], bool
    )
    x = np.array([r["coverage"] for r in rows])
    y = np.array([r[metric] for r in rows], float)
    strata = np.array([r["type"] + "/" + r["length"] for r in rows])

    def estimate(ids, rank):
        ids = ids[eligible[ids]]
        return correlation(
            x[ids], y[ids], rank=rank, strata=strata[ids] if adjust else None
        )

    all_ids = np.arange(len(rows))
    return {
        "n": int(eligible.sum()),
        "documents": len({r["document_id"] for i, r in enumerate(rows) if eligible[i]}),
        "pearson": estimate(all_ids, False),
        "spearman" if not adjust else "partial_rank_correlation": estimate(
            all_ids, True
        ),
        "adjustment": "type_x_length group means removed after ranking"
        if adjust
        else None,
        **interval([estimate(i, True) for i in draws]),
    }
