"""Projected Adam with STE; true calibration objective selects checkpoints."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from dataset_protocol import file_sha, load_fold
from grouped_rotation import grouped_quantize, hadamard_rotations, orthogonality_error, qr_retract
from run_key_baselines import ROOT, write_json
from run_rotation_evaluation import pilot_documents


def per_type_loss(keys, queries, rotations, group_size, *, ste):
    """Mean per-document/layer/physical-head relative squared SCORE error.

    Q rows are associated GQA heads concatenated within each query type.
    Only fixed shared-prefix keys are sampled, so every Q may see every K.
    """
    k, q = keys.float(), queries.float()
    kr = (k @ rotations.transpose(-1, -2)[None]).to(torch.bfloat16)
    qr = (q @ rotations.transpose(-1, -2)[None, :, :, None]).to(torch.bfloat16).float()
    khat = grouped_quantize(kr, group_size, ste=ste).float()
    reference = q @ k.transpose(-1, -2).unsqueeze(3)
    candidate = qr @ khat.transpose(-1, -2).unsqueeze(3)
    energy = reference.square().mean(dim=(-2, -1)).clamp_min(1e-12)
    relative_squared = (candidate-reference).square().mean(dim=(-2, -1)) / energy
    return relative_squared.mean(dim=(0, 1, 2))


def objective(losses, method):
    if method == "average":
        return losses.mean()
    if method == "worst":
        return losses.max()
    raise ValueError(method)


@torch.no_grad()
def evaluate(keys, queries, rotations, group_size, batch):
    total = torch.zeros(queries.shape[3], device=rotations.device)
    for start in range(0, len(keys), batch):
        k = keys[start:start+batch].to(rotations.device)
        q = queries[start:start+batch].to(rotations.device)
        total += per_type_loss(k, q, rotations, group_size, ste=False) * len(k)
    return total / len(keys)


def run(args, out):
    frozen_path, feature_dir = Path(args.frozen).resolve(), Path(args.features).resolve()
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    protocol = frozen["learning_protocol"]
    meta = json.loads((feature_dir / "selection.json").read_text(encoding="utf-8"))
    assert meta["status"] == "complete" and meta["role"] == "fit"
    assert meta["heldout"] not in meta["types"] and len(meta["types"]) == 2
    assert file_sha(feature_dir / "features.safetensors") == meta["feature_sha256"]
    cfg = json.loads((ROOT / "configs/key_baselines_v1.json").read_text(encoding="utf-8"))
    allowed = pilot_documents(cfg, "fit", meta["heldout"]) if meta["stage"] == "pilot" else load_fold(ROOT / cfg["dataset_dir"], meta["heldout"], "fit")
    assert set(meta["question_ids"]) == {q["id"] for d in allowed for q in d["questions"]}
    assert meta["document_ids"] == [d["document_id"] for d in allowed]
    if meta["stage"] == "formal":
        assert args.pilot_evaluation is not None
        pilot = json.loads((Path(args.pilot_evaluation) / "summary.json").read_text(encoding="utf-8"))
        assert pilot["status"] == "complete" and pilot["kind"] == "pilot"
    torch.set_num_threads(4)
    torch.manual_seed(protocol["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tensors = load_file(str(feature_dir / "features.safetensors"))
    keys, queries = tensors["keys"], tensors["queries"]
    assert list(keys.shape) == meta["keys_shape"] and list(queries.shape) == meta["queries_shape"]
    steps = protocol[f"{meta['stage']}_steps"]
    batch = min(protocol["batch_documents"], len(keys))
    rng = np.random.default_rng(protocol["seed"])
    schedule = [rng.choice(len(keys), batch, replace=False).tolist() for _ in range(steps)]
    write_json(out / "batch_schedule.json", schedule)
    write_json(out / "frozen_config.json", frozen)
    shutil.copyfile(feature_dir / "selection.json", out / "feature_selection.json")
    (out / "sources").mkdir()
    for name in ("learn_rotations.py", "grouped_rotation.py", "dataset_protocol.py"):
        shutil.copyfile(ROOT / "scripts" / name, out / "sources" / name)
    initial = hadamard_rotations("cuda:0")
    save_file({"rotations": initial.cpu()}, str(out / "initial.safetensors"))
    group = frozen["group_size"]
    results, histories = {}, []
    started = time.perf_counter()
    initial_losses = evaluate(keys, queries, initial, group, batch)
    for method in ("average", "worst"):
        r = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.Adam([r], lr=protocol["learning_rate"], betas=tuple(protocol["adam_betas"]), eps=protocol["adam_epsilon"])
        best = float(objective(initial_losses, method))
        best_r = initial.clone()
        best_step = 0
        initial_value = best
        method_history = [{"method": method, "step": 0, "true_type_losses": initial_losses.tolist(),
            "true_objective": best, "orthogonality_max_abs": orthogonality_error(r)}]
        gradients = []
        for step, indices in enumerate(schedule, start=1):
            optimizer.zero_grad(set_to_none=True)
            k, q = keys[indices].to("cuda:0"), queries[indices].to("cuda:0")
            losses = per_type_loss(k, q, r, group, ste=True)
            loss = objective(losses, method)
            loss.backward()
            assert r.grad is not None and torch.isfinite(r.grad).all()
            norm = torch.nn.utils.clip_grad_norm_([r], protocol["gradient_clip_norm"]).item()
            gradients.append(norm)
            optimizer.step()
            with torch.no_grad():
                r.copy_(qr_retract(r))
            if step % protocol["evaluation_interval"] == 0 or step == steps:
                true_losses = evaluate(keys, queries, r, group, batch)
                current = float(objective(true_losses, method))
                orth = orthogonality_error(r)
                assert np.isfinite(current) and orth < protocol["orthogonality_tolerance"]
                if current < best:
                    best, best_step, best_r = current, step, r.detach().clone()
                row = {"method": method, "step": step, "true_type_losses": true_losses.tolist(),
                    "true_objective": current, "best_objective": best, "best_step": best_step,
                    "gradient_norm": norm, "orthogonality_max_abs": orth}
                method_history.append(row)
                print(f"{meta['stage']}/{meta['heldout']} {method} {step}/{steps}: true={current:.7g} best={best:.7g} orth={orth:.2e}", flush=True)
        final_losses = evaluate(keys, queries, best_r, group, batch)
        assert abs(float(objective(final_losses, method))-best) < 1e-8
        assert max(gradients) > 0 and torch.isfinite(r).all()
        save_file({"rotations": best_r.cpu()}, str(out / f"{method}.safetensors"))
        results[method] = {"initial_type_losses": initial_losses.tolist(), "initial_objective": initial_value,
            "selected_type_losses": final_losses.tolist(), "selected_objective": best, "selected_step": best_step,
            "relative_calibration_improvement": 1-best/initial_value,
            "updates": steps, "checkpoint_candidates": len(method_history),
            "full_calibration_evaluations": len(method_history) + 1,
            "selected_checkpoint_verification_evaluations": 1,
            "max_gradient_norm": max(gradients), "selected_delta_from_hadamard_l2": (best_r-initial).norm().item(),
            "last_iterate_delta_from_hadamard_l2": (r.detach()-initial).norm().item(),
            "orthogonality_max_abs": orthogonality_error(best_r), "optimization_improved_true_objective": best < initial_value-1e-9}
        histories.extend(method_history)
        del optimizer, r, best_r
    assert results["average"]["initial_type_losses"] == results["worst"]["initial_type_losses"]
    assert results["average"]["updates"] == results["worst"]["updates"]
    assert results["average"]["full_calibration_evaluations"] == results["worst"]["full_calibration_evaluations"]
    summary = {"status": "complete", "stage": meta["stage"], "heldout": meta["heldout"], "types": meta["types"],
        "group_size": group, "documents": len(keys), "questions": len(meta["question_ids"]),
        "frozen_config_sha256": file_sha(frozen_path), "feature_sha256": meta["feature_sha256"],
        "batch_schedule_sha256": file_sha(out / "batch_schedule.json"),
        "shared_initialization_sha256": file_sha(out / "initial.safetensors"),
        "results": results, "test_inference": False, "validation_used_for_selection": False,
        "elapsed_seconds": time.perf_counter()-started}
    write_json(out / "history.json", histories)
    write_json(out / "summary.json", summary)
    write_json(out / "status.json", {"status": "complete"})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--pilot-evaluation")
    args = p.parse_args()
    metadata = json.loads((Path(args.features) / "selection.json").read_text(encoding="utf-8"))
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results" / f"step5_learn_{metadata['stage']}_{metadata['heldout']}_{stamp}"
    out.mkdir(exist_ok=False)
    write_json(out / "status.json", {"status": "running"})
    try:
        run(args, out)
    except Exception as exc:
        write_json(out / "status.json", {"status": "failed", "exception": repr(exc)})
        raise
    print(f"Results: {out}")
