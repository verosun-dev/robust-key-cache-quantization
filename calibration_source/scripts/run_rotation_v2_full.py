"""Freeze full-fold v2 expansion; train all folds before validation; no test access."""

import argparse
import copy
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import shutil

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from dataset_protocol import file_sha, load_fold
from run_geometry_diagnostics import read
from run_key_baselines import ROOT, write_json


PILOT = ROOT / "results/step5geo_v2_pilot_20261203_060956"
LOCKED = (
    "bits",
    "group_size",
    "rho",
    "loss_config_sha256",
    "base_config_sha256",
    "losses",
    "methods",
    "initialization",
    "iterations",
    "microbatch_documents",
    "relative_step_norms",
    "matrix_layout",
    "worst_subgradient",
    "candidate_acceptance",
    "acceptance_tolerance",
    "orthogonality_tolerance",
    "gate",
)


def validate_protocol(protocol):
    pilot = read(PILOT / "protocol.json")
    for key in LOCKED:
        assert protocol[key] == pilot[key], key
    for name in (
        "rotation_optimizer_v2.py",
        "learn_rotations.py",
        "geometric_robust.py",
        "grouped_rotation.py",
    ):
        assert file_sha(ROOT / "scripts" / name) == file_sha(
            PILOT / "sources" / name
        ), name
    assert (
        file_sha(ROOT / "configs/geometric_robust_v1.json")
        == protocol["loss_config_sha256"]
    )
    cfg = read(ROOT / "configs/key_baselines_v1.json")
    for fold, paths in protocol["folds"].items():
        for role, nd, nq in (("fit", 108, 432), ("validation", 54, 216)):
            docs = load_fold(ROOT / cfg["dataset_dir"], fold, role)
            selection = paths["selection"][role]
            assert len(docs) == len(selection["document_ids"]) == nd
            assert len(selection["question_ids"]) == nq
            assert selection["document_ids"] == [d["document_id"] for d in docs]
            assert set(selection["question_ids"]) == {
                q["id"] for d in docs for q in d["questions"]
            }
            assert all(q["type"] != fold for d in docs for q in d["questions"])
        assert set(paths["selection"]["fit"]["document_ids"]).isdisjoint(
            paths["selection"]["validation"]["document_ids"]
        )
    budget = protocol["budget_per_method_per_fold"]
    assert budget["gradient_document_visits"] == 24 * 108
    assert budget["hard_document_visits"] == 98 * 108
    assert budget["search_candidates"] == 96


def prepare():
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results" / f"step5geo_v2_full_{stamp}"
    out.mkdir(exist_ok=False)
    protected = read(PILOT / "preservation.json")
    for path, digest in read(PILOT / "artifact_checksums.json").items():
        protected[(PILOT / path).relative_to(ROOT).as_posix()] = digest
    for folder in ("configs", "scripts", "docs", "tests"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                key, digest = path.relative_to(ROOT).as_posix(), file_sha(path)
                assert key not in protected or protected[key] == digest, key
                protected[key] = digest
    for p, h in protected.items():
        assert file_sha(ROOT / p) == h, p
    protocol = copy.deepcopy(read(PILOT / "protocol.json"))
    cfg = read(ROOT / "configs/key_baselines_v1.json")
    for fold, paths in protocol["folds"].items():
        for role in ("fit", "validation"):
            docs = load_fold(ROOT / cfg["dataset_dir"], fold, role)
            paths["selection"][role] = {
                "document_ids": [d["document_id"] for d in docs],
                "question_ids": [q["id"] for d in docs for q in d["questions"]],
            }
        sources = {
            "baseline_" + name: Path(paths["baseline_evaluation"]) / name
            for name in (
                "predictions.jsonl",
                "local_errors.jsonl",
                "key_errors.jsonl",
                "prefix_fingerprints.json",
                "summary.json",
            )
        }
        sources["native_coverage"] = Path(paths["evaluation"]) / "coverage_rows.jsonl"
        paths["reference_sources"] = {
            name: {"path": str(path), "sha256": file_sha(path)}
            for name, path in sources.items()
        }
    protocol["version"] = "rotation_optimizer_v2_full_v1"
    protocol["parent_pilot_protocol_sha256"] = file_sha(PILOT / "protocol.json")
    protocol["selection_rule"] = (
        "all documents/questions allowed by this fold's frozen fit and validation roles, exact original order"
    )
    protocol["optimizer"] = protocol["optimizer"].replace(
        "small-calibration", "calibration"
    )
    protocol["budget_per_method_per_fold"]["gradient_document_visits"] = 24 * 108
    protocol["budget_per_method_per_fold"]["hard_document_visits"] = 98 * 108
    protocol["answer_evaluation"] = (
        "after all folds train, evaluate all technically valid selected matrices including any non-improving arm; pilot stability thresholds are reported, not a filter on full results"
    )
    protocol["baseline_reuse"] = (
        "reuse audited full-validation BF16/identity/H predictions and fixed local/key errors; freshly verify each native prefix K/V hash, each native suffix first greedy token and every layer's native coverage; regenerate all three learned methods identically"
    )
    protocol["new_greedy_predictions_per_fold"] = 216 * 3
    protocol["native_reference_prefills_per_fold"] = 216
    protocol["coverage"] = (
        "reuse unchanged original per-fold allowed-calibration native-Q basis, ranks and threshold; diagnostic only"
    )
    protocol["paired_uncertainty"]["note"] = (
        "exploratory, 54 documents per fold, no fold pooling or multiplicity correction"
    )
    protocol["scope"] = (
        "108 allowed calibration documents/432 questions and 54 distinct allowed validation documents/216 questions per fold; no test inference"
    )
    protocol["source_optimizer_sha256"] = file_sha(
        ROOT / "scripts/rotation_optimizer_v2.py"
    )
    protocol["feature_storage"] = (
        "unchanged frozen BF16 features cached on GPU; original microbatch order/size and arithmetic retained; initial per-type losses checked against v1 full calibration records"
    )
    validate_protocol(protocol)
    write_json(out / "preservation.json", protected)
    write_json(out / "protocol.json", protocol)
    (out / "protocol.sha256").write_text(
        file_sha(out / "protocol.json") + "\n", encoding="utf-8"
    )
    write_json(out / "status.json", {"status": "prepared"})
    sources = out / "sources"
    sources.mkdir()
    for path in (ROOT / "scripts").glob("*.py"):
        shutil.copyfile(path, sources / path.name)
    for name in ("geometric_robust_v1.json", "step5_frozen_v1.json"):
        shutil.copyfile(ROOT / "configs" / name, sources / name)
    for path in (ROOT / "tests").glob("test_rotation_v2_full.py"):
        shutil.copyfile(path, sources / path.name)
    print(out, flush=True)


def run(out, resume=False):
    protocol = read(out / "protocol.json")
    assert (
        file_sha(out / "protocol.json") == (out / "protocol.sha256").read_text().strip()
    )
    validate_protocol(protocol)
    if not resume:
        assert read(out / "status.json")["status"] == "prepared"
    torch.set_num_threads(4)
    torch.manual_seed(55957)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        write_json(out / "status.json", {"status": "training"})
        from train_rotation_v2_full import train_fold

        stability = {}
        for fold in protocol["folds"]:
            trained = out / fold / "training/summary.json"
            if resume and trained.exists():
                summary = read(trained)
                assert summary["protocol_sha256"] == file_sha(out / "protocol.json")
                stability[fold] = summary["stable_loss_gate"]
            else:
                stability[fold] = train_fold(out, fold, protocol)
        write_json(out / "training_gate.json", stability)
        write_json(
            out / "status.json", {"status": "evaluating", "stability": stability}
        )
        from evaluate_rotation_v2_full import evaluate_fold

        for fold in protocol["folds"]:
            evaluate_fold(out, fold, protocol, resume=resume)
        for p, h in read(out / "preservation.json").items():
            assert file_sha(ROOT / p) == h, p
        write_json(
            out / "status.json",
            {"status": "complete", "stability": stability, "test_inference": False},
        )
        print(f"Completed: {out}", flush=True)
    except Exception as exc:
        write_json(out / "status.json", {"status": "failed", "exception": repr(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    prepare() if args.prepare else run(args.run.resolve(), args.resume)
