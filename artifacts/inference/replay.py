"""Validate or replay the frozen Step 6 checkpoint evaluation from this bundle."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                           prefix=".replay-", suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            json.dump(value, temp, indent=2, ensure_ascii=False)
            temp.write("\n")
        except Exception:
            temp.close()
            temp_path.unlink()
            raise
    temp_path.replace(path)


def verify_ref(reference):
    path = (HERE / reference["path"]).resolve()
    if not path.is_relative_to(HERE) or sha256(path) != reference["sha256"]:
        raise ValueError(f"Bundled file failed checksum validation: {reference['path']}")
    return path


def configure_environment():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def verify_bundle(check_engine=False):
    replay_plan = HERE / "plan.json"
    frozen_hash = (HERE / "plan.sha256").read_text(encoding="utf-8").strip()
    if sha256(replay_plan) != frozen_hash:
        raise ValueError("Replay plan checksum mismatch")
    plan = read_json(replay_plan)
    for reference in plan["code"].values():
        verify_ref(reference)
    for reference in plan["sources"].values():
        verify_ref(reference)

    from dataset_protocol import load_fold, verify_frozen

    dataset = HERE / plan["dataset_dir"]
    manifest = verify_frozen(dataset)
    if manifest["model_revision"] != plan["model_revision"]:
        raise ValueError("Model revision differs from the frozen dataset")
    artifact_paths = set()
    fold_counts = {}
    for fold, definition in plan["folds"].items():
        for reference in definition["artifacts"].values():
            artifact_paths.add(verify_ref(reference))
        role_counts = {}
        for role in ("test_seen", "test_unseen"):
            documents = load_fold(dataset, fold, role, allow_test=True)
            question_ids = {q["id"] for d in documents for q in d["questions"]}
            selection = definition["roles"][role]
            expected_size = 216 if role == "test_unseen" else 432
            if (
                len(documents) != 108 or len(question_ids) != expected_size
                or [d["document_id"] for d in documents] != selection["document_ids"]
                or question_ids != set(selection["question_ids"])
                or any((q["type"] == fold) != (role == "test_unseen")
                       for d in documents for q in d["questions"])
            ):
                raise ValueError(f"Frozen test membership mismatch: {fold}/{role}")
            role_counts[role] = len(question_ids)
        fold_counts[fold] = role_counts
    audit = {
        "status": "verified", "original_plan_sha256": plan["original_plan_sha256"],
        "portable_plan_sha256": frozen_hash, "physical_checkpoint_files": len(artifact_paths),
        "per_fold_question_counts": fold_counts, "engine_imported": check_engine,
        "model_loaded": False, "model_inference": False,
    }
    if check_engine:
        configure_environment()
        from step6_engine import test_documents, variant_names

        docs = test_documents(plan)
        generation_count = sum(len(d["questions"]) for d in docs) * len(variant_names(plan))
        if generation_count != plan["inference"]["physical_generations_if_fixed_baselines_shared"]:
            raise ValueError("Engine schedule differs from the frozen plan")
        audit.update(documents=len(docs), physical_generations_scheduled=generation_count)
    return plan, audit


def verify_model(model_dir, plan):
    manifest = read_json(verify_ref(plan["sources"]["model_manifest"]))
    if manifest["revision"] != plan["model_revision"]:
        raise ValueError("Inconsistent model revision in the bundle")
    for spec in manifest["weight_files"]:
        path = model_dir / spec["file"]
        if path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
            raise ValueError(f"Pinned model weight shard failed verification: {path.name}")
    for name, expected in plan["model_config_sha256"].items():
        if sha256(model_dir / name) != expected:
            raise ValueError(f"Pinned model or tokenizer metadata failed verification: {name}")


def execution_environment(plan):
    import torch

    packages = {name: version(name) for name in plan["execution_versions"]}
    if packages["transformers"] != plan["execution_versions"]["transformers"]:
        raise RuntimeError("Install Transformers 4.57.6 to match the eager attention adapter")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with native BF16 support is required")
    return {"packages": packages, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}


def replay(model_dir, out, resume):
    configure_environment()
    plan, _ = verify_bundle(check_engine=True)
    verify_model(model_dir, plan)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from dataset_protocol import digest, score_answer
    from step6_engine import check_record, evaluate_document, load_matrices, test_documents, variant_names

    environments = execution_environment(plan)
    execution = {"original_plan_sha256": plan["original_plan_sha256"],
                 "portable_plan_sha256": sha256(HERE / "plan.json"),
                 "runner_sha256": sha256(Path(__file__)), "observed_environment": environments,
                 "fit_rotations": False, "model_revision": plan["model_revision"]}
    binding = digest(execution)
    records_dir = out / "documents"
    if resume:
        if read_json(out / "execution.json") != execution or not records_dir.is_dir():
            raise ValueError("Output does not belong to the same frozen replay and environment")
    else:
        out.mkdir(parents=True, exist_ok=False)
        records_dir.mkdir()
        write_json(out / "execution.json", execution)
    names = variant_names(plan)
    docs = test_documents(plan)
    counts = {f: {role: Counter() for role in ("test_seen", "test_unseen")} for f in plan["folds"]}
    if any(not (records_dir / f"{doc['document_id']}.json").exists() for doc in docs):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        set_seed(559)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="eager",
        ).eval()
        model.requires_grad_(False)
        for definition in plan["folds"].values():
            for reference in definition["artifacts"].values():
                reference["path"] = str(HERE / reference["path"])
        variants, coverage = load_matrices(plan)
        system = read_json(verify_ref(plan["sources"]["dataset_config"]))["system_prompt"]
    for number, doc in enumerate(docs, 1):
        path = records_dir / f"{doc['document_id']}.json"
        if path.exists():
            record = read_json(path)
            check_record(record, doc, names, list(plan["folds"]), binding)
        else:
            record = evaluate_document(model, tokenizer, doc, system, variants, coverage, binding)
            write_json(path, record)
        for pred in record["predictions"]:
            if pred["correct"] != score_answer(pred["prediction"], pred["gold_answers"]):
                raise ValueError(f"Exact-match label disagrees with the saved response: {pred['id']}")
            physical = pred["mode"]
            for fold in plan["folds"]:
                if "/" in physical and not physical.startswith(fold + "/"):
                    continue
                role = "test_unseen" if pred["type"] == fold else "test_seen"
                counts[fold][role][physical.rsplit("/", 1)[-1]] += int(pred["correct"])
        print(f"{number:3d}/{len(docs)} documents recorded", flush=True)
    write_json(out / "correct_counts.json", counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify", help="Verify data, splits, code and frozen checkpoints")
    check.add_argument("--check-engine", action="store_true", help="Import the original engine without a model")
    check.add_argument("--model-dir", type=Path, help="Also verify the local model snapshot without loading it")
    run = sub.add_parser("run", help="Re-evaluate the frozen checkpoints on a CUDA GPU")
    run.add_argument("--model-dir", type=Path, required=True, help="Local pinned Hugging Face snapshot")
    run.add_argument("--output", type=Path, required=True, help="New output directory, or an existing replay to resume")
    run.add_argument("--resume", action="store_true", help="Continue a replay with a matching environment")
    args = parser.parse_args()
    if args.command == "verify":
        plan, audit = verify_bundle(args.check_engine)
        if args.model_dir is not None:
            verify_model(args.model_dir.resolve(), plan)
            audit["local_model_snapshot_hashes_verified"] = True
        print(json.dumps(audit, indent=2))
    else:
        out = args.output.resolve()
        if out.is_relative_to(HERE):
            parser.error("Choose an output directory outside the inference bundle")
        replay(args.model_dir.resolve(), out, args.resume)


if __name__ == "__main__":
    main()
