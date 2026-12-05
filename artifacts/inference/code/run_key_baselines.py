"""Fixed Key-only quantization baselines on development or allowed validation IDs."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ROOT = Path(__file__).resolve().parents[1]

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from attention_geometry import attention_replay, error_metrics
from dataset_protocol import digest, file_sha, load_fold, messages_for, score_answer, verify_frozen
from key_quantization import (MODES, adapter_for, clone_prefix_to_device, continue_greedy,
                              fixed_hadamard, mode_settings, prefix_unchanged, transform_key)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def select_data(cfg, split):
    if split == "development":
        return json.loads((ROOT / cfg["development_examples"]).read_text(encoding="utf-8")), {}
    folds, selected = {}, {}
    for heldout in ("factual", "numerical", "distractor"):
        docs = load_fold(ROOT / cfg["dataset_dir"], heldout, "validation")
        folds[heldout] = sorted(q["id"] for d in docs for q in d["questions"])
        for doc in docs:
            existing = selected.setdefault(doc["document_id"], {**doc, "questions": {}})
            existing["questions"].update({q["id"]: q for q in doc["questions"]})
    docs = [{**doc, "questions": sorted(doc["questions"].values(), key=lambda q: q["id"])} for doc in selected.values()]
    return sorted(docs, key=lambda d: d["document_id"]), folds


def encode_document(tokenizer, system_prompt, doc):
    examples = []
    prefix_length = doc["shared_prompt_prefix_tokens"]
    for q in doc["questions"]:
        prompt = tokenizer.apply_chat_template(messages_for(system_prompt, doc["context"], q["question"]),
                                               tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        assert digest(prompt) == q["prompt_sha256"] and len(encoded.input_ids) == q["input_token_count"]
        cstart = prompt.index(doc["context"])
        qstart = prompt.index(q["question"], cstart + len(doc["context"]))
        positions = [i for i, (a, b) in enumerate(encoded.offset_mapping)
                     if b > qstart and a < qstart + len(q["question"]) and i >= prefix_length]
        assert positions
        prefix = encoded.input_ids[:prefix_length]
        assert digest(prefix) == doc["shared_prompt_prefix_sha256"]
        examples.append({"question": q, "ids": encoded.input_ids, "positions": positions})
    assert all(e["ids"][:prefix_length] == examples[0]["ids"][:prefix_length] for e in examples)
    return examples


class LocalComparison:
    """Fixed native Q/K/V replay: distinguish local error from end-to-end propagation."""
    def __init__(self, example, prefix_length, h, count, stream):
        self.example, self.prefix_length, self.h = example, prefix_length, h
        self.count, self.stream = count, stream
        self.frames = 0

    def __call__(self, module, q, k, v, mask, output, old_length):
        assert old_length == self.prefix_length
        positions = self.example["positions"]
        select = torch.linspace(0, len(positions) - 1, min(self.count, len(positions))).round().long().tolist()
        absolute = torch.tensor([positions[i] for i in select], device=q.device)
        indices = absolute - old_length
        q0 = q[:, :, indices]
        valid = torch.arange(k.shape[2], device=q.device)[None, :] <= absolute[:, None]
        assert torch.equal(mask[0, 0, indices, :k.shape[2]] == 0, valid)
        base = attention_replay(q0.float(), k.float(), v.float(), absolute)
        qh = (q0.float() @ self.h.T).to(q.dtype)
        kh = transform_key(k, True, None, self.h)
        had_reference = attention_replay(qh.float(), kh.float(), v.float(), absolute)
        for mode in MODES[1:]:
            had, bits = mode_settings(mode)
            qm = qh if had else q0
            km = transform_key(k, had, bits, self.h)
            candidate = had_reference if mode == "hadamard_bf16" else attention_replay(qm.float(), km.float(), v.float(), absolute)
            own_reference = had_reference if had else base
            row = {"id": self.example["question"]["id"], "mode": mode, "layer": module.layer_idx,
                   "query_positions": absolute.tolist(), "key_tokens": k.shape[2],
                   "score_error": error_metrics(base[0], candidate[0], valid),
                   "probability_error": error_metrics(base[1], candidate[1]),
                   "output_error": error_metrics(base[2], candidate[2]),
                   "quantization_only_score_error": error_metrics(own_reference[0], candidate[0], valid),
                   "quantization_only_output_error": error_metrics(own_reference[2], candidate[2]),
                   "mean_attention_total_variation": (0.5 * (base[1] - candidate[1]).abs().sum(-1)).mean().item()}
            self.stream.write(json.dumps(row) + "\n")
            self.frames += 1


def run(cfg, split, out, preflight):
    started = time.perf_counter()
    assert version("transformers") == "4.57.6"
    assert cfg["modes"] == list(MODES)
    assert json.loads((ROOT / "models/manifest.json").read_text())["revision"] == cfg["revision"]
    verify_frozen(ROOT / cfg["dataset_dir"])
    assert file_sha(ROOT / cfg["dataset_dir"] / "manifest.json") == cfg["dataset_manifest_sha256"]
    if split == "validation":
        if preflight is None:
            raise ValueError("Validation requires a completed development preflight from this protocol")
        previous = json.loads((preflight / "run_summary.json").read_text())
        assert previous["status"] == "complete" and previous["split"] == "development"
        assert json.loads((preflight / "config.json").read_text()) == cfg
        for name in ("run_key_baselines.py", "key_quantization.py", "attention_geometry.py", "dataset_protocol.py"):
            assert file_sha(preflight / "sources" / name) == file_sha(ROOT / "scripts" / name)
    docs, folds = select_data(cfg, split)
    expected_questions = 27 if split == "development" else 324
    assert len(docs) == (9 if split == "development" else 54)
    assert sum(len(d["questions"]) for d in docs) == expected_questions
    assert all(d["split"] == split for d in docs)
    write_json(out / "selection.json", {"split": split, "question_ids": sorted(q["id"] for d in docs for q in d["questions"]),
        "document_ids": [d["document_id"] for d in docs], "fold_validation_ids": folds,
        "preflight_run": str(preflight) if preflight else None})
    (out / "sources").mkdir()
    for name in ("run_key_baselines.py", "key_quantization.py", "attention_geometry.py", "dataset_protocol.py"):
        shutil.copyfile(ROOT / "scripts" / name, out / "sources" / name)
    write_json(out / "environment.json", {"torch": torch.__version__, "transformers": version("transformers"),
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "safetensors": version("safetensors"),
        "tf32": False, "deterministic_algorithms": True, "no_test_inference": True})
    set_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model_dir"], local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model_dir"], local_files_only=True,
        trust_remote_code=False, dtype=torch.bfloat16, device_map={"": cfg["device"]}, attn_implementation="eager").eval()
    model.requires_grad_(False)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert model.config.num_hidden_layers == 36 and model.config.num_key_value_heads == 2
    h, rotations = fixed_hadamard(model, cfg["device"])
    save_file({"hadamard": h.cpu()}, str(out / "hadamard.safetensors"))
    data_cfg = json.loads((ROOT / cfg["dataset_dir"] / "dataset_config.json").read_text(encoding="utf-8"))
    all_predictions, prefix_records, native_controls = [], [], []
    frame_count = cache_checks = 0
    torch.cuda.reset_peak_memory_stats()
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as pred_stream, \
         (out / "local_errors.jsonl").open("w", encoding="utf-8") as metric_stream, \
         (out / "key_errors.jsonl").open("w", encoding="utf-8") as key_stream, torch.inference_mode():
        for doc_index, doc in enumerate(docs):
            examples = encode_document(tokenizer, data_cfg["system_prompt"], doc)
            n = doc["shared_prompt_prefix_tokens"]
            ids = torch.tensor([examples[0]["ids"][:n]], device=cfg["device"])
            # One canonical BF16 context computation shared across questions AND methods.
            context = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1)
            canonical = tuple((k.cpu(), v.cpu()) for k, v in context.past_key_values.to_legacy_cache())
            del context, ids
            prefixes = {mode: [] for mode in MODES}
            for layer, (key, value) in enumerate(canonical):
                k = key.to(cfg["device"])
                for mode in MODES:
                    had, bits = mode_settings(mode)
                    transformed = transform_key(k, had, bits, h)
                    prefixes[mode].append((transformed.cpu(), value))
                    if mode != "bf16":
                        unrotated = transformed.float() @ h if had else transformed.float()
                        reference_basis = transform_key(k, had, None, h)
                        key_stream.write(json.dumps({"document_id": doc["document_id"], "mode": mode, "layer": layer,
                            "prefix_tokens": n, "key_error_original_basis": error_metrics(k, unrotated),
                            "quantization_only_key_error": error_metrics(reference_basis, transformed)}) + "\n")
            for mode, prefix in prefixes.items():
                key_fingerprint = digest([tensor_sha(k) for k, _ in prefix])
                value_fingerprint = digest([tensor_sha(v) for _, v in prefix])
                prefix_records.append({"document_id": doc["document_id"], "mode": mode, "prefix_tokens": n,
                    "input_ids_sha256": doc["shared_prompt_prefix_sha256"], "key_sha256": key_fingerprint,
                    "value_sha256": value_fingerprint})
            assert len({r["value_sha256"] for r in prefix_records if r["document_id"] == doc["document_id"]}) == 1
            for example in examples:
                question = example["question"]
                assert len(example["ids"]) <= cfg["max_input_tokens"]
                suffix = torch.tensor([example["ids"][n:]], device=cfg["device"])
                native_ids = native_logits = None
                for mode in MODES:
                    cache = clone_prefix_to_device(prefixes[mode], cfg["device"])
                    initial = cache.to_legacy_cache()
                    comparison = LocalComparison(example, n, h, cfg["local_query_rows"], metric_stream) if mode == "bf16" else None
                    with adapter_for(model, mode, rotations, comparison) as adapter:
                        generated, logits, stopped = continue_greedy(model, suffix, cache, cfg["max_new_tokens"],
                            model.generation_config.eos_token_id, after_prefill=lambda: setattr(adapter, "observer", None))
                    checks = prefix_unchanged(cache, initial, n)
                    assert len(checks) == 36 and all(checks)
                    cache_checks += len(checks)
                    if mode == "bf16":
                        native_ids, native_logits = generated, logits
                        frame_count += comparison.frames
                        # One actual-model native check per development document.
                        if split == "development" and example is examples[0]:
                            native_cache = clone_prefix_to_device(prefixes[mode], cfg["device"])
                            reference_ids, reference_logits, _ = continue_greedy(model, suffix, native_cache,
                                cfg["max_new_tokens"], model.generation_config.eos_token_id)
                            equal = torch.equal(reference_logits, logits) and reference_ids == generated
                            native_controls.append({"document_id": doc["document_id"], "bitwise_logits_and_tokens": equal})
                            assert equal
                            del native_cache
                    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
                    row = {"id": question["id"], "document_id": doc["document_id"], "split": split,
                        "type": question["type"], "domain": doc["domain"], "length_band": doc["length_band"],
                        "target_position_band": doc["target_position_band"], "mode": mode,
                        "prediction": answer, "gold_answers": question["answers"],
                        "correct": score_answer(answer, question["answers"]), "generated_ids": generated,
                        "tokens_equal_bf16": generated == native_ids, "eos_reached": stopped,
                        "input_tokens": len(example["ids"]), "prefix_tokens": n,
                        "prompt_sha256": question["prompt_sha256"], "first_logits_error": error_metrics(native_logits, logits),
                        "prefix_layers_unchanged": len(checks)}
                    all_predictions.append(row)
                    pred_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    del cache, initial
                pred_stream.flush()
                metric_stream.flush()
            key_stream.flush()
            counts = {mode: sum(r["correct"] for r in all_predictions if r["mode"] == mode) for mode in MODES}
            completed = len(all_predictions) // len(MODES)
            print(f"[{doc_index + 1}/{len(docs)} documents; {completed}/{expected_questions} questions] correct={counts} elapsed={time.perf_counter()-started:.1f}s", flush=True)
            del prefixes, canonical
    assert frame_count == expected_questions * 36 * 5
    assert cache_checks == expected_questions * 36 * 6
    assert len(all_predictions) == expected_questions * 6
    verify_frozen(ROOT / cfg["dataset_dir"])
    write_json(out / "prefix_fingerprints.json", prefix_records)
    write_json(out / "native_controls.json", native_controls)
    summary = {"status": "complete", "split": split, "documents": len(docs), "questions": expected_questions,
        "predictions": len(all_predictions), "local_frames": frame_count, "cache_layer_checks_passed": cache_checks,
        "correct": {mode: sum(r["correct"] for r in all_predictions if r["mode"] == mode) for mode in MODES},
        "truncated_generations": sum(not r["eos_reached"] for r in all_predictions),
        "native_controls": len(native_controls), "elapsed_seconds": time.perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "fake_quantization": True, "calibration_used": False, "test_inference": False}
    write_json(out / "run_summary.json", summary)
    write_json(out / "status.json", {"status": "complete"})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/key_baselines_v1.json")
    parser.add_argument("--split", choices=("development", "validation"), default="development")
    parser.add_argument("--preflight", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    output = ROOT / "results" / f"step4_{args.split}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", cfg)
    write_json(output / "status.json", {"status": "running"})
    try:
        run(cfg, args.split, output, args.preflight.resolve() if args.preflight else None)
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "exception": repr(exc)})
        raise
    print(f"Results: {output}")
