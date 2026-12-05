"""Inference only; frozen primitives, document checkpoints and explicit provenance."""

import io
import json

import torch
from safetensors.torch import load_file

from attention_geometry import error_metrics
from dataset_protocol import digest, file_sha, load_fold, score_answer
from evaluate_geometric import Replay
from grouped_rotation import cache_key, orthogonality_error, rotation_adapter
from key_quantization import clone_prefix_to_device, continue_greedy, prefix_unchanged
from run_key_baselines import ROOT, encode_document, tensor_sha


LEARNED = ("average", "worst", "geometry")
FIXED = ("bf16", "identity", "hadamard")


def variant_names(plan):
    return [*FIXED, *[f"{f}/{m}" for f in plan["folds"] for m in LEARNED]]


def load_matrices(plan):
    variants = [("bf16", None, None), ("identity", None, 32)]
    coverage = {}
    first = next(iter(plan["folds"].values()))
    source = first["artifacts"]["hadamard"]
    assert file_sha(source["path"]) == source["sha256"]
    h = load_file(source["path"], device="cuda:0")["rotations"]
    assert h.is_contiguous() and orthogonality_error(h) < 1e-5
    variants.append(("hadamard", h, 32))
    for fold, definition in plan["folds"].items():
        for method in LEARNED:
            source = definition["artifacts"][method]
            assert file_sha(source["path"]) == source["sha256"]
            r = load_file(source["path"], device="cuda:0")["rotations"]
            assert r.is_contiguous() and orthogonality_error(r) < 1e-5
            variants.append((f"{fold}/{method}", r, 32))
        source = definition["artifacts"]["coverage_basis"]
        assert file_sha(source["path"]) == source["sha256"]
        coverage[fold] = load_file(source["path"], device="cuda:0")
    return variants, coverage


def test_documents(plan):
    """Load test only through explicit frozen roles after authorized execution."""
    merged = {}
    for fold, definition in plan["folds"].items():
        for role in ("test_unseen", "test_seen"):
            docs = load_fold(ROOT / plan["dataset_dir"], fold, role, allow_test=True)
            selection = definition["roles"][role]
            assert [d["document_id"] for d in docs] == selection["document_ids"]
            assert {q["id"] for d in docs for q in d["questions"]} == set(
                selection["question_ids"]
            )
            for doc in docs:
                assert doc["split"] == "test"
                entry = merged.setdefault(doc["document_id"], {**doc, "questions": {}})
                assert (
                    entry["shared_prompt_prefix_sha256"]
                    == doc["shared_prompt_prefix_sha256"]
                )
                for q in doc["questions"]:
                    assert (q["type"] == fold) == (role == "test_unseen")
                    if q["id"] in entry["questions"]:
                        assert entry["questions"][q["id"]] == q
                    entry["questions"][q["id"]] = q
    docs = [
        {**d, "questions": sorted(d["questions"].values(), key=lambda q: q["id"])}
        for d in merged.values()
    ]
    docs.sort(key=lambda d: d["document_id"])
    assert len(docs) == 108 and all(len(d["questions"]) == 6 for d in docs)
    return docs


class PrefillObservers:
    def __init__(self, observers):
        self.observers = observers

    def __call__(self, *args):
        for observer in self.observers:
            observer(*args)


def check_record(record, doc, names, folds, binding):
    assert record["binding"] == binding
    assert record["document_id"] == doc["document_id"]
    assert record["document_split"] == doc["split"]
    assert record["prompt_prefix_sha256"] == doc["shared_prompt_prefix_sha256"]
    qmap = {q["id"]: q for q in doc["questions"]}
    predictions = record["predictions"]
    assert len(predictions) == len(qmap) * len(names)
    assert {(r["id"], r["mode"]) for r in predictions} == {
        (q, m) for q in qmap for m in names
    }
    for r in predictions:
        q = qmap[r["id"]]
        assert r["document_id"] == doc["document_id"] and r["type"] == q["type"]
        assert r["split"] == doc["split"] and r["prompt_sha256"] == q["prompt_sha256"]
        assert r["gold_answers"] == q["answers"]
        assert r["prefix_layers_unchanged"] == 36
        assert 1 <= len(r["generated_ids"]) <= 32
    quantized = [m for m in names if m != "bf16"]
    assert len(record["local_errors"]) == len(qmap) * len(quantized) * 36
    assert {(r["id"], r["mode"], r["layer"]) for r in record["local_errors"]} == {
        (q, m, layer) for q in qmap for m in quantized for layer in range(36)
    }
    assert len(record["key_errors"]) == len(quantized) * 36
    assert {(r["mode"], r["layer"]) for r in record["key_errors"]} == {
        (m, layer) for m in quantized for layer in range(36)
    }
    assert len(record["coverage"]) == len(qmap) * len(folds) * 36
    assert {(r["fold"], r["id"], r["layer"]) for r in record["coverage"]} == {
        (f, q, layer) for f in folds for q in qmap for layer in range(36)
    }
    assert all(0 <= r["coverage"] <= 1 for r in record["coverage"])
    assert all(
        len(record["native_prefix_fingerprint"][kind]) == 36
        for kind in ("keys", "values")
    )


@torch.inference_mode()
def evaluate_document(model, tokenizer, doc, system, variants, coverage, binding):
    examples = encode_document(tokenizer, system, doc)
    n = doc["shared_prompt_prefix_tokens"]
    ids = torch.tensor([examples[0]["ids"][:n]], device="cuda:0")
    assert all(len(e["ids"]) <= 2048 for e in examples)
    native = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=True,
        logits_to_keep=1,
    )
    canonical = tuple(
        (k.cpu(), v.cpu()) for k, v in native.past_key_values.to_legacy_cache()
    )
    del native
    fingerprint = {
        "keys": [tensor_sha(k) for k, v in canonical],
        "values": [tensor_sha(v) for k, v in canonical],
    }
    prefixes = {
        "bf16": canonical,
        **{name: [] for name, _, _ in variants if name != "bf16"},
    }
    key_rows = []
    for layer, (k_cpu, v_cpu) in enumerate(canonical):
        k = k_cpu.to("cuda:0")
        for name, r, group in variants:
            if name == "bf16":
                continue
            transformed = cache_key(k, None if r is None else r[layer], group)
            prefixes[name].append((transformed.cpu(), v_cpu))
            back = transformed if r is None else transformed.float() @ r[layer][None]
            key_rows.append(
                {
                    "document_id": doc["document_id"],
                    "mode": name,
                    "layer": layer,
                    "key_relative_l2": error_metrics(k, back)["relative_l2"],
                }
            )
    predictions, cov_rows = [], []
    local_stream = io.StringIO()
    for example in examples:
        q = example["question"]
        suffix = torch.tensor([example["ids"][n:]], device="cuda:0")
        # Same Replay class and arithmetic as full-v2. One shared native prefill.
        observer = Replay(example, n, variants, local_stream)
        observers = [observer]
        cov_streams = {}
        for fold, state in coverage.items():
            stream = io.StringIO()
            # Empty variants retain original native coverage sampling and mean.
            cov_observer = Replay(example, n, [], io.StringIO())
            cov_observer.coverage_basis = state["basis"]
            cov_observer.coverage_ranks = state["ranks"]
            cov_observer.coverage_stream = stream
            observers.append(cov_observer)
            cov_streams[fold] = stream
        for name, r, group in variants:
            cache = clone_prefix_to_device(prefixes[name], "cuda:0")
            before = cache.to_legacy_cache()
            with rotation_adapter(
                model, r, group, PrefillObservers(observers) if name == "bf16" else None
            ) as adapter:
                generated, _, stopped = continue_greedy(
                    model,
                    suffix,
                    cache,
                    32,
                    model.generation_config.eos_token_id,
                    after_prefill=(lambda: setattr(adapter, "observer", None))
                    if name == "bf16"
                    else None,
                )
            assert all(prefix_unchanged(cache, before, n))
            prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()
            predictions.append(
                {
                    "id": q["id"],
                    "document_id": doc["document_id"],
                    "type": q["type"],
                    "split": doc["split"],
                    "mode": name,
                    "prediction": prediction,
                    "gold_answers": q["answers"],
                    "generated_ids": generated,
                    "correct": score_answer(prediction, q["answers"]),
                    "eos_reached": stopped,
                    "prefix_layers_unchanged": 36,
                    "prompt_sha256": q["prompt_sha256"],
                    "source": "fresh_step6_inference",
                }
            )
            del cache, before
        for fold, stream in cov_streams.items():
            cov_rows.extend(
                {"fold": fold, **json.loads(line)}
                for line in stream.getvalue().splitlines()
            )
    record = {
        "binding": binding,
        "document_id": doc["document_id"],
        "document_split": doc["split"],
        "prompt_prefix_sha256": doc["shared_prompt_prefix_sha256"],
        "native_prefix_fingerprint": fingerprint,
        "predictions": predictions,
        "key_errors": key_rows,
        "local_errors": [
            json.loads(line) for line in local_stream.getvalue().splitlines()
        ],
        "coverage": cov_rows,
    }
    check_record(record, doc, [v[0] for v in variants], list(coverage), binding)
    return record


def execution_binding(plan_path, execution_path):
    return digest(
        {
            "plan_sha256": file_sha(plan_path),
            "execution_sha256": file_sha(execution_path),
        }
    )
