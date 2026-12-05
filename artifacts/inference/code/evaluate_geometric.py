"""Isolated grouped/learned rotation evaluation, with fold-aware inputs."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from attention_geometry import attention_replay, error_metrics, rotate_qk
from dataset_protocol import file_sha, load_fold, score_answer, verify_frozen
from geometric_robust import layer_coverage
from grouped_rotation import (
    cache_key,
    hadamard_rotations,
    orthogonality_error,
    rotation_adapter,
    storage_accounting,
)
from key_quantization import clone_prefix_to_device, continue_greedy, prefix_unchanged
from run_key_baselines import ROOT, encode_document, tensor_sha, write_json


def pilot_documents(cfg, part, heldout="numerical"):
    docs = json.loads((ROOT / cfg["development_examples"]).read_text(encoding="utf-8"))
    # Fixed domain/length-balanced fit partition, before seeing any learned result.
    fit = {
        "v1_development_projects_short_early_00",
        "v1_development_shipments_medium_late_00",
        "v1_development_stations_long_middle_00",
    }
    selected = [d for d in docs if (d["document_id"] in fit) == (part == "fit")]
    return [
        {**d, "questions": [q for q in d["questions"] if q["type"] != heldout]}
        for d in selected
    ]


class Replay:
    def __init__(self, example, n, variants, stream):
        self.example, self.n, self.variants, self.stream = example, n, variants, stream
        self.rows = []

    def __call__(self, module, q, k, v, mask, output, old_length):
        assert old_length == self.n
        positions = self.example["positions"]
        sub = (
            torch.linspace(0, len(positions) - 1, min(4, len(positions)))
            .round()
            .long()
            .tolist()
        )
        pos = torch.tensor([positions[i] for i in sub], device=q.device)
        qs = q[:, :, pos - self.n]
        if hasattr(self, "coverage_basis"):
            value = layer_coverage(
                qs,
                self.coverage_basis[module.layer_idx],
                self.coverage_ranks[module.layer_idx],
            )
            self.coverage_stream.write(
                json.dumps(
                    {
                        "id": self.example["question"]["id"],
                        "layer": module.layer_idx,
                        "coverage": value,
                    }
                )
                + "\n"
            )
        base = attention_replay(qs.float(), k.float(), v.float(), pos)
        for name, r, group in self.variants:
            if name == "bf16":
                continue
            if r is None:
                qr = qs
            else:
                qr, _ = rotate_qk(qs.float(), k.float(), r[module.layer_idx])
                qr = qr.to(q.dtype)
            kr = cache_key(k, None if r is None else r[module.layer_idx], group)
            candidate = attention_replay(qr.float(), kr.float(), v.float(), pos)
            row = {
                "id": self.example["question"]["id"],
                "mode": name,
                "layer": module.layer_idx,
                "score_relative_l2": error_metrics(base[0], candidate[0], base[3])[
                    "relative_l2"
                ],
                "output_relative_l2": error_metrics(base[2], candidate[2])[
                    "relative_l2"
                ],
                "mean_attention_tv": (0.5 * (base[1] - candidate[1]).abs().sum(-1))
                .mean()
                .item(),
            }
            self.rows.append(row)
            self.stream.write(json.dumps(row) + "\n")


def run(args, out):
    cfg = json.loads(
        (ROOT / "configs/key_baselines_v1.json").read_text(encoding="utf-8")
    )
    verify_frozen(ROOT / cfg["dataset_dir"])
    assert (
        file_sha(ROOT / cfg["dataset_dir"] / "manifest.json")
        == cfg["dataset_manifest_sha256"]
    )
    assert (
        json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))[
            "revision"
        ]
        == cfg["revision"]
    )
    if args.kind == "group_check":
        docs = json.loads(
            (ROOT / cfg["development_examples"]).read_text(encoding="utf-8")
        )
    elif args.kind == "pilot":
        docs = pilot_documents(cfg, "validation", args.heldout)
    else:
        docs = load_fold(ROOT / cfg["dataset_dir"], args.heldout, "validation")
    if args.kind != "group_check":
        assert all(q["type"] != args.heldout for d in docs for q in d["questions"])
    selection = {
        "kind": args.kind,
        "heldout": args.heldout if args.kind != "group_check" else None,
        "document_ids": [d["document_id"] for d in docs],
        "question_ids": [q["id"] for d in docs for q in d["questions"]],
        "test_inference": False,
    }
    write_json(out / "selection.json", selection)
    write_json(out / "config.json", {**cfg, "new_arguments": vars(args)})
    sources = out / "sources"
    sources.mkdir()
    for name in (
        "geometric_robust.py",
        "grouped_rotation.py",
        "evaluate_geometric.py",
        "attention_geometry.py",
        "key_quantization.py",
        "run_key_baselines.py",
        "dataset_protocol.py",
    ):
        shutil.copyfile(ROOT / "scripts" / name, sources / name)
    set_seed(559)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / cfg["model_dir"], local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        ROOT / cfg["model_dir"],
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    model.requires_grad_(False)
    h = hadamard_rotations("cuda:0")
    variants = [("bf16", None, None)]
    if args.kind == "group_check":
        variants += [("hadamard_bf16", h, None)]
        for g in (32, 64, 128):
            variants += [(f"identity_g{g}", None, g), (f"hadamard_g{g}", h, g)]
    else:
        training = Path(args.training).resolve()
        trained = json.loads((training / "summary.json").read_text(encoding="utf-8"))
        assert (
            trained["heldout"] == args.heldout and trained["group_size"] == args.group
        )
        assert trained["stage"] == ("pilot" if args.kind == "pilot" else "formal")
        variants += [("hadamard", h, args.group)]
        for name in ("geometry",):
            r = load_file(str(training / f"{name}.safetensors"), device="cuda:0")[
                "rotations"
            ]
            assert orthogonality_error(r) < 1e-5
            variants.append((name, r, args.group))
        write_json(
            out / "training_link.json",
            {
                "path": str(training),
                "summary_sha256": file_sha(training / "summary.json"),
                "matrix_sha256": {
                    name: file_sha(training / f"{name}.safetensors")
                    for name in ("geometry",)
                },
            },
        )
    save_file({"hadamard": h.cpu()}, str(out / "fixed_hadamard.safetensors"))
    system = json.loads(
        (ROOT / cfg["dataset_dir"] / "dataset_config.json").read_text(encoding="utf-8")
    )["system_prompt"]
    coverage = load_file(str(training / "coverage.safetensors"), device="cuda:0")
    coverage_stream = (out / "coverage_rows.jsonl").open("w", encoding="utf-8")
    predictions, local, keys, fingerprints = [], [], [], []
    started = time.perf_counter()
    with (
        torch.inference_mode(),
        (out / "predictions.jsonl").open("w", encoding="utf-8") as ps,
        (out / "local_errors.jsonl").open("w", encoding="utf-8") as ls,
        (out / "key_errors.jsonl").open("w", encoding="utf-8") as ks,
    ):
        for index, doc in enumerate(docs):
            examples = encode_document(tokenizer, system, doc)
            n = doc["shared_prompt_prefix_tokens"]
            ids = torch.tensor([examples[0]["ids"][:n]], device="cuda:0")
            context = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=True,
                logits_to_keep=1,
            )
            canonical = tuple(
                (k.cpu(), v.cpu()) for k, v in context.past_key_values.to_legacy_cache()
            )
            del context
            prefixes = {name: [] for name, _, _ in variants}
            for layer, (k_cpu, v_cpu) in enumerate(canonical):
                k = k_cpu.to("cuda:0")
                for name, r, group in variants:
                    kr = cache_key(k, None if r is None else r[layer], group)
                    prefixes[name].append((kr.cpu(), v_cpu))
                    if name != "bf16":
                        restored = (
                            kr.float() if r is None else kr.float() @ r[layer][None]
                        )
                        row = {
                            "document_id": doc["document_id"],
                            "mode": name,
                            "layer": layer,
                            "key_relative_l2": error_metrics(k, restored)[
                                "relative_l2"
                            ],
                        }
                        keys.append(row)
                        ks.write(json.dumps(row) + "\n")
            for name, prefix in prefixes.items():
                fingerprints.append(
                    {
                        "document_id": doc["document_id"],
                        "mode": name,
                        "keys": [tensor_sha(k) for k, _ in prefix],
                        "values": [tensor_sha(v) for _, v in prefix],
                    }
                )
            assert all(
                prefixes[name][0][1].data_ptr() == canonical[0][1].data_ptr()
                for name in prefixes
            )
            for example in examples:
                q = example["question"]
                suffix = torch.tensor([example["ids"][n:]], device="cuda:0")
                for name, rotations, group in variants:
                    cache = clone_prefix_to_device(prefixes[name], "cuda:0")
                    initial = cache.to_legacy_cache()
                    observer = (
                        Replay(example, n, variants, ls) if name == "bf16" else None
                    )
                    if observer is not None:
                        observer.coverage_basis = coverage["basis"]
                        observer.coverage_ranks = coverage["ranks"]
                        observer.coverage_stream = coverage_stream
                    with rotation_adapter(model, rotations, group, observer) as adapter:
                        generated, _, stopped = continue_greedy(
                            model,
                            suffix,
                            cache,
                            cfg["max_new_tokens"],
                            model.generation_config.eos_token_id,
                            after_prefill=lambda: setattr(adapter, "observer", None),
                        )
                    assert all(prefix_unchanged(cache, initial, n))
                    if observer:
                        local.extend(observer.rows)
                    answer = tokenizer.decode(
                        generated, skip_special_tokens=True
                    ).strip()
                    row = {
                        "id": q["id"],
                        "document_id": doc["document_id"],
                        "type": q["type"],
                        "split": doc["split"],
                        "mode": name,
                        "prediction": answer,
                        "gold_answers": q["answers"],
                        "generated_ids": generated,
                        "correct": score_answer(answer, q["answers"]),
                        "eos_reached": stopped,
                        "prefix_layers_unchanged": 36,
                        "prompt_sha256": q["prompt_sha256"],
                    }
                    predictions.append(row)
                    ps.write(json.dumps(row, ensure_ascii=False) + "\n")
                    del cache, initial
                ps.flush()
                ls.flush()
            ks.flush()
            count = {
                name: sum(r["correct"] for r in predictions if r["mode"] == name)
                for name, _, _ in variants
            }
            print(
                f"[{index + 1}/{len(docs)}] correct={count} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    coverage_stream.close()
    stats = {}
    for name, _, _ in variants:
        rows = [r for r in predictions if r["mode"] == name]
        stats[name] = {
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "by_type": {
                t: {
                    "correct": sum(r["correct"] for r in rows if r["type"] == t),
                    "n": sum(r["type"] == t for r in rows),
                }
                for t in sorted({r["type"] for r in rows})
            },
            "truncated": sum(not r["eos_reached"] for r in rows),
        }
        if name != "bf16":
            a = [r for r in local if r["mode"] == name]
            b = [r for r in keys if r["mode"] == name]
            stats[name].update(
                {
                    f"mean_{metric}": sum(r[metric] for r in a) / len(a)
                    for metric in (
                        "score_relative_l2",
                        "output_relative_l2",
                        "mean_attention_tv",
                    )
                }
            )
            stats[name]["mean_key_relative_l2"] = sum(
                r["key_relative_l2"] for r in b
            ) / len(b)
    expected = len(selection["question_ids"])
    assert len(predictions) == expected * len(variants)
    assert len(local) == expected * 36 * (len(variants) - 1)
    write_json(out / "prefix_fingerprints.json", fingerprints)
    summary = {
        "status": "complete",
        "kind": args.kind,
        "heldout": selection["heldout"],
        "modes": stats,
        "documents": len(docs),
        "questions": expected,
        "predictions": len(predictions),
        "local_frames": len(local),
        "cache_layer_checks": len(predictions) * 36,
        "elapsed_seconds": time.perf_counter() - started,
        "test_inference": False,
        "cpu_threads": torch.get_num_threads(),
        "storage": [storage_accounting(g) for g in (32, 64, 128)],
    }
    if args.kind == "group_check":
        ranking = sorted(
            (
                -(
                    stats[f"identity_g{g}"]["accuracy"]
                    + stats[f"hadamard_g{g}"]["accuracy"]
                )
                / 2,
                (
                    stats[f"identity_g{g}"]["mean_output_relative_l2"]
                    + stats[f"hadamard_g{g}"]["mean_output_relative_l2"]
                )
                / 2,
                64 / g,
                g,
            )
            for g in (32, 64, 128)
        )
        summary["selected_group_size"] = ranking[0][-1]
        old = [
            json.loads(line)
            for line in (
                ROOT / "results/step4_development_20261202_073736/predictions.jsonl"
            )
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        oldmap = {(r["id"], r["mode"]): r["generated_ids"] for r in old}
        names = {
            "bf16": "bf16",
            "hadamard_bf16": "hadamard_bf16",
            "identity_g128": "identity_int4",
            "hadamard_g128": "hadamard_int4",
        }
        summary["v1_matching_tokens"] = all(
            r["generated_ids"] == oldmap[(r["id"], names[r["mode"]])]
            for r in predictions
            if r["mode"] in names
        )
        summary["v1_token_changes_by_mode"] = {
            name: sum(
                r["generated_ids"] != oldmap[(r["id"], oldname)]
                for r in predictions
                if r["mode"] == name
            )
            for name, oldname in names.items()
        }
        # Different per-head matrix layouts may change numerical paths. Keep old
        # outputs intact and compare learned/fixed rotations within this protocol.
        assert all(
            summary["v1_token_changes_by_mode"][name] == 0
            for name in ("bf16", "hadamard_bf16", "identity_g128")
        )
        summary["rotation_layout_note"] = (
            "All new fixed/learned rotations use dense per-head matrices. Historical shared-matrix Hadamard outputs are recorded separately; cross-implementation bitwise equivalence is not assumed."
        )
    verify_frozen(ROOT / cfg["dataset_dir"])
    write_json(out / "summary.json", summary)
    write_json(out / "status.json", {"status": "complete"})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("group_check", "pilot", "fold"), required=True)
    p.add_argument(
        "--heldout", choices=("factual", "numerical", "distractor"), default="numerical"
    )
    p.add_argument("--group", type=int, default=32)
    p.add_argument("--training")
    args = p.parse_args()
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    out = (
        ROOT
        / "results"
        / f"{'step4b' if args.kind == 'group_check' else 'step5geo'}_{args.kind}_{args.heldout}_{stamp}"
    )
    out.mkdir(exist_ok=False)
    write_json(out / "status.json", {"status": "running"})
    try:
        run(args, out)
    except Exception as e:
        write_json(out / "status.json", {"status": "failed", "exception": repr(e)})
        raise
    print(f"Results: {out}")
