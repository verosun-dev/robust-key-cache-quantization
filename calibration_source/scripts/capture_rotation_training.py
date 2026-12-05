"""Capture ONLY a fold's allowed fitting queries, using canonical BF16 prefixes."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import shutil
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from attention_geometry import AttentionAdapter
from dataset_protocol import file_sha, load_fold, verify_frozen
from key_quantization import clone_prefix_to_device
from run_key_baselines import ROOT, encode_document, write_json
from run_rotation_evaluation import pilot_documents


def run(args, out):
    cfg = json.loads((ROOT / "configs/key_baselines_v1.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "configs/rotation_learning_protocol_v1.json").read_text(encoding="utf-8"))
    verify_frozen(ROOT / cfg["dataset_dir"])
    assert file_sha(ROOT / cfg["dataset_dir"] / "manifest.json") == cfg["dataset_manifest_sha256"]
    assert json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))["revision"] == cfg["revision"]
    docs = pilot_documents(cfg, "fit", args.heldout) if args.stage == "pilot" else load_fold(ROOT / cfg["dataset_dir"], args.heldout, "fit")
    types = sorted({q["type"] for d in docs for q in d["questions"]})
    assert len(types) == 2 and args.heldout not in types
    assert all(q["type"] in types for d in docs for q in d["questions"])
    meta = {"stage": args.stage, "heldout": args.heldout, "types": types,
        "dataset_manifest_sha256": file_sha(ROOT / cfg["dataset_dir"] / "manifest.json"),
        "protocol_sha256": file_sha(ROOT / "configs/rotation_learning_protocol_v1.json"),
        "document_ids": [d["document_id"] for d in docs],
        "question_ids": [q["id"] for d in docs for q in d["questions"]], "role": "fit",
        "test_inference": False, "sampling_positions": []}
    write_json(out / "selection.json", meta)
    (out / "sources").mkdir()
    for name in ("capture_rotation_training.py", "run_rotation_evaluation.py", "dataset_protocol.py", "attention_geometry.py", "run_key_baselines.py"):
        shutil.copyfile(ROOT / "scripts" / name, out / "sources" / name)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model_dir"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model_dir"], local_files_only=True,
        dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="eager").eval()
    model.requires_grad_(False)
    system = json.loads((ROOT / cfg["dataset_dir"] / "dataset_config.json").read_text(encoding="utf-8"))["system_prompt"]
    all_keys, all_queries = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for di, doc in enumerate(docs):
            examples = encode_document(tokenizer, system, doc)
            n = doc["shared_prompt_prefix_tokens"]
            ids = torch.tensor([examples[0]["ids"][:n]], device="cuda:0")
            pref = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1)
            prefix = tuple((k.cpu(), v.cpu()) for k, v in pref.past_key_values.to_legacy_cache())
            del pref
            positions = torch.linspace(0, n-1, protocol["sampled_prefix_keys"]).round().long()
            assert len(set(positions.tolist())) == len(positions)
            all_keys.append(torch.stack([k[0, :, positions].contiguous() for k, _ in prefix]))
            by_type = {t: [] for t in types}
            doc_positions = {"document_id": doc["document_id"], "key_positions": positions.tolist(), "queries": {}}
            for example in examples:
                q = example["question"]
                p = example["positions"]
                indices = torch.linspace(0, len(p)-1, protocol["query_rows_per_question"]).round().long().tolist()
                absolute = torch.tensor([p[i] for i in indices], device="cuda:0")
                captures = {}

                def observe(module, query, key, value, mask, output, old_length):
                    assert old_length == n
                    selected = query[:, :, absolute-n]
                    # [physical KV head, associated query heads * sampled positions, d]
                    captures[module.layer_idx] = selected[0].reshape(2, 8, len(indices), 128).reshape(2, -1, 128).cpu().contiguous()

                cache = clone_prefix_to_device(prefix, "cuda:0")
                suffix = torch.tensor([example["ids"][n:]], device="cuda:0")
                with AttentionAdapter(model, None, None, "identity", observe):
                    model(input_ids=suffix, attention_mask=torch.ones(1, len(example["ids"]), dtype=torch.long, device="cuda:0"),
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
                assert len(captures) == 36
                by_type[q["type"]].append(torch.stack([captures[layer] for layer in range(36)]))
                doc_positions["queries"][q["id"]] = absolute.tolist()
                del cache
            all_queries.append(torch.stack([torch.cat(by_type[t], dim=2) for t in types], dim=2))
            meta["sampling_positions"].append(doc_positions)
            print(f"Capture {args.stage}/{args.heldout}: {di+1}/{len(docs)} documents, {time.perf_counter()-start:.1f}s", flush=True)
    keys, queries = torch.stack(all_keys), torch.stack(all_queries)
    assert keys.dtype == queries.dtype == torch.bfloat16
    assert torch.isfinite(keys).all() and torch.isfinite(queries).all()
    save_file({"keys": keys, "queries": queries}, str(out / "features.safetensors"))
    meta.update({"keys_shape": list(keys.shape), "queries_shape": list(queries.shape),
                 "feature_sha256": file_sha(out / "features.safetensors"), "status": "complete"})
    write_json(out / "selection.json", meta)
    write_json(out / "status.json", {"status": "complete"})
    print(json.dumps({"keys_shape": meta["keys_shape"], "queries_shape": meta["queries_shape"], "questions": len(meta["question_ids"])}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("pilot", "formal"), required=True)
    p.add_argument("--heldout", choices=("factual", "numerical", "distractor"), required=True)
    args = p.parse_args()
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results" / f"step5_features_{args.stage}_{args.heldout}_{stamp}"
    out.mkdir(exist_ok=False)
    write_json(out / "status.json", {"status": "running"})
    try:
        run(args, out)
    except Exception as exc:
        write_json(out / "status.json", {"status": "failed", "exception": repr(exc)})
        raise
    print(f"Results: {out}")
