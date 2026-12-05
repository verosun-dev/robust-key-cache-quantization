"""Build an immutable synthetic retrieval dataset; no LLM generation or filtering."""
import argparse
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import random
import shutil

from dataset_protocol import digest, file_sha, messages_for

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoTokenizer

FIRST = "Ada Alice Amelia Aria Audrey Bella Clara Cora Daisy Elena Emma Eva Fiona Flora Grace Hazel Iris Jade Julia Leah Lena Lily Lucy Maya Mia Mila Nora Olivia Rose Ruby Sara Sofia Stella Vera Zoe".split()
LAST = "Adams Baker Bell Brooks Carter Cole Collins Cook Cooper Davis Ellis Evans Fisher Ford Foster Gray Green Hall Hart Hayes Hill Hughes James Kelly King Lane Lewis Moore Morgan Morris Parker Perry Reed Ross Scott Shaw Stone Taylor Turner Ward West White Wood Wright Young".split()
CONSONANTS = "bcdfghjklmnprstvz"
VOWELS = "aeiou"
DOMAIN = {
    "projects": {"noun": "project", "person": "coordinator", "value": "approved budget", "unit": "dollars", "heading": "Project funding register"},
    "shipments": {"noun": "shipment", "person": "custodian", "value": "declared value", "unit": "dollars", "heading": "Shipment insurance register"},
    "stations": {"noun": "station", "person": "officer", "value": "annual sample count", "unit": "samples", "heading": "Field station register"},
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def hamming(a, b):
    if len(a) != len(b):
        return max(len(a), len(b))
    return sum(x != y for x, y in zip(a.casefold(), b.casefold()))


def new_name(rng, existing, global_names, near=False):
    while True:
        base = "".join(rng.choice(CONSONANTS) + rng.choice(VOWELS) for _ in range(4)).capitalize()
        candidates = [base]
        if near:
            candidates.append(base[:-1] + rng.choice([v for v in VOWELS if v != base[-1]]))
        if any(n[:-1] + v in global_names for n in candidates for v in VOWELS):
            continue
        if any(hamming(n, old) < 3 for n in candidates for old in existing):
            continue
        global_names.update(candidates)
        return candidates


def render_record(record, domain):
    d = DOMAIN[domain]
    n, p, v = record["entity"], record["person"], record["number"]
    if record["template"] == 0:
        return f"The {d['noun']} {n} lists {p} as its {d['person']}. Its {d['value']} is {v} {d['unit']}."
    if record["template"] == 1:
        return f"For {d['noun']} {n}, the {d['value']} is {v} {d['unit']}; the registered {d['person']} is {p}."
    return f"{n} is a registered {d['noun']}. The assigned {d['person']} is {p}, and the recorded {d['value']} is {v} {d['unit']}."


def layout_records(records, position, rng_seed):
    # The four queried records share the same broad position band.
    targets = [r for r in records if r["role"] in {"easy", "hard"}]
    others = [r for r in records if r["role"] not in {"easy", "hard"}]
    rng = random.Random(rng_seed)
    rng.shuffle(targets)
    rng.shuffle(others)
    start = {"early": 0, "middle": len(others) // 2, "late": len(others)}[position]
    return others[:start] + targets + others[start:]


def question_text(domain, kind, entity, variant):
    d = DOMAIN[domain]
    if kind == "numerical":
        if variant == 0:
            return f"What is the {d['value']} for {d['noun']} {entity}, in {d['unit']}? Return only the integer, without commas or units."
        return f"For {d['noun']} {entity}, give the registered {d['value']} in {d['unit']}. Output only the integer with no separators."
    # Factual and distractor questions intentionally share wording and answer format.
    if variant == 0:
        return f"Who is the registered {d['person']} for {d['noun']} {entity}? Return only the person's full name."
    return f"For {d['noun']} {entity}, name the assigned {d['person']}. Output only the full name."


def build_document(cfg, tokenizer, split, domain, length, position, index, global_names):
    doc_id = f"v1_{split}_{domain}_{length}_{position}_{index:02d}"
    seed = int(digest([cfg["seed"], doc_id])[:16], 16)
    rng = random.Random(seed)
    people = [f"{first} {last}" for first in FIRST for last in LAST]
    rng.shuffle(people)
    numbers = rng.sample(range(100000, 1000000), 150)
    records = []
    local_names = []

    def add_record(name, role, pair=None):
        number = len(records)
        records.append({"record_id": f"{doc_id}_r{number:03d}", "entity": name,
                        "person": people[number], "number": str(numbers[number]),
                        "role": role, "pair": pair, "template": rng.randrange(3)})
        local_names.append(name)

    for _ in range(2):
        add_record(new_name(rng, local_names, global_names)[0], "easy")
    for pair in range(2):
        a, b = new_name(rng, local_names, global_names, near=True)
        add_record(a, "hard", pair)
        add_record(b, "foil", pair)
    heading = DOMAIN[domain]["heading"] + ". Each entry describes a different entity. Values below are the official registered values.\n\n"
    while True:
        ordered = layout_records(records, position, seed ^ 917)
        context = heading + "\n\n".join(render_record(r, domain) for r in ordered)
        context_ids = tokenizer(context, add_special_tokens=False).input_ids
        if len(context_ids) >= cfg["lengths"][length]:
            break
        add_record(new_name(rng, local_names, global_names)[0], "background")
        if len(records) > 100:
            raise RuntimeError("Context construction did not converge")
    if len(context_ids) > cfg["lengths"][length] + cfg["context_token_overshoot_limit"]:
        raise ValueError(f"Context length exceeds predetermined band: {doc_id}")
    offset = len(heading)
    for order, record in enumerate(ordered):
        text = render_record(record, domain)
        record["order"] = order
        record["text"] = text
        record["char_start"] = offset
        record["char_end"] = offset + len(text)
        offset += len(text) + 2
    easy = [r for r in records if r["role"] == "easy"]
    hard = [r for r in records if r["role"] == "hard"]
    questions, prompt_ids = [], []
    for kind in cfg["question_types"]:
        targets = hard if kind == "distractor" else easy
        for slot, record in enumerate(targets):
            text = question_text(domain, kind, record["entity"], slot)
            field = "number" if kind == "numerical" else "person"
            answer = record[field]
            answer_start = record["char_start"] + record["text"].index(answer)
            prompt = tokenizer.apply_chat_template(messages_for(cfg["system_prompt"], context, text), tokenize=False, add_generation_prompt=True)
            ids = tokenizer(prompt, add_special_tokens=False).input_ids
            if len(ids) > cfg["max_input_tokens"]:
                raise ValueError(f"Input exceeds limit; no truncation allowed: {doc_id}")
            prompt_ids.append(ids)
            foil = next((r for r in records if r["role"] == "foil" and r["pair"] == record["pair"]), None) if kind == "distractor" else None
            questions.append({
                "id": f"{doc_id}_{kind}_{slot}", "type": kind, "slot": slot,
                "question": text, "answers": [answer], "target_entity": record["entity"],
                "target_record_id": record["record_id"], "answer_field": field,
                "answer_char_start": answer_start, "answer_char_end": answer_start + len(answer),
                "evidence_char_start": record["char_start"], "evidence_char_end": record["char_end"],
                "target_character_fraction": record["char_start"] / len(context),
                "foil_record_id": foil["record_id"] if foil else None,
                "foil_answer": foil[field] if foil else None,
                "input_token_count": len(ids), "prompt_sha256": digest(prompt),
            })
    common = 0
    for tokens in zip(*prompt_ids):
        if len(set(tokens)) != 1:
            break
        common += 1
    prefix = prompt_ids[0][:common]
    if context not in tokenizer.decode(prefix, skip_special_tokens=False):
        raise ValueError("Question variants do not share the full context-token prefix")
    return {"document_id": doc_id, "source_document_id": doc_id, "split": split,
            "language": "en", "domain": domain, "length_band": length,
            "target_position_band": position, "seed": seed,
            "context": context, "context_sha256": digest(context),
            "context_token_count": len(context_ids), "shared_prompt_prefix_tokens": common,
            "shared_prompt_prefix_sha256": digest(prefix), "records": ordered, "questions": questions}


def make_fold(heldout, splits):
    roles = {}
    for role, split, kinds in [
        ("fit", "calibration", [k for k in ("factual", "numerical", "distractor") if k != heldout]),
        ("validation", "validation", [k for k in ("factual", "numerical", "distractor") if k != heldout]),
        ("test_unseen", "test", [heldout]),
        ("test_seen", "test", [k for k in ("factual", "numerical", "distractor") if k != heldout]),
    ]:
        roles[role] = {"document_split": split, "question_types": kinds,
                       "document_ids": [d["document_id"] for d in splits[split]],
                       "question_ids": [q["id"] for d in splits[split] for q in d["questions"] if q["type"] in kinds]}
    return {"held_out_type": heldout, "selection_rule": "Fit and tune only on the two seen types; evaluate all folds only after method choices are frozen.",
            "aggregation": "Equal weight for each seen type; same documents/questions/bitwidth/budget for compared methods.", "roles": roles}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dataset_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/formal_v1")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out = args.output.resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("Dataset build must remain inside this project")
    if out.exists():
        raise FileExistsError("Refusing to overwrite any existing release/build; use a new output directory")
    model_dir = ROOT / cfg["local_model_dir"]
    model_manifest = json.loads((ROOT / "models/manifest.json").read_text())
    if model_manifest["revision"] != cfg["model_revision"]:
        raise ValueError("Tokenizer/model revision differs from the frozen configuration")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    splits, used_names = {}, set()
    for split, repeats in cfg["documents_per_stratum"].items():
        docs = []
        for domain, length, position in product(cfg["domains"], cfg["lengths"], cfg["positions"]):
            for index in range(repeats):
                docs.append(build_document(cfg, tokenizer, split, domain, length, position, index, used_names))
        splits[split] = docs
        print(f"Built {split}: {len(docs)} documents / {sum(len(d['questions']) for d in docs)} questions", flush=True)
    out.mkdir(parents=True)
    for split, docs in splits.items():
        path = out / "documents" / f"{split}.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8", newline="\n")
    write_json(out / "dataset_config.json", cfg)
    for kind in cfg["question_types"]:
        write_json(out / "folds" / f"holdout_{kind}.json", make_fold(kind, splits))
    pilot = []
    for di, domain in enumerate(cfg["domains"]):
        for li, length in enumerate(cfg["lengths"]):
            position = cfg["positions"][(di + li) % len(cfg["positions"])]
            doc = next(d for d in splits["development"] if d["domain"] == domain and d["length_band"] == length and d["target_position_band"] == position)
            pilot.append({**doc, "questions": [q for q in doc["questions"] if q["slot"] == 0]})
    write_json(out / "development_preflight.json", pilot)
    baseline = json.loads((ROOT / "configs/baseline.json").read_text(encoding="utf-8"))
    preflight = {**baseline, "system_prompt": cfg["system_prompt"], "dataset": "data/formal_v1/development_preflight.json",
                 "dataset_role": "development_preflight_only", "scope_note": "Development-only preflight for the frozen synthetic dataset. No calibration, validation or test inference.",
                 "run_prefix": "step2_dev_preflight", "report_title": "Step 2: independent development preflight",
                 "next_step_note": "The dataset and three holdout folds are frozen. This check uses development data only."}
    write_json(out / "preflight_config.json", preflight)
    stats = {"splits": {}, "question_types": cfg["question_types"], "strata": 27,
             "primary_language": "en", "all_test_inference": "not_run"}
    for split, docs in splits.items():
        counts = Counter(q["type"] for d in docs for q in d["questions"])
        tokens = [q["input_token_count"] for d in docs for q in d["questions"]]
        stats["splits"][split] = {"documents": len(docs), "questions": sum(counts.values()),
                                  "questions_by_type": dict(counts), "input_tokens_min": min(tokens), "input_tokens_max": max(tokens),
                                  "context_tokens_by_band": {b: {"min": min(d["context_token_count"] for d in docs if d["length_band"] == b), "max": max(d["context_token_count"] for d in docs if d["length_band"] == b)} for b in cfg["lengths"]}}
    write_json(out / "statistics.json", stats)
    preview = ["# Worked example from the development split", "", "The names, records and amounts in this example are synthetic.", ""]
    doc = pilot[0]
    preview += [f"Document: {doc['document_id']}", "", doc["context"], "", "| Type | Question | Reference answer |", "|---|---|---|"]
    for q in doc["questions"]:
        preview.append(f"| {q['type']} | {q['question']} | {q['answers'][0]} |")
    (out / "DEVELOPMENT_EXAMPLE.md").write_text("\n".join(preview) + "\n", encoding="utf-8", newline="\n")
    source_dir = out / "sources"
    source_dir.mkdir()
    for name in ("build_dataset.py", "dataset_protocol.py", "audit_dataset.py"):
        shutil.copyfile(ROOT / "scripts" / name, source_dir / name)
    manifest = {"dataset_id": cfg["dataset_id"], "release_date": cfg["release_date"], "seed": cfg["seed"],
                "model_revision": cfg["model_revision"],
                "tokenizer_files": {name: file_sha(model_dir / name) for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")},
                "smoke_dataset_sha256_excluded": file_sha(ROOT / "data/smoke_questions.json"),
                "files": {p.relative_to(out).as_posix(): file_sha(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    write_json(out / "manifest.json", manifest)
    (out / "FROZEN.sha256").write_text(file_sha(out / "manifest.json") + "\n", encoding="utf-8", newline="\n")
    print(f"Frozen dataset: {out}\nManifest SHA256: {file_sha(out / 'manifest.json')}", flush=True)


if __name__ == "__main__":
    main()
