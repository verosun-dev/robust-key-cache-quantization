"""Independent structural/leakage audit. Never generates answers on final test."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
import json
import os
from pathlib import Path
import re

from dataset_protocol import digest, file_sha, load_fold, messages_for, read_jsonl, verify_frozen

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoTokenizer

NOUN = r"(?P<noun>project|shipment|station)"
ENTITY = r"(?P<entity>[A-Z][a-z]{7})"
PERSON = r"(?P<person>[A-Z][a-z]+ [A-Z][a-z]+)"
ROLE = r"(?P<role>coordinator|custodian|officer)"
VALUE = r"(?P<value_label>approved budget|declared value|annual sample count)"
NUMBER = r"(?P<number>[1-9][0-9]{5})"
UNIT = r"(?P<unit>dollars|samples)"
PATTERNS = [
    re.compile(rf"The {NOUN} {ENTITY} lists {PERSON} as its {ROLE}\. Its {VALUE} is {NUMBER} {UNIT}\."),
    re.compile(rf"For {NOUN} {ENTITY}, the {VALUE} is {NUMBER} {UNIT}; the registered {ROLE} is {PERSON}\."),
    re.compile(rf"{ENTITY} is a registered {NOUN}\. The assigned {ROLE} is {PERSON}, and the recorded {VALUE} is {NUMBER} {UNIT}\."),
]
DOMAIN_FIELDS = {"projects": ("project", "coordinator", "approved budget", "dollars"),
                 "shipments": ("shipment", "custodian", "declared value", "dollars"),
                 "stations": ("station", "officer", "annual sample count", "samples")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_record(text):
    for pattern in PATTERNS:
        match = pattern.fullmatch(text)
        if match:
            return match.groupdict()
    raise ValueError(f"Register entry cannot be parsed: {text}")


def audit(root, *, check_tokens=True):
    root = Path(root)
    manifest = verify_frozen(root)
    cfg = json.loads((root / "dataset_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["local_model_dir"], local_files_only=True, trust_remote_code=False) if check_tokens else None
    for name, expected in manifest["tokenizer_files"].items():
        require(file_sha(ROOT / cfg["local_model_dir"] / name) == expected, f"Tokenizer changed: {name}")
    splits = {split: read_jsonl(root / "documents" / f"{split}.jsonl") for split in cfg["documents_per_stratum"]}
    smoke = json.loads((ROOT / "data/smoke_questions.json").read_text(encoding="utf-8"))
    require(file_sha(ROOT / "data/smoke_questions.json") == manifest["smoke_dataset_sha256_excluded"], "Recorded smoke dataset differs")
    smoke_contexts = {digest(d["context"]) for d in smoke}
    smoke_questions = {q["question"] for d in smoke for q in d["questions"]}
    all_documents, all_sources, all_contexts, all_questions = set(), set(), set(), set()
    all_qids = set()
    entity_documents = defaultdict(set)
    family_documents = defaultdict(set)
    type_positions = defaultdict(list)
    checks = []
    all_docs = []
    for split, docs in splits.items():
        expected_strata = Counter({s: cfg["documents_per_stratum"][split] for s in product(cfg["domains"], cfg["lengths"], cfg["positions"])})
        actual_strata = Counter((d["domain"], d["length_band"], d["target_position_band"]) for d in docs)
        require(actual_strata == expected_strata, f"Unbalanced strata: {split}")
        for doc in docs:
            did, context = doc["document_id"], doc["context"]
            require(doc["split"] == split and doc["language"] == "en", f"Wrong split/language: {did}")
            require(did not in all_documents and doc["source_document_id"] not in all_sources, f"Document/source leakage: {did}")
            require(digest(context) == doc["context_sha256"] and digest(context) not in all_contexts | smoke_contexts, f"Duplicate or changed context: {did}")
            all_documents.add(did)
            all_sources.add(doc["source_document_id"])
            all_contexts.add(digest(context))
            require(Counter(q["type"] for q in doc["questions"]) == Counter({k: 2 for k in cfg["question_types"]}), f"Question balance: {did}")
            parsed, records = {}, {r["record_id"]: r for r in doc["records"]}
            require(len(records) == len(doc["records"]), f"Duplicate record ID: {did}")
            require(len({r["person"] for r in doc["records"]}) == len(records), f"Repeated person within document: {did}")
            require(len({r["number"] for r in doc["records"]}) == len(records), f"Repeated numeric answer within document: {did}")
            require(context.split("\n\n")[1:] == [r["text"] for r in doc["records"]], f"Missing or reordered entry: {did}")
            for i, r in enumerate(doc["records"]):
                require(r["order"] == i and context[r["char_start"]:r["char_end"]] == r["text"], f"Evidence offset: {did}")
                p = parse_record(r["text"])
                require(all(p[key] == r[key] for key in ("entity", "person", "number")), f"Rendered fact differs from metadata: {did}")
                require(tuple(p[key] for key in ("noun", "role", "value_label", "unit")) == DOMAIN_FIELDS[doc["domain"]], f"Domain labels/units: {did}")
                parsed[r["record_id"]] = p
                entity_documents[r["entity"]].add(did)
                family_documents[r["entity"][:-1]].add(did)
            target_orders = [r["order"] for r in doc["records"] if r["role"] in {"easy", "hard"}]
            require(len(target_orders) == 4 and target_orders == list(range(min(target_orders), min(target_orders) + 4)), f"Target block: {did}")
            start = {"early": 0, "middle": (len(records) - 4) // 2, "late": len(records) - 4}[doc["target_position_band"]]
            require(min(target_orders) == start, f"Target block position: {did}")
            prompt_ids = []
            for q in doc["questions"]:
                require(q["id"] not in all_qids and q["question"] not in all_questions | smoke_questions, f"Duplicate question: {q['id']}")
                all_qids.add(q["id"])
                all_questions.add(q["question"])
                r = records[q["target_record_id"]]
                fact = parsed[r["record_id"]]
                expected_field = "number" if q["type"] == "numerical" else "person"
                require(q["answer_field"] == expected_field and q["answers"] == [fact[expected_field]], f"Gold answer mismatch: {q['id']}")
                require(q["target_entity"] == fact["entity"] and fact["entity"] in q["question"], f"Question asks wrong entity: {q['id']}")
                require(context[q["answer_char_start"]:q["answer_char_end"]] == q["answers"][0], f"Answer span: {q['id']}")
                require((q["evidence_char_start"], q["evidence_char_end"]) == (r["char_start"], r["char_end"]), f"Evidence span: {q['id']}")
                require(r["char_start"] <= q["answer_char_start"] < q["answer_char_end"] <= r["char_end"], f"Answer outside evidence: {q['id']}")
                distances = {other["record_id"]: sum(a != b for a, b in zip(fact["entity"], other["entity"])) for other in doc["records"] if other["record_id"] != r["record_id"]}
                if q["type"] == "distractor":
                    foil = records[q["foil_record_id"]]
                    require(r["role"] == "hard" and foil["role"] == "foil" and foil["pair"] == r["pair"], f"Foil pairing: {q['id']}")
                    require(distances[foil["record_id"]] == 1, f"Foil is not one-character-confusable: {q['id']}")
                    require(q["foil_answer"] == parsed[foil["record_id"]][expected_field] != q["answers"][0], f"Foil answer ambiguous: {q['id']}")
                    require(all(d >= 3 for key, d in distances.items() if key != foil["record_id"]), f"Unexpected extra near-foil: {q['id']}")
                else:
                    require(r["role"] == "easy" and q["foil_record_id"] is None and min(distances.values()) >= 3, f"Easy target confusable: {q['id']}")
                type_positions[(split, doc["target_position_band"], q["type"])].append(q["target_character_fraction"])
                require(q["input_token_count"] <= cfg["max_input_tokens"], f"Input truncation risk: {q['id']}")
                if tokenizer:
                    prompt = tokenizer.apply_chat_template(messages_for(cfg["system_prompt"], context, q["question"]), tokenize=False, add_generation_prompt=True)
                    ids = tokenizer(prompt, add_special_tokens=False).input_ids
                    require(len(ids) == q["input_token_count"] and digest(prompt) == q["prompt_sha256"], f"Token/prompt mismatch: {q['id']}")
                    prompt_ids.append(ids)
            if tokenizer:
                token_count = len(tokenizer(context, add_special_tokens=False).input_ids)
                require(token_count == doc["context_token_count"], f"Context token count: {did}")
                require(cfg["lengths"][doc["length_band"]] <= token_count <= cfg["lengths"][doc["length_band"]] + cfg["context_token_overshoot_limit"], f"Length stratum: {did}")
                n = doc["shared_prompt_prefix_tokens"]
                require(all(ids[:n] == prompt_ids[0][:n] for ids in prompt_ids), f"Prefix differs across types: {did}")
                require(digest(prompt_ids[0][:n]) == doc["shared_prompt_prefix_sha256"] and context in tokenizer.decode(prompt_ids[0][:n]), f"Shared prefix does not include full document: {did}")
            all_docs.append(doc)
    require(all(len(v) == 1 for v in entity_documents.values()), "Entity identity leaks across documents")
    require(all(len(v) == 1 for v in family_documents.values()), "Near-name family leaks across documents")
    checks.extend(["document_and_source_disjoint", "context_and_question_deduplication", "smoke_data_excluded",
                   "entity_and_near_name_family_disjoint", "exact_stratum_balance", "gold_answers_independently_parsed",
                   "evidence_spans_valid", "unique_answers_within_document", "distractor_hamming_distance_one",
                   "target_block_positions_balanced", "same_context_prefix_across_question_types"])
    if tokenizer:
        checks.append("all_prompts_retokenized_without_truncation")
    folds_report = {}
    for heldout in cfg["question_types"]:
        fold = json.loads((root / "folds" / f"holdout_{heldout}.json").read_text(encoding="utf-8"))
        require(fold["held_out_type"] == heldout, "Wrong held-out label")
        qsets = {}
        for role, selection in fold["roles"].items():
            split = {"fit": "calibration", "validation": "validation", "test_unseen": "test", "test_seen": "test"}[role]
            kinds = {heldout} if role == "test_unseen" else set(cfg["question_types"]) - {heldout}
            expected = {q["id"] for d in splits[split] for q in d["questions"] if q["type"] in kinds}
            require(selection["document_split"] == split and set(selection["question_types"]) == kinds, f"Wrong fold role: {heldout}/{role}")
            require(set(selection["question_ids"]) == expected and len(selection["question_ids"]) == len(expected), f"Fold IDs wrong: {heldout}/{role}")
            require(set(selection["document_ids"]) == {d["document_id"] for d in splits[split]}, f"Fold document list: {heldout}/{role}")
            selected = load_fold(root, heldout, role, allow_test=role.startswith("test_"))
            require({q["id"] for d in selected for q in d["questions"]} == expected, f"Loader includes wrong questions: {heldout}/{role}")
            qsets[role] = expected
        for a, b in combinations(qsets, 2):
            require(qsets[a].isdisjoint(qsets[b]), f"Fold question leakage: {heldout}/{a}/{b}")
        folds_report[heldout] = {role: len(ids) for role, ids in qsets.items()}
    checks.append("heldout_type_excluded_from_both_fit_and_validation")
    pilot = json.loads((root / "development_preflight.json").read_text(encoding="utf-8"))
    development_ids = {d["document_id"] for d in splits["development"]}
    require(len(pilot) == 9 and all(d["document_id"] in development_ids for d in pilot), "Pilot is not development-only")
    require(len({(d["domain"], d["length_band"]) for d in pilot}) == 9, "Pilot lacks length/domain coverage")
    require(Counter(d["target_position_band"] for d in pilot) == Counter({p: 3 for p in cfg["positions"]}), "Pilot position imbalance")
    checks.append("preflight_uses_only_separate_development_documents")
    return {"passed": True, "manifest_sha256": file_sha(root / "manifest.json"), "checks": checks,
            "documents": len(all_docs), "questions": len(all_qids), "formal_documents": sum(len(splits[s]) for s in ("calibration", "validation", "test")),
            "formal_questions": sum(len(d["questions"]) for s in ("calibration", "validation", "test") for d in splits[s]),
            "folds": folds_report, "max_input_tokens": max(q["input_token_count"] for d in all_docs for q in d["questions"]),
            "mean_target_character_fraction": {"/".join(k): sum(v) / len(v) for k, v in type_positions.items()},
            "test_model_inference": "not_run; static integrity/label/prompt checks only",
            "limitations": ["Synthetic registers, not a natural-world QA benchmark", "Templates and vocabulary are intentionally shared across splits; documents/entities/near-name families are not", "Factual and distractor are overlapping retrieval tasks, not entirely disjoint semantic abilities", "Six questions per document are correlated; bootstrap by document, not question", "Test results from one fold must not inform another fold's method or hyperparameter choices"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/formal_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "results/dataset_v1_audit.json")
    args = parser.parse_args()
    report = audit(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "mean_target_character_fraction"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
