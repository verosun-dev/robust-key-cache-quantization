"""Frozen prompt, scoring and split selection for the controlled retrieval study."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

QUESTION_TYPES = ("factual", "numerical", "distractor")
ROLES = ("fit", "validation", "test_unseen", "test_seen")


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_answer(text):
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    return " ".join(text.strip(' \t\r\n.。!！?？\"“”').split())


def score_answer(prediction, accepted_answers):
    return normalize_answer(prediction) in {normalize_answer(a) for a in accepted_answers}


def messages_for(system_prompt, context, question):
    # Matches the step-1 runner exactly; question is always AFTER the full context.
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context / \u6750\u6599:\n{context}\n\nQuestion / \u95ee\u9898:\n{question}"},
    ]


def verify_frozen(dataset_dir):
    root = Path(dataset_dir)
    manifest_path = root / "manifest.json"
    frozen_hash = (root / "FROZEN.sha256").read_text().strip()
    if file_sha(manifest_path) != frozen_hash:
        raise ValueError("Frozen manifest changed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Manifest path escapes dataset directory")
        if not path.is_file() or file_sha(path) != expected:
            raise ValueError(f"Frozen dataset file changed or missing: {relative}")
    return manifest


def load_fold(dataset_dir, held_out, role, *, allow_test=False):
    """Return only selected questions, never all question types by accident.

    Test access is explicit as a programming safeguard, not an approval workflow.
    Static dataset QA can inspect every split without running model evaluation.
    """
    if held_out not in QUESTION_TYPES or role not in ROLES:
        raise ValueError("Unknown held-out type or experiment role")
    if role.startswith("test_") and not allow_test:
        raise ValueError("Test evaluation requires explicit allow_test=True; do not tune on test results")
    root = Path(dataset_dir)
    verify_frozen(root)
    fold = json.loads((root / "folds" / f"holdout_{held_out}.json").read_text(encoding="utf-8"))
    selection = fold["roles"][role]
    wanted = set(selection["question_ids"])
    selected = []
    for doc in read_jsonl(root / "documents" / f"{selection['document_split']}.jsonl"):
        questions = [q for q in doc["questions"] if q["id"] in wanted]
        if questions:
            selected.append({**doc, "questions": questions})
    actual = {q["id"] for d in selected for q in d["questions"]}
    if actual != wanted:
        raise ValueError("Fold IDs do not match selected documents")
    return selected


def grouped_scores(records):
    """Macro-average the three types; use document-clustered uncertainty later."""
    groups = defaultdict(list)
    for row in records:
        groups[row["type"]].append(bool(row["correct"]))
    by_type = {k: sum(v) / len(v) for k, v in groups.items()}
    return {"by_type": by_type, "macro_accuracy": sum(by_type.values()) / len(by_type) if by_type else None}
