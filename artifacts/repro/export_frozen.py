"""Export only the evidence required to reproduce paper results from a full project checkout."""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TEST = "results/step6_test_20261203_130944"
TRAIN = "results/step5geo_v2_full_20261203_080948"
ANALYSIS = "results/step7_analysis_20261203_234342"
DATA = "data/formal_v1"
MODES = ("bf16", "identity", "hadamard", "average", "worst", "geometry")
METRICS = ("score_relative_l2", "output_relative_l2", "mean_attention_tv")


def main():
    sources = {}

    def load(name, *, lines=False):
        data = (ROOT / name).read_bytes()
        sources[name] = hashlib.sha256(data).hexdigest()
        text = data.decode("utf-8")
        return [json.loads(line) for line in text.splitlines() if line] if lines else json.loads(text)

    plan = load(f"{TEST}/frozen_plan.json")
    assert plan["modes"] == list(MODES)
    assert load(f"{TEST}/status.json")["status"] == "complete"
    dataset_manifest = load(f"{DATA}/manifest.json")
    test_data = f"{DATA}/documents/test.jsonl"
    documents = load(test_data, lines=True)
    assert sources[test_data] == dataset_manifest["files"]["documents/test.jsonl"]
    questions = {
        q["id"]: {
            "document_id": d["document_id"],
            "type": q["type"],
            "question": q["question"],
            "gold": q["answers"],
            "answer_field": q["answer_field"],
            "foil_record_id": q.get("foil_record_id"),
            "target_record_id": q["target_record_id"],
        }
        for d in documents for q in d["questions"]
    }
    records = {
        d["document_id"]: [
            {key: r[key] for key in ("record_id", "entity", "person", "number")}
            for r in d["records"]
        ]
        for d in documents
    }
    artifact_hashes = load(f"{TEST}/artifact_checksums.json")
    expected_names = (
        "summary", "paired_comparisons", "coverage_distributions",
        "coverage_damage_summary", "coverage_correlations", "seen_unseen_net_loss_gap",
    )
    expected = {name: load(f"{TEST}/{name}.json") for name in expected_names}
    for name in ("proxy_discordance", "error_taxonomy"):
        expected[name] = load(f"{ANALYSIS}/{name}.json")
    key_errors = {}
    for document in documents:
        docid = document["document_id"]
        relative = f"documents/{docid}.json"
        physical = load(f"{TEST}/{relative}")
        assert sources[f"{TEST}/{relative}"] == artifact_hashes[relative]
        by_variant = defaultdict(list)
        for row in physical["key_errors"]:
            by_variant[row["mode"]].append(row["key_relative_l2"])
        assert len(by_variant) == 11 and all(len(values) == 36 for values in by_variant.values())
        key_errors[docid] = {variant: statistics.mean(values) for variant, values in by_variant.items()}

    folds = {}
    for fold, frozen in plan["folds"].items():
        mapping = load(f"{TEST}/{fold}/physical_mapping.json")
        predictions = load(f"{TEST}/{fold}/predictions.jsonl", lines=True)
        by_prediction = {(r["id"], r["mode"]): r for r in predictions}
        assert len(by_prediction) == len(predictions) == 648 * 6
        local = load(f"{TEST}/{fold}/coverage_damage_questions.json")
        by_local = {(r["id"], r["mode"]): r for r in local}
        assert len(by_local) == len(local) == 648 * 5
        coverage = load(f"{TEST}/{fold}/coverage_questions.json")
        # Retain native per-query coverage and actual decoded strings, independent of score flags.
        roles = {}
        for role, rows in coverage.items():
            assert {r["id"] for r in rows} == set(frozen["roles"][role]["question_ids"])
            roles[role] = []
            for row in rows:
                qid = row["id"]
                by_mode = {}
                for mode in MODES:
                    p = by_prediction[qid, mode]
                    assert p["role"] == role and p["gold_answers"] == questions[qid]["gold"]
                    by_mode[mode] = {
                        "prediction": p["prediction"], "eos_reached": p["eos_reached"]
                    }
                    if mode != "bf16":
                        info = by_local[qid, mode]
                        assert info["coverage"] == row["coverage"]
                        by_mode[mode].update({metric: info[metric] for metric in METRICS})
                roles[role].append({
                    "id": qid, "coverage": row["coverage"], "length": row["length"],
                    "domain": row["domain"], "position": row["position"], "modes": by_mode,
                })
        folds[fold] = {
            "roles": roles, "coverage_threshold": frozen["coverage_threshold"],
            "physical_mapping": mapping,
        }
    training = load(f"{TRAIN}/summary.json")
    # Keep the observed calibration endpoint scalars and chosen optimization budgets.
    calibration = {
        f: {
            m: {k: z[k] for k in ("initial_objective", "final_objective", "accepted_updates",
                                  "attempted_updates", "orthogonality_max_abs", "budget", "matrix_sha256")}
            for m, z in item["results"].items()
        }
        for f, item in training["training"].items()
    }
    expected["calibration_reductions"] = {
        f: {m: z["relative_reduction"] for m, z in item["results"].items()}
        for f, item in training["training"].items()
    }
    cases = [{k: row[k] for k in ("id", "fold", "selected_for")}
             for row in load(f"{ANALYSIS}/cases.json")]
    for name, digest in sources.items():
        if name.startswith(f"{TEST}/"):
            suffix = name.removeprefix(f"{TEST}/")
            if suffix in artifact_hashes:
                assert digest == artifact_hashes[suffix], suffix
    archive = {
        "schema_version": 1,
        "modes": MODES, "local_metrics": METRICS, "questions": questions, "records": records,
        "folds": folds, "key_errors": key_errors, "calibration": calibration, "cases": cases,
        "settings": {
            "bits": plan["bits"], "group_size": plan["group_size"],
            "answer_statistics": plan["answer_statistics"], "coverage": plan["coverage"],
            "primary_contrasts": plan["primary_comparisons_before_after"],
            "secondary_contrasts": plan["secondary_comparisons_before_after"],
        },
        "expected": expected, "source_sha256": sources,
    }
    path = OUT / "frozen_evidence.json.gz"
    payload = json.dumps(archive, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    path.write_bytes(gzip.compress(payload.encode("utf-8"), mtime=0))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "frozen_evidence.sha256").write_text(digest + "\n", encoding="ascii")
    print(f"{path.name}: {path.stat().st_size:,} bytes, {len(sources)} source files, SHA-256 {digest}")


if __name__ == "__main__":
    main()
