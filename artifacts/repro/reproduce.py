"""Recompute and verify paper endpoints from the bundled, frozen test evidence."""

from collections import Counter
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
ROLES = ("test_unseen", "test_seen")
COMPARATORS = ("average", "worst", "hadamard", "identity")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    return " ".join(text.strip(' \t\r\n.。!！?？"“”').split())


def exact_match(text, gold):
    return normalize(text) in {normalize(answer) for answer in gold}


def classify_error(text, question, records):
    value = normalize(text)
    field = question["answer_field"]
    matching = [record for record in records if normalize(record[field]) == value]
    if len(matching) > 1:
        return "ambiguous_multiple_same_field_matches"
    if matching:
        if matching[0]["record_id"] == question["foil_record_id"]:
            return "unique_designated_foil_answer"
        return "other_record_same_field_answer"
    other = "number" if field == "person" else "person"
    if any(normalize(record[other]) == value for record in records):
        return "other_answer_field_exact_match"
    return "no_exact_record_field_match"


def count(x):
    return int(np.count_nonzero(x))


def interval(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return {"ci95": np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None,
            "valid_replicates": len(values)}


def by_document(rows, settings):
    docs = sorted({row["document_id"] for row in rows})
    index = {doc: j for j, doc in enumerate(docs)}
    grouped = [[] for _ in docs]
    for i, row in enumerate(rows):
        grouped[index[row["document_id"]]].append(i)
    groups = np.array(grouped)
    rng = np.random.default_rng(settings["seed"])
    doc_draw = rng.integers(0, len(docs), (settings["bootstrap_repetitions"], len(docs)))
    return docs, groups, groups[doc_draw].reshape(len(doc_draw), len(rows))


def raw_counts(rows, mask, native, correct, coverage):
    n = count(mask)
    b = count(mask & native)
    damaged = count(mask & native & ~correct)
    repaired = count(mask & ~native & correct)
    return {
        "n": n, "documents": len({r["document_id"] for r, in_mask in zip(rows, mask) if in_mask}),
        "bf16_correct": b, "quantized_correct": count(mask & correct),
        "damaged": damaged, "repaired": repaired,
        "conditional_damage_rate": damaged / b if b else None,
        "net_accuracy_loss": (damaged - repaired) / n if n else None,
        "mean_coverage": float(coverage[mask].mean()) if n else None,
    }


def ratio_bulk(numerator, denominator):
    ratio = np.full(np.shape(denominator), np.nan, dtype=float)
    return np.divide(numerator, denominator, out=ratio, where=denominator != 0)


def center(matrix, masks):
    """Center each row within each mask, ignoring cells outside the analysis population."""
    centered = np.zeros_like(matrix, dtype=float)
    for mask in masks:
        group_mean = ratio_bulk(np.where(mask, matrix, 0).sum(axis=1), mask.sum(axis=1))
        centered += np.where(mask, matrix - group_mean[:, None], 0)
    return centered


def correlation_bulk(x, y, eligible, strata=None):
    groups = [eligible] if strata is None else [eligible & (strata == s) for s in np.unique(strata)]
    cx, cy = center(x, groups), center(y, groups)
    norm_x = np.linalg.norm(cx, axis=1)
    norm_y = np.linalg.norm(cy, axis=1)
    size = eligible.sum(axis=1)
    valid = (size >= 3) & (norm_x >= 1e-14 * np.sqrt(size)) & (norm_y >= 1e-14 * np.sqrt(size))
    return ratio_bulk((cx * cy).sum(axis=1), np.where(valid, norm_x * norm_y, 0))


def optional_float(value):
    return float(value) if np.isfinite(value) else None


def detailed_associations(rows, x, y, eligible, draws):
    # Row zero is the original estimate. Ranks and stratum means are recomputed per draw.
    indices = np.vstack((np.arange(len(rows)), draws))
    strata = np.array([r["type"] + "/" + r["length"] for r in rows])[indices]
    eligible_sample = eligible[indices]
    a = np.where(eligible_sample, x[indices], np.nan)
    b = np.where(eligible_sample, y[indices], np.nan)
    xr, yr = rankdata(a, axis=1, nan_policy="omit"), rankdata(b, axis=1, nan_policy="omit")
    result = {}
    for adjusted, name in ((False, "raw"), (True, "adjusted_type_length")):
        groups = strata if adjusted else None
        ranked = correlation_bulk(xr, yr, eligible_sample, groups)
        linear = correlation_bulk(a[:1], b[:1], eligible_sample[:1], None if groups is None else groups[:1])
        result[name] = {
            "n": count(eligible),
            "documents": len({r["document_id"] for r, chosen in zip(rows, eligible) if chosen}),
            "pearson": optional_float(linear[0]),
            "partial_rank_correlation" if adjusted else "spearman": optional_float(ranked[0]),
            "adjustment": "type_x_length group means removed after ranking" if adjusted else None,
            **interval(ranked[1:]),
        }
    return result


def compare_proxy(rows, scores, comparator):
    labels = []
    for i, row in enumerate(rows):
        first = scores["geometry"][i]
        second = scores[comparator][i]
        outcome = ("geometry_only_correct" if first else "comparator_only_correct") if first != second else "same_correctness"
        g = row["modes"]["geometry"]["output_relative_l2"]
        c = row["modes"][comparator]["output_relative_l2"]
        direction = "geometry_lower" if g < c else ("geometry_higher" if g > c else "equal")
        labels.append(f"{outcome}/{direction}")
    return {"all": dict(Counter(labels)),
            "native_correct": dict(Counter(x for x, correct in zip(labels, scores["bf16"]) if correct))}


def check(reference, result, path=""):
    """Compare a nested result against the original immutable report values."""
    if isinstance(reference, dict):
        if not isinstance(result, dict) or result.keys() != reference.keys():
            raise ValueError(f"Key mismatch in {path}")
        for key, value in reference.items():
            check(value, result[key], f"{path}/{key}")
    elif isinstance(reference, list):
        if not isinstance(result, list) or len(result) != len(reference):
            raise ValueError(f"Length mismatch in {path}")
        for i, value in enumerate(reference):
            check(value, result[i], f"{path}/{i}")
    elif isinstance(reference, float):
        if result is None or not math.isclose(reference, result, abs_tol=2e-12, rel_tol=2e-12):
            raise ValueError(f"Numeric mismatch in {path}: {result} vs {reference}")
    elif result != reference:
        raise ValueError(f"Value mismatch in {path}: {result} vs {reference}")


def analyze(archive):
    settings = archive["settings"]
    modes = archive["modes"]
    metrics = archive["local_metrics"]
    questions = archive["questions"]
    records = archive["records"]
    key_errors = archive["key_errors"]
    types = settings["primary_contrasts"] + settings["secondary_contrasts"]
    names = (
        "summary", "paired_comparisons", "coverage_distributions",
        "coverage_damage_summary", "coverage_correlations", "seen_unseen_net_loss_gap",
        "proxy_discordance", "error_taxonomy",
    )
    outputs = {name: {} for name in names}
    examples = []
    for fold, data in archive["folds"].items():
        doc_losses = {}
        for name in names:
            outputs[name][fold] = {}
        for role in ROLES:
            rows = [{**questions[r["id"]], **r} for r in data["roles"][role]]
            n = len(rows)
            assert n == (216 if role == "test_unseen" else 432)
            assert n == len({r["id"] for r in rows})
            assert all((r["type"] == fold) == (role == "test_unseen") for r in rows)
            docs, document_indices, answer_draws = by_document(rows, settings["answer_statistics"])
            assert len(docs) == 108
            _, _, coverage_draws = by_document(rows, settings["coverage"])
            scores = {
                mode: np.array([exact_match(r["modes"][mode]["prediction"], r["gold"]) for r in rows])
                for mode in modes
            }
            native = scores["bf16"]
            x = np.array([r["coverage"] for r in rows])
            low = x < data["coverage_threshold"]
            all_ids = np.ones(n, dtype=bool)
            outputs["coverage_distributions"][fold][role] = {
                "n": n, "documents": len(docs), "mean": float(x.mean()),
                "median": float(np.median(x)), "quartiles": np.quantile(x, [0.25, 0.75]).tolist(),
                "low_count": count(low), "low_fraction": float(low.mean()),
            }
            score_by_mode, damage_by_mode, correlations_by_mode = {}, {}, {}
            doc_losses[role] = {}
            for mode, correct in scores.items():
                row_modes = [row["modes"][mode] for row in rows]
                counts = {
                    "n": n, "correct": count(correct), "accuracy": float(correct.mean()),
                    "truncated": sum(not r["eos_reached"] for r in row_modes),
                    "by_type": {
                        t: {"n": sum(r["type"] == t for r in rows),
                            "correct": sum(int(c) for r, c in zip(rows, correct) if r["type"] == t)}
                        for t in sorted({r["type"] for r in rows})
                    },
                    "damage": raw_counts(rows, all_ids, native, correct, x),
                }
                score_by_mode[mode] = counts
                if mode == "bf16":
                    continue
                values = {metric: np.array([r[metric] for r in row_modes]) for metric in metrics}
                counts.update({"mean_" + metric: float(v.mean()) for metric, v in values.items()})
                variant = data["physical_mapping"][mode]
                counts["mean_key_relative_l2"] = float(np.mean([key_errors[doc][variant] for doc in docs]))
                damaged = native & ~correct
                selected_low = (native & low)[coverage_draws]
                selected_other = (native & ~low)[coverage_draws]
                damage_drawn = damaged[coverage_draws]
                risk_samples = ratio_bulk((damage_drawn & selected_low).sum(axis=1), selected_low.sum(axis=1))
                risk_samples -= ratio_bulk((damage_drawn & selected_other).sum(axis=1), selected_other.sum(axis=1))
                damage_groups = {name: raw_counts(rows, mask, native, correct, x)
                                 for name, mask in (("all", all_ids), ("low", low), ("other", ~low))}
                risks = [damage_groups[group]["conditional_damage_rate"] for group in ("low", "other")]
                damage_groups["damage_gap"] = {
                    "low_minus_other": risks[0] - risks[1] if None not in risks else None,
                    **interval(risk_samples),
                }
                damage_by_mode[mode] = damage_groups
                correlations_by_mode[mode] = {
                    metric: detailed_associations(rows, x, v, native if metric == "damage" else all_ids, coverage_draws)
                    for metric, v in {"damage": damaged, **values}.items()
                }
                loss = native.astype(int) - correct.astype(int)
                doc_losses[role][mode] = loss[document_indices].mean(axis=1)
            outputs["summary"][fold][role] = {"documents": len(docs), "questions": n, "modes": score_by_mode}
            outputs["coverage_damage_summary"][fold][role] = damage_by_mode
            outputs["coverage_correlations"][fold][role] = correlations_by_mode
            paired = {}
            for before, after in types:
                delta = scores[after].astype(int) - scores[before].astype(int)
                paired[f"{before} -> {after}"] = {
                    "n": n, "documents": len(docs), "repaired": count(delta > 0), "damaged": count(delta < 0),
                    "accuracy_difference": float(delta.mean()),
                    **interval(delta[answer_draws].mean(axis=1)),
                }
            outputs["paired_comparisons"][fold][role] = paired
            outputs["proxy_discordance"][fold][role] = {
                mode: compare_proxy(rows, scores, mode) for mode in COMPARATORS
            }
            outputs["error_taxonomy"][fold][role] = {
                mode: dict(Counter(
                    classify_error(r["modes"][mode]["prediction"], r, records[r["document_id"]])
                    for r, correct in zip(rows, scores[mode]) if not correct
                ))
                for mode in modes
            }
            if role == "test_unseen":
                by_id = {r["id"]: r for r in rows}
                for case in (c for c in archive["cases"] if c["fold"] == fold):
                    row = by_id[case["id"]]
                    matched = {r["record_id"]: r for r in records[row["document_id"]]}
                    examples.append({
                        **case, **row,
                        "target_record": matched[row["target_record_id"]],
                        "foil_record": matched.get(row["foil_record_id"]),
                    })
        seed_settings = settings["answer_statistics"]
        resampled = np.random.default_rng(seed_settings["seed"]).integers(
            0, len(docs), (seed_settings["bootstrap_repetitions"], len(docs))
        )
        for mode in modes[1:]:
            diff = doc_losses["test_unseen"][mode] - doc_losses["test_seen"][mode]
            outputs["seen_unseen_net_loss_gap"][fold][mode] = {
                "unseen_minus_seen_net_accuracy_loss": float(diff.mean()),
                **interval(diff[resampled].mean(axis=1)),
            }
    outputs["calibration_reductions"] = {
        fold: {
            mode: 1 - row["final_objective"] / row["initial_objective"]
            for mode, row in training.items()
        }
        for fold, training in archive["calibration"].items()
    }
    check(archive["expected"], outputs)
    return {"verified": True, **outputs, "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write full recomputed statistics and cases to this JSON path.")
    args = parser.parse_args()
    raw = (HERE / "frozen_evidence.json.gz").read_bytes()
    expected = (HERE / "frozen_evidence.sha256").read_text(encoding="ascii").strip()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Evidence archive differs from the recorded SHA-256")
    archive = json.loads(gzip.decompress(raw))
    assert archive["schema_version"] == 1
    result = analyze(archive)
    print("Verified archived-result reproduction, including original document-bootstrap intervals.")
    print("Fold / role                 " + " ".join(f"{mode:>9}" for mode in archive["modes"]))
    for fold in ("factual", "numerical", "distractor"):
        for role in ROLES:
            entry = result["summary"][fold][role]
            cells = [f"{entry['modes'][m]['correct']}/{entry['questions']}" for m in archive["modes"]]
            print(f"{fold + '/' + role:27} " + " ".join(f"{cell:>9}" for cell in cells))
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
        print(args.output)


if __name__ == "__main__":
    main()
