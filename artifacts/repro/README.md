# Reproducing the paper's reported results

This directory is a standalone CPU artifact for the two MATH 559 papers. It recomputes results from archived per-question model outputs and frozen diagnostics. The only dependencies are NumPy and SciPy. The artifact runs without the original experiment directory, model weights, CUDA, PyTorch, network access after dependencies are installed, or an account.

From this directory, using Python 3.12–3.14 with a virtual environment activated:

```sh
python -m pip install -r requirements.txt
python reproduce.py --output reproduced_results.json
```

The command verifies the evidence archive checksum, independently scores the decoded answers against the frozen ground truth, and prints the six-method answer table for both test roles of all three folds. The optional output path must be new. The JSON includes answer accuracy and conditional damage, all recorded paired contrasts and their original percentile intervals, local error means, coverage distributions and conditional damage, coverage-risk differences, raw and adjusted correlations, the matched unseen-versus-seen accuracy loss, cross-tabs of local error and correctness, calibration objective reductions, and the published case data. Reproduction compares every reported number in these quantities with the original summaries and fails on a discrepancy beyond floating-point tolerance.

`frozen_evidence.json.gz` retains the questions, answer references, record fields, decoded predictions, question coverage and local errors, per-document means of layer-wise Key error, fit endpoint scalars, and plan settings needed to reproduce those statistics. The case rows link observable output strings to target and distractor records. The case categories and their selection are post-test descriptions. The quantities inside the archive are grouped by the original fold and test role. The folds share test documents.

The paired analysis uses 2,000 draws of whole documents with replacement and seed 55957. Coverage analyses use seed 55956. The same documents are resampled across methods within a contrast. Rank and adjustment calculations are redone within every draw. Undefined correlation or risk-difference draws are omitted with the valid count recorded. The script checks the intervals already present in the frozen results. It does not use this artifact to choose matrices or thresholds.

## Provenance

`frozen_evidence.sha256` identifies the compressed release artifact. The `source_sha256` field inside the archive records project-relative names and SHA-256 hashes for its 135 source files. To inspect that inventory, run this command from the artifact directory:

```sh
python -c "import gzip,json; print(json.dumps(json.load(gzip.open('frozen_evidence.json.gz', 'rt', encoding='utf-8'))['source_sha256'], indent=2))"
```

In the full experiment checkout, `python artifacts/repro/export_frozen.py` rebuilds the compact archive from the original Step 5–7 files and frozen dataset. The exporter checks document and summary digests against the Step 6 ledger and checks the test split against the dataset manifest. It writes only the two evidence files in this artifact directory.

| Provenance item | Identifier |
| --- | --- |
| Original experiment dataset v1 manifest SHA-256 | `9818541ddc4a743861addb1120ead879d539f56d4f71eb469ef435835a9f382c` |
| Frozen Step 6 evaluation plan SHA-256 | `77c5bbaf0716b9e9d5b6967eee077fa3792390e3a75554de0162342cf1014588` |
| Evaluation settings | 4-bit Key quantization, group size 32, BF16 Values |
| Qwen2.5-3B-Instruct revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |

## Full model reruns

The CPU artifact starts at saved model outputs. A full rerun also needs model loading, Q/K/V capture, fit matrices, calibration subspaces, and generation. The historical split, optimizer and evaluation source code live in the full project tree. The original run used CUDA PyTorch 2.12.1+cu132, Transformers 4.57.6, and greedy eager attention on an RTX 5060 Laptop GPU. The original execution, preflight, and preservation manifests bind historical SHA-256 digests and absolute paths on that host. A rerun on another machine requires creating fresh location-specific manifests or an explicit relocation tool. The compact archive alone does not provide a portable training or inference run and does not include model weights, learned weights, or cached activations.
