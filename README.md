# Robust Key-Cache Quantization for Unseen Query Types

Zeyu Heng, Veronica Sun, and Kevin Ma · University of Michigan · MATH 559

Can a rotation learned on two kinds of retrieval questions preserve answer accuracy when a language model encounters a third? We study this question in Qwen2.5-3B-Instruct using a synthetic retrieval benchmark. An orthogonal change of coordinates preserves query–key dot products in exact arithmetic, but the choice of coordinates changes the errors introduced by 4-bit quantization. We fit one rotation per attention layer and key/value head, quantize keys in groups of 32, and keep values in BF16. [Read the study guide](START_HERE.md)

## Papers

- [Conference version (PDF, 4 pages)](papers/conference.pdf) — *Robust Key-Cache Quantization for Unseen Query Types*. A concise account of the method and held-out retrieval results.
- [Extended version (PDF, 8 pages)](papers/extended.pdf) — *Robust Key-Cache Quantization for Unseen Query Types: Geometry, Statistical Evaluation, and Systems Analysis*. Includes the geometric derivation, paired comparisons, error analysis, and implementation details.

The extended paper uses the original experiment paths on page 7. In this repository, use [`artifacts/repro/reproduce.py`](artifacts/repro/reproduce.py) to recompute the tables and [`artifacts/inference/replay.py`](artifacts/inference/replay.py) to replay inference.

## Held-out retrieval accuracy

Each row holds one question type out of calibration. The entries count exact matches out of 216 held-out questions from 108 test documents. All three folds use the same test documents.

| Held-out type | BF16 reference | No rotation | Fixed Hadamard | Learned average loss | Learned worst-type loss | Learned geometric loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Factual | 212 | 147 | 138 | 195 | 186 | 204 |
| Numerical | 215 | 195 | 178 | 209 | 205 | 210 |
| Distractor | 190 | 130 | 120 | 168 | 173 | 168 |

Across these nine comparisons, the learned rotations improved accuracy by **12.50 to 30.56 percentage points** over fixed Hadamard. For factual retrieval, the geometric loss recovered 18 more answers on net than the worst-type loss. On distractor questions, the geometric and average losses both scored 168, yet switching between them repaired 24 answers and damaged 24 others. The paired analysis resamples whole documents. [Paired comparisons and intervals](results/step6_test_20261203_130944/comparisons.md) · [20 annotated cases](results/step7_analysis_20261203_234342/cases.md)

## Reproduce the results

**Verify the dataset, checkpoints, and fold membership.** From the repository root, run the following with Python 3.11 or newer. This check uses the standard library and requires no model download.

```sh
python3 artifacts/inference/replay.py verify
```

**Recompute the tables on CPU.** Use Python 3.12–3.14. The script verifies the evidence checksum, scores the saved answers, recomputes the paired intervals and diagnostics, and checks them against the archived results. Choose a new filename for each output. [CPU reproduction guide](artifacts/repro/README.md)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r artifacts/repro/requirements.txt
python artifacts/repro/reproduce.py --output reproduced_results.json
```

**Generate new answers on GPU.** The replay uses the included rotation matrices, coverage bases, prompts, and evaluation schedule. It requires a BF16-capable CUDA GPU and a separate download of the pinned Qwen model. The inference guide provides the model revision, environment, and run command. Refitting the rotations from scratch additionally requires the original staged activations and training layout. [GPU replay guide](artifacts/inference/README.md) · [Calibration source](calibration_source/README.md)

## Repository guide

| Directory | Contents |
| --- | --- |
| [artifacts/inference/data/formal_v1](artifacts/inference/data/formal_v1/) | Synthetic retrieval documents, questions, fold definitions, manifest, and a worked example |
| [artifacts/inference/checkpoints](artifacts/inference/checkpoints/) | Frozen rotations and query-coverage bases in safetensors format |
| [artifacts/inference](artifacts/inference/) | Portable replay entry point, inference code, model manifest, and frozen plan |
| [artifacts/repro](artifacts/repro/) | Compressed question-level evidence and CPU analysis |
| [calibration_source](calibration_source/) | Historical data generation, capture and fitting scripts, configurations, and checksums |
| [docs](docs/) | Experimental protocols, baselines, rotation learning, and geometric loss |
| [results](results/) | Stage reports, final test counts, paired comparisons, and case analyses |
| [figures](figures/) | Transfer and diagnostic figures from the experiment |
