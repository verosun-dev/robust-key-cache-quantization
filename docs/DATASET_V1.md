# Synthetic retrieval dataset and frozen splits

This controlled synthetic retrieval benchmark asks whether a key-cache rotation transfers between query types on the same document. Its scope is exact retrieval from generated registers.

The release data live in [the frozen dataset directory](../artifacts/inference/data/formal_v1/). The generator seed was 55920261201.

## Split sizes and uses

| Split | Documents | Questions | Questions per type | Purpose |
|---|---:|---:|---:|---|
| development | 27 | 162 | 54 | Independent development checks for the code, prompts and execution |
| calibration | 108 | 648 | 216 | Fit rotations on the two permitted question types for this fold |
| validation | 54 | 324 | 108 | Select settings using the two permitted validation types |
| test | 108 | 648 | 216 | Final evaluation after all method choices |

The three formal splits contain 270 documents and 1,620 questions. Each document has two factual, two numerical and two distractor questions.

The initial smoke questions and the development set are separate from formal fitting and evaluation.

## Retrieval tasks

The documents are in English. Entity identifiers are generated eight-letter names, people are synthetic name combinations, and numbers are six-digit integers. The source records determine all answers. Model performance played no role in question selection.

The three domains are project funding registers, shipment insurance registers and observing-station sampling registers.

| Type | Retrieval target | Design |
|---|---|---|
| factual | An entity's coordinator or contact | The target name differs from every other name in at least three character positions |
| numerical | An exact number for the same distinguishable entity | Six-digit integer lookup without arithmetic |
| distractor | The contact for an entity with a near-identical name in the register | Another entity differs by one character and has a different answer |

Factual and distractor questions share templates and answer formats. The held-out types test related retrieval tasks.

Each document has six questions. The full document comes before the question. The builder verifies that all six token sequences share a prefix containing the entire document.

## Document lengths and target positions

Sampling balances 27 strata from three domains, three lengths and three target-block positions. Each stratum has four calibration, two validation, four test and one development document.

- Target body lengths are approximately 384, 896 and 1,536 tokens under the pinned Qwen tokenizer.
- Additional same-domain records supply length without truncating the document, target or question.
- A prespecified bound allows a single additional record to overshoot the target.
- A four-record target block appears early, centrally or late, with randomized within-block order.
- Position labels describe the block, so individual evidence spans can cross a third-of-document boundary.
- Record roles and foil labels exist only in evaluation metadata.

Splits share templates and vocabulary. The transfer question concerns new documents and entities in the same domains and language.

## Leave-one-type-out folds

The three frozen membership lists are in [folds](../artifacts/inference/data/formal_v1/folds/).

| Fold | Fitting and validation types | Primary test type |
|---|---|---|
| holdout_factual | numerical、distractor | factual |
| holdout_numerical | factual、distractor | numerical |
| holdout_distractor | factual、numerical | distractor |

Each fold has 432 fitting questions, 216 validation questions and 216 held-out test questions, plus 432 seen-type questions on the same test documents.

All questions on a document stay in its document split. The held-out question type is excluded from that fold's fitting and validation. The document still contains the underlying facts.

The folds share document splits. Fix methods and selection rules for all folds before evaluating any test fold.

## Scoring and uncertainty

Apply Unicode NFKC, case folding, whitespace normalization and trimming of surrounding terminal punctuation before comparing the complete output to the prespecified answers. All scoring is deterministic.

Report accuracy for each held-out type and the difference from native BF16. Match documents, questions, prompts, decoding, quantizer settings and fitting budgets across the relevant methods. Weight permitted types equally.

Resample documents with replacement using the same draw across methods. The six questions in a document are correlated. Include every fixed question in the primary endpoint and report BF16-correct conditional analyses separately.

## Record schema

Records include domain, length, block position, target entity, evidence, answer character spans, foils, token counts, prompt hashes and the common-prefix hash.

These fields map activations to questions and evidence. Convert Python character offsets to token positions using the tokenizer offset mapping.

## Integrity and regeneration

The manifest records SHA-256 digests for data, folds, configuration, development checks and generator/audit source snapshots. A separate file binds the manifest.

The historical dataset manifest digest was

`9818541ddc4a743861addb1120ead879d539f56d4f71eb469ef435835a9f382c`

The [English release manifest](../artifacts/inference/README.md#english-release-and-experiment-provenance) records the translated development preview and report labels. The builder writes only to a new directory. Changes to questions, splits or templates require a new version. A digest detects changes.

Audit a dataset in the original experiment layout with

```powershell
& './.venv/Scripts/python.exe' -u scripts/audit_dataset.py
& './.venv/Scripts/python.exe' -m pytest tests/test_dataset_protocol.py -q
```

Regenerate into a new directory with

```powershell
& './.venv/Scripts/python.exe' -u scripts/build_dataset.py --output tmp/my_dataset_rebuild
```

Compare manifests and digests. Reproducing the same bytes requires matching code, configuration, seed, tokenizer and environment. In a full checkout, place the archived source snapshots under the expected scripts directory.

Select training data for a fold with

```python
from scripts.dataset_protocol import load_fold

fit_docs = load_fold("data/formal_v1", "numerical", "fit")
val_docs = load_fold("data/formal_v1", "numerical", "validation")
# The selected documents contain only fitting questions for this fold.
```

Test selection requires an explicit allow_test=True argument.

## Development preflight

The frozen preflight includes one document from each domain/length combination, with three documents per target position and one question per type per document (27 questions).

```powershell
& './.venv/Scripts/python.exe' -u scripts/run_baseline.py --config data/formal_v1/preflight_config.json
```

The preflight checks execution, answerability and memory use. Results go to a separate directory to preserve the dataset.

The BF16 model scored 27/27 (9/9 per type), with identical generated tokens in two runs. Peak allocated/reserved memory was approximately 6.28/6.74 GiB. [Development report](../results/step2_dev_preflight_20261201_235645/report.md)

Static audits and six leakage/scoring tests passed. A second full build matched the original frozen files byte for byte. Step 2 accessed test data only for generation and structural and tokenizer checks.

Step 4 subsequently evaluated fixed baselines on all 54 validation documents (324 questions), reporting each fold's 216 permitted questions separately. [Baseline protocol](KEY_BASELINES.md)
