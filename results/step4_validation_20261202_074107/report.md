# Identity and fixed Hadamard key-quantization baselines

The run retained all 324 questions across 54 validation documents. It used no test data.

Hadamard 4-bit improved accuracy by 35.19 pp over Identity 4-bit and scored 58.64 pp below BF16.

Rotated BF16 produced different tokens on two questions, illustrating the effect of BF16 rounding.

Both 2-bit settings scored zero. The resulting zero-width paired interval reflects an accuracy floor for this quantizer.

## Generated answer accuracy

| Setting | Correct | Accuracy | Same output tokens as BF16 |
|---|---:|---:|---:|
| bf16 | 306/324 | 94.44% | 324/324 |
| hadamard_bf16 | 304/324 | 93.83% | 322/324 |
| identity_int4 | 2/324 | 0.62% | 2/324 |
| hadamard_int4 | 116/324 | 35.80% | 105/324 |
| identity_int2 | 0/324 | 0.00% | 0/324 |
| hadamard_int2 | 0/324 | 0.00% | 0/324 |

### Results by question type

| Setting | factual | numerical | distractor | Reached generation limit |
|---|---:|---:|---:|---:|
| bf16 | 104/108 | 107/108 | 95/108 | 0 |
| hadamard_bf16 | 104/108 | 107/108 | 93/108 | 0 |
| identity_int4 | 2/108 | 0/108 | 0/108 | 33 |
| hadamard_int4 | 41/108 | 44/108 | 31/108 | 3 |
| identity_int2 | 0/108 | 0/108 | 0/108 | 265 |
| hadamard_int2 | 0/108 | 0/108 | 0/108 | 237 |

## Local errors

FP32 replay used fixed native Q/K/V. Means weight question/layer records equally for attention and document/layer records equally for keys. Rotate reconstructed keys back before comparison.

| Setting | Relative key L2 | Relative attention-score L2 | Relative attention-output L2 | Relative output L2 from quantization alone |
|---|---:|---:|---:|---:|
| hadamard_bf16 | 0.166% | 0.118% | 0.313% | 0.000% |
| identity_int4 | 15.970% | 7.825% | 25.517% | 25.517% |
| hadamard_int4 | 9.722% | 4.857% | 14.753% | 14.747% |
| identity_int2 | 77.400% | 38.367% | 100.635% | 100.635% |
| hadamard_int2 | 48.619% | 24.816% | 68.498% | 68.499% |

## Paired comparisons at equal bit width

The analysis used 10,000 paired document bootstrap draws.

- At 4 bits, Hadamard minus Identity gained 35.19 pp (95% interval 29.94 to 40.74). Only Hadamard was correct on 115 questions, and only Identity on one.
- At 2 bits, the difference was 0.00 pp (95% interval 0.00 to 0.00). Neither method produced a unique correct answer.

## Permitted validation questions by fold

Each row covers 216 questions of the two permitted types. All folds reuse the fixed-baseline predictions applicable to their frozen ID lists.

| Held-out type | BF16 | H-BF16 | Identity 4-bit | H 4-bit | Identity 2-bit | H 2-bit |
|---|---:|---:|---:|---:|---:|---:|
| factual | 202/216 | 200/216 | 0/216 | 75/216 | 0/216 | 0/216 |
| numerical | 199/216 | 197/216 | 2/216 | 72/216 | 0/216 | 0/216 |
| distractor | 211/216 | 211/216 | 2/216 | 85/216 | 0/216 | 0/216 |

## Evaluation details

- Prefill each document once in BF16, then build every mode from the same prefix. Quantize each suffix and generated key once before insertion.
- Use one range per 128-channel key in each token and physical KV head. Use 4 or 16 equally spaced levels, FP32 scale/minimum, nearest-even rounding and BF16 reconstruction.
- Apply the fixed normalized Sylvester Hadamard to Q and K after RoPE. This stage used no training, calibration search or clipping adjustment.
- This simulated quantizer stores reconstructed BF16 values. The run measured numerical effects and answer accuracy.
- Local replay fixes Q/K/V. Full token generation also includes interlayer propagation.
- Use the combined validation results to describe fixed baselines. Fold-specific selection is restricted to the fold's permitted IDs.
- All 538 generations reaching the length cap without EOS were retained and scored.
- All 69,984 layer-level prefix checks passed, along with frozen-data, scoring and record-completeness audits.

## Files in the original run

- predictions.jsonl stored answers, tokens, scores and first-step logit differences.
- key_errors.jsonl and local_errors.jsonl stored document/layer key errors and question/layer attention errors.
- comparison_summary.json contained type, length and fold statistics with paired intervals.
- prefix_fingerprints.json and selection.json bound the shared cache and selected IDs.
- config.json, sources and environment.json recorded the configuration, source and environment.
- audit.json and artifact_checksums.json recorded validation and file integrity.

## Readback and plots

All 1,944 token sequences decoded to the saved outputs, stop flags matched and independent rescoring agreed with both summaries. Fourteen tests and 144 independent NumPy checks on development keys passed. The original digest inventory included plots, audits and source.

The validation tables above contain the results used in the original baseline figure.

[Quantization formula and historical reproduction protocol](../../docs/KEY_BASELINES.md)
