# Paired validation outcomes and propagation diagnostics

This analysis retained the existing configurations and matrices, verified the protected inventory, and used no final test questions.

## Findings

1. In the factual fold, switching from Identity to Hadamard repaired 26 answers and damaged 51 (net −25). In numerical, Worst-type repaired 54 and damaged 32 relative to Hadamard (net +22). In distractor, Average repaired 40 and damaged 43 (net −3).
2. For the numerical fold, Worst-type gained 1, 7 and 14 answers over Hadamard on short, medium and long documents respectively (72 questions per stratum). This descriptive pattern played no role in tuning.
3. Fixed-tensor local output error was about 0.118 for Hadamard versus 0.164 for Identity. Across the three folds, late-layer trajectory deviations were 0.424/0.394/0.396 for Hadamard and 0.346/0.329/0.328 for Identity. Trajectories include earlier hidden-state changes and rounding.
4. In factual/numerical/distractor folds, answer NLL was 0.305/0.564/0.258 for Identity, 1.679/2.530/1.361 for Hadamard and 0.937/1.133/0.993 for Worst-type. Lower local errors under Hadamard coincided with lower gold-answer likelihood on this calibration subset.
5. Worst-type had local output error around 0.122–0.123, above Hadamard's 0.118 in each fold, yet improved answer NLL. Late-layer deviation was also higher in the first two folds. Associations with NLL varied by fold and method, with only nine independent documents.

Average local score loss on sampled features only partially explains generated answers. Trajectory deviation and answer likelihood add diagnostic evidence. No causal mechanism was isolated, and no test data, refitting or new selection was used.

## Paired analysis of existing validation results

Each fold contributes 216 permitted validation questions. A repair changes an incorrect answer to correct. Damage is the reverse transition.

| Excluded type | Before → after | Both correct | Repaired | Damaged | Both wrong | Net additional correct |
|---|---|---|---|---|---|---|
| factual | identity -> hadamard | 116 | 26 | 51 | 23 | -25 |
| factual | hadamard -> average | 142 | 0 | 0 | 74 | 0 |
| factual | hadamard -> worst | 105 | 42 | 37 | 32 | 5 |
| factual | identity -> worst | 134 | 13 | 33 | 36 | -20 |
| numerical | identity -> hadamard | 85 | 44 | 53 | 34 | -9 |
| numerical | hadamard -> average | 129 | 0 | 0 | 87 | 0 |
| numerical | hadamard -> worst | 97 | 54 | 32 | 33 | 22 |
| numerical | identity -> worst | 100 | 51 | 38 | 27 | 13 |
| distractor | identity -> hadamard | 121 | 34 | 48 | 13 | -14 |
| distractor | hadamard -> average | 112 | 40 | 43 | 21 | -3 |
| distractor | hadamard -> worst | 119 | 37 | 36 | 24 | 1 |
| distractor | identity -> worst | 125 | 31 | 44 | 16 | -13 |

The historical paired_questions.json, paired_groups.json and existing_layer_errors.json retained individual outcomes, groups and layer errors. Folds were analyzed separately.

### Question-type and document-length strata

| Excluded type | Contrast | Group | Repaired | Damaged | Net change |
|---|---|---|---|---|---|
| factual | identity → hadamard | type=numerical | 8 | 23 | -15 |
| factual | identity → hadamard | length=short | 7 | 15 | -8 |
| factual | identity → hadamard | type=distractor | 18 | 28 | -10 |
| factual | identity → hadamard | length=medium | 8 | 12 | -4 |
| factual | identity → hadamard | length=long | 11 | 24 | -13 |
| factual | hadamard → worst | type=numerical | 18 | 13 | 5 |
| factual | hadamard → worst | length=short | 13 | 14 | -1 |
| factual | hadamard → worst | type=distractor | 24 | 24 | 0 |
| factual | hadamard → worst | length=medium | 11 | 7 | 4 |
| factual | hadamard → worst | length=long | 18 | 16 | 2 |
| numerical | identity → hadamard | type=factual | 26 | 25 | 1 |
| numerical | identity → hadamard | length=short | 12 | 18 | -6 |
| numerical | identity → hadamard | type=distractor | 18 | 28 | -10 |
| numerical | identity → hadamard | length=medium | 16 | 14 | 2 |
| numerical | identity → hadamard | length=long | 16 | 21 | -5 |
| numerical | hadamard → worst | type=factual | 29 | 13 | 16 |
| numerical | hadamard → worst | length=short | 11 | 10 | 1 |
| numerical | hadamard → worst | type=distractor | 25 | 19 | 6 |
| numerical | hadamard → worst | length=medium | 17 | 10 | 7 |
| numerical | hadamard → worst | length=long | 26 | 12 | 14 |
| distractor | identity → hadamard | type=factual | 26 | 25 | 1 |
| distractor | identity → hadamard | length=short | 11 | 11 | 0 |
| distractor | identity → hadamard | type=numerical | 8 | 23 | -15 |
| distractor | identity → hadamard | length=medium | 12 | 12 | 0 |
| distractor | identity → hadamard | length=long | 11 | 25 | -14 |
| distractor | hadamard → worst | type=factual | 23 | 15 | 8 |
| distractor | hadamard → worst | length=short | 10 | 11 | -1 |
| distractor | hadamard → worst | type=numerical | 14 | 21 | -7 |
| distractor | hadamard → worst | length=medium | 9 | 7 | 2 |
| distractor | hadamard → worst | length=long | 18 | 18 | 0 |

## Propagation diagnostics on a fixed calibration subset

Per fold, select nine calibration documents and 36 permitted questions by domain, length, position Latin square and sorted ID. Across methods this produced 540 generations with teacher-forced evaluations. The documents had already contributed to calibration.

Observe the last question token and last prompt token, deduplicated, in 36 layers. Local FP32 replay fixes native Q/K/V. Propagated deviation compares actual eager BF16 trajectories with the BF16 reference, combining upstream changes, rounding and current quantization.

Teacher-force the first registered gold answer as continuation tokens, excluding EOS. NLL averages negative log likelihood per token. First margin subtracts the best competing logit from the first gold token's logit. Evidence attention measures probability mass on the recorded evidence span, averaged over observed rows, heads and layers.

| Excluded type | Method | Correct / 36 | Answer NLL | Local score error | Local output error | Early-layer propagated output deviation | Late-layer propagated output deviation | Change in attention mass on evidence |
|---|---|---|---|---|---|---|---|---|
| factual | bf16 | 33/36 | 0.1427 | Reference | Reference | Reference | Reference | Reference |
| factual | identity | 31/36 | 0.3053 | 0.0504 | 0.1636 | 0.6423 | 0.3459 | -0.0026 |
| factual | hadamard | 20/36 | 1.6790 | 0.0384 | 0.1180 | 0.6414 | 0.4244 | -0.0031 |
| factual | average | 20/36 | 1.6790 | 0.0384 | 0.1180 | 0.6414 | 0.4244 | -0.0031 |
| factual | worst | 26/36 | 0.9371 | 0.0384 | 0.1228 | 0.6815 | 0.4502 | -0.0020 |
| numerical | bf16 | 32/36 | 0.1690 | Reference | Reference | Reference | Reference | Reference |
| numerical | identity | 27/36 | 0.5637 | 0.0499 | 0.1639 | 0.6405 | 0.3291 | -0.0018 |
| numerical | hadamard | 17/36 | 2.5299 | 0.0381 | 0.1184 | 0.6428 | 0.3940 | -0.0027 |
| numerical | average | 17/36 | 2.5299 | 0.0381 | 0.1184 | 0.6428 | 0.3940 | -0.0027 |
| numerical | worst | 23/36 | 1.1333 | 0.0380 | 0.1231 | 0.6505 | 0.4020 | -0.0024 |
| distractor | bf16 | 35/36 | 0.0262 | Reference | Reference | Reference | Reference | Reference |
| distractor | identity | 32/36 | 0.2584 | 0.0503 | 0.1638 | 0.6449 | 0.3278 | -0.0022 |
| distractor | hadamard | 25/36 | 1.3609 | 0.0384 | 0.1185 | 0.6452 | 0.3958 | -0.0019 |
| distractor | average | 28/36 | 1.2068 | 0.0381 | 0.1235 | 0.6921 | 0.4509 | -0.0030 |
| distractor | worst | 26/36 | 0.9925 | 0.0382 | 0.1219 | 0.6454 | 0.3847 | -0.0028 |

Early layers are 0–11 and late layers 24–35. Report mean relative output L2 and changes in evidence probability mass from BF16.

### Descriptive associations with increased gold-answer NLL

| Excluded type | Method | Local scores | Local output | Early propagation | Late propagation | Change in evidence attention |
|---|---|---|---|---|---|---|
| factual | identity | +0.115 | +0.024 | -0.028 | +0.710 | -0.174 |
| factual | hadamard | -0.175 | -0.217 | +0.084 | +0.282 | -0.411 |
| factual | average | -0.175 | -0.217 | +0.084 | +0.282 | -0.411 |
| factual | worst | -0.164 | -0.400 | +0.200 | +0.471 | -0.476 |
| numerical | identity | +0.242 | +0.191 | +0.055 | +0.592 | -0.094 |
| numerical | hadamard | +0.156 | -0.197 | +0.289 | +0.481 | -0.406 |
| numerical | average | +0.156 | -0.197 | +0.289 | +0.481 | -0.406 |
| numerical | worst | -0.087 | +0.244 | +0.077 | +0.498 | -0.273 |
| distractor | identity | -0.043 | +0.262 | +0.058 | +0.036 | +0.202 |
| distractor | hadamard | -0.115 | -0.115 | +0.381 | +0.351 | -0.141 |
| distractor | average | -0.215 | +0.042 | +0.226 | +0.040 | -0.251 |
| distractor | worst | -0.032 | -0.035 | +0.111 | +0.151 | -0.418 |

Pearson correlations use 36 questions per method/fold across nine independent documents. These descriptive calibration statistics were excluded from significance testing and tuning.

The historical run also plotted local and propagated deviations by layer.

## Scope and audit

Readback verified 540 predictions, 31,104 layer records and 269 original digests. Only permitted calibration and validation questions were used.
These observational diagnostics used no layer ablations or repair interventions, so they cannot locate a causal layer.
