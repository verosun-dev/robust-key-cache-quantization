# Development group-size check and first-generation rotation fitting

The December 2, 2026 run used development and permitted calibration/validation data. It added no 2-bit runs.

Development fixed the quantizer at 4-bit/group-32. Average retained Hadamard in two folds and reduced calibration loss but lost three validation answers in the third. Worst-type gained over Hadamard in all three point estimates. Only the numerical-holdout fold's interval excluded zero, and its contrast with Identity still included zero.

Hadamard produced smaller key and local attention errors than Identity yet lower answer accuracy in all three folds. These rankings motivate the subsequent diagnostics.

## Development group-size check

BF16 and rotated BF16 both scored 27/27 across nine documents. All modes used the same native prefix and BF16 values.

| Group size | Coordinates | Correct | Relative key L2 | Relative score L2 | Relative attention-output L2 | attention TV |
|---|---|---|---|---|---|---|
| 32 | identity | 23/27 | 0.095687 | 0.049381 | 0.148957 | 0.090461 |
| 32 | hadamard | 23/27 | 0.076547 | 0.037794 | 0.118053 | 0.070537 |
| 64 | identity | 12/27 | 0.127947 | 0.058048 | 0.186750 | 0.109371 |
| 64 | hadamard | 14/27 | 0.086356 | 0.042803 | 0.129596 | 0.077824 |
| 128 | identity | 1/27 | 0.159613 | 0.077371 | 0.249522 | 0.145522 |
| 128 | hadamard | 11/27 | 0.097196 | 0.048013 | 0.147114 | 0.088912 |

Prespecified selection ranked mean Identity/Hadamard accuracy, then attention-output error, then metadata cost. The development data selected group size 32.

| Group size | 128-dimensional key payload | FP32 scale/min metadata | Total bytes | Effective bits per element | Theoretical key compression factor |
|---|---|---|---|---|---|
| 32 | 64 | 32 | 96 | 6.0 | 2.667 |
| 64 | 64 | 16 | 80 | 5.0 | 3.200 |
| 128 | 64 | 8 | 72 | 4.5 | 3.556 |

With two FP32 metadata values per group, group-32 metadata adds 50% of the 4-bit key payload. Theoretical joint KV compression is 1.455× with BF16 values. Each rotation set adds 4.5 MiB shared across tokens. These are storage estimates for a potential packed implementation.

The old group-128 Hadamard scored 9/27 and the contiguous per-head implementation 11/27, with six token sequences differing. Six single-token query elements differed after BF16 rounding across layouts. Prefix fingerprints and same-input quantization formulas agreed. Within the new protocol all 216 repeated outputs matched. The initial layout-equality assertion and subsequent successful rerun were recorded.

## Fitting pilot

Fit on three development documents/six questions and evaluate on six separate documents/12 questions, excluding numerical types. Both methods share Hadamard, batch order, learning rate and 64 updates.

| Method | Development answers correct | Accuracy |
|---|---|---|
| bf16 | 12/12 | 100.00% |
| identity | 10/12 | 83.33% |
| hadamard | 11/12 | 91.67% |
| average | 9/12 | 75.00% |
| worst | 9/12 | 75.00% |

Average reduced hard loss 0.174% and Worst-type 1.075%, both selecting step eight. Residuals were below 1e-6 and updates were nonzero. Both scored below fixed Hadamard on answers. Later losses rose. The settings remained frozen.

## Full folds on permitted types

Each fold fit 432 questions in 108 documents and validated on 216 questions in 54 other documents. The fold label names the type excluded from both stages. Each fit began from Hadamard.

| Held-out type | BF16 | Original coordinates | Fixed Hadamard | Average objective | Worst-type objective |
|---|---|---|---|---|---|
| factual | 202/216 (93.52%) | 167/216 (77.31%) | 142/216 (65.74%) | 142/216 (65.74%) | 147/216 (68.06%) |
| numerical | 199/216 (92.13%) | 138/216 (63.89%) | 129/216 (59.72%) | 129/216 (59.72%) | 151/216 (69.91%) |
| distractor | 211/216 (97.69%) | 169/216 (78.24%) | 155/216 (71.76%) | 152/216 (70.37%) | 156/216 (72.22%) |

### Calibration and orthogonality

| Held-out type | Objective | Selected step | Initial hard objective | Selected hard objective | Relative decrease | Maximum elementwise orthogonality residual |
|---|---|---|---|---|---|---|
| factual | average | 0 | 0.00214198 | 0.00214198 | 0.000% | 3.42e-08 |
| factual | worst | 88 | 0.00215862 | 0.00214286 | 0.730% | 4.85e-07 |
| numerical | average | 0 | 0.00215751 | 0.00215751 | 0.000% | 3.42e-08 |
| numerical | worst | 104 | 0.00215862 | 0.00214041 | 0.844% | 4.88e-07 |
| distractor | average | 24 | 0.00214086 | 0.00211125 | 1.383% | 5.35e-07 |
| distractor | worst | 40 | 0.00215639 | 0.00215012 | 0.291% | 5.29e-07 |

Run 128 Adam updates with positive-diagonal QR. Evaluate hard quantization every eight steps plus step zero, giving 17 candidate checkpoints and one independent recheck. Select only by hard calibration loss.

Two of six fits returned Hadamard after all updates (Average in the factual and numerical holdouts). Their generated tokens matched the fixed Hadamard control.

Cross-evaluate both average and maximum type losses for the selected matrices so that the two training objectives can be compared on common metrics.

| Held-out type | Method | Loss by calibration type | Average loss | Maximum type loss |
|---|---|---|---|---|
| factual | hadamard | distractor=0.00215862; numerical=0.00212534 | 0.00214198 | 0.00215862 |
| factual | average | distractor=0.00215862; numerical=0.00212534 | 0.00214198 | 0.00215862 |
| factual | worst | distractor=0.00214286; numerical=0.00211754 | 0.00213020 | 0.00214286 |
| numerical | hadamard | distractor=0.00215862; factual=0.00215639 | 0.00215751 | 0.00215862 |
| numerical | average | distractor=0.00215862; factual=0.00215639 | 0.00215751 | 0.00215862 |
| numerical | worst | distractor=0.00214041; factual=0.00213821 | 0.00213931 | 0.00214041 |
| distractor | hadamard | factual=0.00215639; numerical=0.00212534 | 0.00214086 | 0.00215639 |
| distractor | average | factual=0.00212207; numerical=0.00210043 | 0.00211125 | 0.00212207 |
| distractor | worst | factual=0.00215012; numerical=0.00212832 | 0.00213922 | 0.00215012 |

### Paired differences and uncertainty

| Held-out type | Difference | Percentage points | Document-paired bootstrap 95% interval |
|---|---|---|---|
| factual | hadamard_minus_identity | -11.57 | [-18.52, -4.63] |
| factual | average_minus_hadamard | +0.00 | [+0.00, +0.00] |
| factual | worst_minus_hadamard | +2.31 | [-5.09, +9.26] |
| factual | worst_minus_identity | -9.26 | [-16.20, -2.31] |
| factual | worst_minus_average | +2.31 | [-5.09, +9.26] |
| numerical | hadamard_minus_identity | -4.17 | [-13.43, +5.09] |
| numerical | average_minus_hadamard | +0.00 | [+0.00, +0.00] |
| numerical | worst_minus_hadamard | +10.19 | [+1.39, +19.44] |
| numerical | worst_minus_identity | +6.02 | [-3.70, +15.28] |
| numerical | worst_minus_average | +10.19 | [+1.39, +19.44] |
| distractor | hadamard_minus_identity | -6.48 | [-17.13, +3.70] |
| distractor | average_minus_hadamard | -1.39 | [-11.11, +8.80] |
| distractor | worst_minus_hadamard | +0.46 | [-8.33, +9.26] |
| distractor | worst_minus_identity | -6.02 | [-15.28, +3.24] |
| distractor | worst_minus_average | +1.85 | [-6.02, +9.26] |

Resample each fold's 54 documents together with their questions 10,000 times (seed 55905). Intervals reflect validation sampling and are unadjusted. Folds share questions, and the analysis does not estimate uncertainty from seed or algorithm choice.

### Permitted-type answers and errors

#### Factual held out

| Method | Correct by seen type | Relative key L2 | Relative attention-score L2 | Relative attention-output L2 | attention TV |
|---|---|---|---|---|---|
| bf16 | distractor: 95/108; numerical: 107/108 | Reference | Reference | Reference | Reference |
| identity | distractor: 68/108; numerical: 99/108 | 0.095709 | 0.049875 | 0.151816 | 0.092359 |
| hadamard | distractor: 58/108; numerical: 84/108 | 0.076548 | 0.038204 | 0.117934 | 0.071557 |
| average | distractor: 58/108; numerical: 84/108 | 0.076548 | 0.038204 | 0.117934 | 0.071557 |
| worst | distractor: 58/108; numerical: 89/108 | 0.077338 | 0.038173 | 0.119563 | 0.072799 |

#### Numerical held out

| Method | Correct by seen type | Relative key L2 | Relative attention-score L2 | Relative attention-output L2 | attention TV |
|---|---|---|---|---|---|
| bf16 | distractor: 95/108; factual: 104/108 | Reference | Reference | Reference | Reference |
| identity | distractor: 68/108; factual: 70/108 | 0.095709 | 0.050101 | 0.151223 | 0.093364 |
| hadamard | distractor: 58/108; factual: 71/108 | 0.076548 | 0.038383 | 0.117111 | 0.072377 |
| average | distractor: 58/108; factual: 71/108 | 0.076548 | 0.038383 | 0.117111 | 0.072377 |
| worst | distractor: 64/108; factual: 87/108 | 0.077384 | 0.038293 | 0.118794 | 0.073209 |

#### Distractor held out

| Method | Correct by seen type | Relative key L2 | Relative attention-score L2 | Relative attention-output L2 | attention TV |
|---|---|---|---|---|---|
| bf16 | factual: 104/108; numerical: 107/108 | Reference | Reference | Reference | Reference |
| identity | factual: 70/108; numerical: 99/108 | 0.095709 | 0.049869 | 0.151453 | 0.092403 |
| hadamard | factual: 71/108; numerical: 84/108 | 0.076548 | 0.038205 | 0.117832 | 0.071676 |
| average | factual: 64/108; numerical: 88/108 | 0.077446 | 0.037886 | 0.121572 | 0.073566 |
| worst | factual: 79/108; numerical: 77/108 | 0.077362 | 0.038097 | 0.120910 | 0.072978 |

## Objectives and interpretation

Row-vector rotations Q′=QRᵀ and K′=KRᵀ preserve exact scores before quantization. With quantized keys the score uses (QRᵀ) quant(KRᵀ)ᵀ. The search space is 72 copies of O(128), with additional BF16 rounding in practice.

For each type, normalize mean squared score error by reference score energy in each document/layer/head cell and average equally. Average minimizes (L1+L2)/2. Worst-type minimizes max(L1,L2) over the two permitted types.

Use 128 evenly spaced prefix keys per document and four question query positions with all associated GQA heads. Freeze model parameters. Use STE for gradients, hard forward loss for selection and QR after Adam updates.

Local replay uses frozen tensors with all visible keys and reports score, probability TV and output errors. Compare keys in native coordinates. These metrics differ from the normalized squared fitting loss. Greedy generation includes new keys and interlayer propagation.

Evaluate feasibility, hard calibration loss, local attention and generated answers separately. Evidence is limited to one model, benchmark, seed and initialization.

## Audit and reproduction

All 70 historical Step 4 file digests matched. Audits verified split and type isolation, decoded predictions, local metrics, reloaded matrix orthogonality, initialization, budgets and checkpoint selection.

Checking data digests reads bytes without running test inference or scoring. The frozen configuration is step5_frozen_v1.json. [Rotation protocol](../../../docs/ROTATION_LEARNING.md)

Seventeen tests passed, along with Ruff and compilation checks. The historical checkout limited pytest collection to its tests directory after it picked up archived source copies. A Windows path-decoding issue was corrected before formal inference using explicit UTF-8. The failed run was retained in the original workspace.

Historical audit, paired-comparison and study-source records trace the configurations, source snapshots, predictions and matrices.

The validation counts and paired comparisons appear above.

The calibration tables above include the selected checkpoints and their losses.

The original calibration figure used a panel per holdout, a dashed Hadamard reference and a star for the calibration-selected checkpoint. Panel scales differed.
