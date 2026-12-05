# Full-fold fitting and validation with the v2 optimizer

Each fold used 108 calibration documents/432 permitted questions and 54 distinct validation documents/216 questions. All fits finished before validation. The losses, radius 0.05, coverage and 4-bit/group-32 settings were frozen.

## Optimizer and budget on full calibration data

Reuse the pilot optimizer and Hadamard initialization. Project full-calibration STE gradients onto the tangent space and retract by QR. Try 0.032, 0.008, 0.002 and 0.0005 per round for 24 rounds. Accept the best hard loss only above the 1e-8 improvement threshold. Worst-type uses global type means.

Each method/fold uses 24 full gradient passes (2,592 document visits) and 98 hard-loss passes (10,584 visits), including the initial and final checks. One additional original-function pass audits all 108 documents. Cached BF16 features, order and microbatch size eight match the original computation.

| Excluded type | Method | Initial objective | Final objective | Relative decrease | Accepted updates / 24 | Orthogonality residual | Stability criterion met |
|---|---|---|---|---|---|---|---|
| factual | average | 0.00214198 | 0.00144517 | 32.53% | 24 | 7.31e-07 | True |
| factual | worst | 0.00215862 | 0.00138089 | 36.03% | 24 | 6.84e-07 | True |
| factual | geometry | 0.00476999 | 0.00317141 | 33.51% | 24 | 8.22e-07 | True |
| numerical | average | 0.00215751 | 0.00138407 | 35.85% | 24 | 7.31e-07 | True |
| numerical | worst | 0.00215862 | 0.00138089 | 36.03% | 24 | 6.84e-07 | True |
| numerical | geometry | 0.00480363 | 0.00320853 | 33.21% | 24 | 6.66e-07 | True |
| distractor | average | 0.00214086 | 0.00142253 | 33.55% | 24 | 7.07e-07 | True |
| distractor | worst | 0.00215639 | 0.00136958 | 36.49% | 24 | 7.81e-07 | True |
| distractor | geometry | 0.00476749 | 0.00299800 | 37.12% | 24 | 7.99e-07 | True |

The pilot stability flags (three updates and 1% loss reduction) remained descriptive. All folds and methods entered validation. Monotone acceptance and relative reductions across different objectives alone establish no task ranking.

![Full calibration objective curves](training_curves.png)

## Generated answers and local errors on permitted validation types

Generate 1,944 new learned-method answers and reuse 1,944 audited fixed-baseline predictions on the same validation questions. Verify native prefix K/V hashes, first greedy suffix token and layer coverage. These first-token checks are separate from full baseline regeneration.

| Excluded type | BF16 | Identity | Fixed Hadamard | Average v2 | Worst-type v2 | Geometric v2 |
|---|---|---|---|---|---|---|
| factual | 202/216 | 167/216 | 142/216 | 182/216 | 182/216 | 187/216 |
| numerical | 199/216 | 138/216 | 129/216 | 185/216 | 177/216 | 183/216 |
| distractor | 211/216 | 169/216 | 155/216 | 200/216 | 205/216 | 199/216 |

| Excluded type | Contrast | Repaired | Damaged | Accuracy difference (pp) | Document bootstrap 95% interval (pp) |
|---|---|---|---|---|---|
| factual | hadamard -> average | 52 | 12 | +18.52 | [+11.57, +25.93] |
| factual | hadamard -> worst | 53 | 13 | +18.52 | [+11.11, +25.93] |
| factual | hadamard -> geometry | 56 | 11 | +20.83 | [+13.43, +27.78] |
| factual | identity -> geometry | 34 | 14 | +9.26 | [+3.70, +15.28] |
| factual | average -> geometry | 21 | 16 | +2.31 | [-2.78, +7.87] |
| factual | worst -> geometry | 17 | 12 | +2.31 | [-2.78, +7.41] |
| numerical | hadamard -> average | 72 | 16 | +25.93 | [+17.13, +34.26] |
| numerical | hadamard -> worst | 63 | 15 | +22.22 | [+14.34, +30.10] |
| numerical | hadamard -> geometry | 65 | 11 | +25.00 | [+17.13, +32.87] |
| numerical | identity -> geometry | 61 | 16 | +20.83 | [+12.96, +28.24] |
| numerical | average -> geometry | 17 | 19 | -0.93 | [-6.02, +4.17] |
| numerical | worst -> geometry | 23 | 17 | +2.78 | [-3.24, +8.80] |
| distractor | hadamard -> average | 53 | 8 | +20.83 | [+13.43, +28.70] |
| distractor | hadamard -> worst | 56 | 6 | +23.15 | [+16.19, +30.56] |
| distractor | hadamard -> geometry | 55 | 11 | +20.37 | [+12.50, +28.70] |
| distractor | identity -> geometry | 41 | 11 | +13.89 | [+6.93, +21.30] |
| distractor | average -> geometry | 13 | 14 | -0.46 | [-5.56, +4.63] |
| distractor | worst -> geometry | 9 | 15 | -2.78 | [-7.41, +1.85] |

Repairs and damage use the earlier method in each contrast. Paired intervals use 2,000 draws of 54 documents per fold. This development validation analysis uses exploratory intervals without multiplicity adjustment.

| Excluded type | Method | Relative key L2 | Relative local score L2 | Relative local output L2 | attention TV |
|---|---|---|---|---|---|
| factual | identity | 0.095709 | 0.049875 | 0.151816 | 0.092359 |
| factual | hadamard | 0.076548 | 0.038204 | 0.117934 | 0.071557 |
| factual | average | 0.069705 | 0.032756 | 0.105012 | 0.062632 |
| factual | worst | 0.068733 | 0.032037 | 0.102550 | 0.061660 |
| factual | geometry | 0.067688 | 0.032149 | 0.102991 | 0.061624 |
| numerical | identity | 0.095709 | 0.050101 | 0.151223 | 0.093364 |
| numerical | hadamard | 0.076548 | 0.038383 | 0.117111 | 0.072377 |
| numerical | average | 0.068717 | 0.032194 | 0.100340 | 0.061538 |
| numerical | worst | 0.068733 | 0.032163 | 0.101943 | 0.062377 |
| numerical | geometry | 0.067921 | 0.032315 | 0.102389 | 0.062324 |
| distractor | identity | 0.095709 | 0.049869 | 0.151453 | 0.092403 |
| distractor | hadamard | 0.076548 | 0.038205 | 0.117832 | 0.071676 |
| distractor | average | 0.069466 | 0.032579 | 0.103360 | 0.062225 |
| distractor | worst | 0.068514 | 0.031910 | 0.101189 | 0.060876 |
| distractor | geometry | 0.066630 | 0.031489 | 0.100899 | 0.060377 |

Replay local errors from native BF16 Q/K/V. Prompts, values, greedy decoding and the 32-token budget stay fixed. Keys are reconstructed in BF16 for the numerical experiment.

![Correct answers on full validation](answer_counts.png)

## Coverage, audit and scope

Apply each fold's original calibration-fitted subspace, rank and threshold to native BF16 queries, shared across methods. Coverage plays no role in the loss or selection.

All 640 protected digests matched. Budget, IDs, splits, updates, rotation orthogonality and recomputed losses passed. Checks covered 648 first tokens, 162 document prefixes and 23,328 coverage records, baseline provenance and all answer decoding and scoring.

The historical evaluation saved document records independently for resume with matching protocol and matrix digests. Earlier configurations and pilot matrices were retained.

Full validation includes the pilot's 36 questions within its 216. Changes in aggregate pilot and full percentages do not isolate the effect of additional training data. Both evaluations concern permitted types.

## Interpreting the full-fold run

Full calibration covers every permitted document and question, with the original sampling of 128 prefix keys per document and four query positions per question across associated GQA heads. All 216 validation answers per fold were generated or verified through their baseline records.

All nine fits accepted 24/24 updates, with orthogonality residuals of 6.66e-7 to 8.22e-7. Geometric hard loss fell 33.51%, 33.21% and 37.12%. The optimizer found lower feasible losses from Hadamard within its fixed budget.

Each objective uses the same optimizer but measures a different loss. Read answer accuracy and local replay errors separately from percentage reductions in training loss.

### Why two Worst-type folds produced the same matrix

Factual and numerical holdouts both include distractor calibration. Their document keys and distractor queries match elementwise, and distractor had the largest global mean loss before every update. The same initial state therefore led to identical accepted steps. Numerical had the largest loss for six of 96 candidates in the factual holdout without changing the winning candidates. Each fold evaluated its permitted types independently.

A single persistently difficult seen type drove these trajectories. The folds share documents, some types and initialization, so these fits are dependent.

### Answer accuracy on validation

Over fixed Hadamard, Average gained 40, 56 and 45 correct answers, Worst-type gained 40, 48 and 50, and Geometric gained 45, 54 and 44. All nine paired intervals excluded zero. Geometric also gained 20, 45 and 30 over Identity with positive exploratory intervals. All learned methods remained below BF16.

Geometric minus Average was +2.31, −0.93 and −0.46 pp, with 95% intervals [−2.78, 7.87], [−6.02, 4.17] and [−5.56, 4.63]. Geometric minus Worst-type was +2.31, +2.78 and −2.78 pp, with intervals [−2.78, 7.41], [−3.24, 8.80] and [−7.41, 1.85]. All six include zero.

Geometric had the lowest key reconstruction error in all three folds. In the distractor holdout, its local score/output/TV errors (0.031489/0.100899/0.060377) were lower than Worst-type's (0.031910/0.101189/0.060876), yet it scored 199/216 versus 205/216. Fixed-tensor replay and generated answers measure distinct outcomes.

### Coverage and the transition to test evaluation

All 23,328 layer-level coverage measurements matched the frozen native-query records. These scores are shared across learned methods. This run made no new coverage/damage inference.

Freeze all three learned methods and both quantized baselines for the held-out test. The validation results include pilot data and prior development and provide exploratory evidence. All objectives proceed to testing without validation-winner selection.
