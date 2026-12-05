# Frozen test on held-out and seen query types

Follow step6_evaluation_v1 with all nine v2 learned matrix assignments, fixed Hadamard, 4-bit/group-32, frozen losses and coverage settings. Test scores played no role in fitting or selection.

The primary outcome covers 216 held-out questions in 108 test documents per fold. Another 432 permitted-type questions on the same documents form the secondary outcome. Fold names identify the excluded calibration type.

## Execution consistency and data separation

Before testing, the runner reproduced all six methods on the first permitted validation document in each fold: 72 full token sequences, local errors, coverage and prefix fingerprints matched. Research settings remained fixed.

The test generated 7,776 answers. Reuse three fixed test baselines across folds and evaluate nine learned assignments on 648 questions each. This yields 11,664 logical records. Clone the native BF16 prefix per question and method and quantize keys only.

The run stored 69,984 native coverage and 256,608 physical local-error records. All 279,936 post-answer prefix checks, decoding checks and frozen whole-answer scores passed. All 945 historical digests matched.

## Held-out retrieval accuracy (primary endpoint)

| Held-out test type | BF16 | Identity | Hadamard | Average v2 | Worst-type v2 | Geometric v2 |
|---|---|---|---|---|---|---|
| factual | 212/216 (98.15%) | 147/216 (68.06%) | 138/216 (63.89%) | 195/216 (90.28%) | 186/216 (86.11%) | 204/216 (94.44%) |
| numerical | 215/216 (99.54%) | 195/216 (90.28%) | 178/216 (82.41%) | 209/216 (96.76%) | 205/216 (94.91%) | 210/216 (97.22%) |
| distractor | 190/216 (87.96%) | 130/216 (60.19%) | 120/216 (55.56%) | 168/216 (77.78%) | 173/216 (80.09%) | 168/216 (77.78%) |

| fold | Primary contrast (after minus before) | Repaired / damaged | Difference (pp) | Document-paired 95% interval (pp) |
|---|---|---|---|---|
| factual | hadamard → average | 67/10 | +26.389 | [+19.433, +34.259] |
| factual | hadamard → worst | 66/18 | +22.222 | [+15.278, +29.630] |
| factual | hadamard → geometry | 70/4 | +30.556 | [+24.074, +37.500] |
| factual | average → geometry | 16/7 | +4.167 | [+0.000, +8.796] |
| factual | worst → geometry | 24/6 | +8.333 | [+3.704, +12.963] |
| numerical | hadamard → average | 36/5 | +14.352 | [+8.785, +20.370] |
| numerical | hadamard → worst | 37/10 | +12.500 | [+6.019, +18.981] |
| numerical | hadamard → geometry | 36/4 | +14.815 | [+9.259, +20.833] |
| numerical | average → geometry | 5/4 | +0.463 | [-2.315, +3.241] |
| numerical | worst → geometry | 9/4 | +2.315 | [-1.389, +6.019] |
| distractor | hadamard → average | 64/16 | +22.222 | [+14.352, +30.093] |
| distractor | hadamard → worst | 70/17 | +24.537 | [+15.741, +33.333] |
| distractor | hadamard → geometry | 71/23 | +22.222 | [+12.963, +31.481] |
| distractor | average → geometry | 24/24 | +0.000 | [-6.481, +6.481] |
| distractor | worst → geometry | 21/26 | -2.315 | [-8.796, +3.704] |

Repairs and damage in each paired contrast refer to the earlier method. Use 2,000 draws of 108 whole documents, seed 55957, with 95% percentile intervals. Report all 15 prespecified primary contrasts without multiplicity adjustment.

## Seen types on new documents (secondary endpoint)

| Excluded type | BF16 | Identity | Hadamard | Average v2 | Worst-type v2 | Geometric v2 |
|---|---|---|---|---|---|---|
| factual | 405/432 (93.75%) | 325/432 (75.23%) | 298/432 (68.98%) | 371/432 (85.88%) | 381/432 (88.19%) | 381/432 (88.19%) |
| numerical | 402/432 (93.06%) | 277/432 (64.12%) | 258/432 (59.72%) | 363/432 (84.03%) | 362/432 (83.80%) | 366/432 (84.72%) |
| distractor | 427/432 (98.84%) | 342/432 (79.17%) | 316/432 (73.15%) | 393/432 (90.97%) | 401/432 (92.82%) | 409/432 (94.68%) |

Seen-type questions also use separate test documents. summary.json gives type counts and truncations. [Paired comparisons](comparisons.md) includes primary and secondary contrasts, also available as JSON.

![Test accuracy on held-out and seen query types](answer_accuracy.png)

## Quantization damage, local errors and transfer

| fold | Role | Method | Damaged / BF16 correct | Repaired / BF16 wrong | Relative key L2 | Relative score L2 | Relative output L2 | TV |
|---|---|---|---|---|---|---|---|---|
| factual | test_unseen | identity | 66/212 | 1 | 0.095716 | 0.050094 | 0.151520 | 0.093409 |
| factual | test_unseen | hadamard | 76/212 | 2 | 0.076546 | 0.038365 | 0.116761 | 0.072281 |
| factual | test_unseen | average | 19/212 | 2 | 0.069706 | 0.032914 | 0.104278 | 0.063245 |
| factual | test_unseen | worst | 26/212 | 0 | 0.068734 | 0.032169 | 0.102270 | 0.062358 |
| factual | test_unseen | geometry | 9/212 | 1 | 0.067687 | 0.032298 | 0.102145 | 0.062329 |
| factual | test_seen | identity | 85/405 | 5 | 0.095716 | 0.049895 | 0.151846 | 0.092576 |
| factual | test_seen | hadamard | 117/405 | 10 | 0.076546 | 0.038213 | 0.117440 | 0.071595 |
| factual | test_seen | average | 39/405 | 5 | 0.069706 | 0.032793 | 0.104462 | 0.062730 |
| factual | test_seen | worst | 32/405 | 8 | 0.068734 | 0.032067 | 0.102640 | 0.061788 |
| factual | test_seen | geometry | 30/405 | 6 | 0.067687 | 0.032181 | 0.102397 | 0.061699 |
| numerical | test_unseen | identity | 20/215 | 0 | 0.095716 | 0.049603 | 0.151836 | 0.091356 |
| numerical | test_unseen | hadamard | 37/215 | 0 | 0.076546 | 0.037992 | 0.118077 | 0.070793 |
| numerical | test_unseen | average | 6/215 | 0 | 0.068717 | 0.031966 | 0.101791 | 0.060320 |
| numerical | test_unseen | worst | 10/215 | 0 | 0.068734 | 0.031913 | 0.103364 | 0.061105 |
| numerical | test_unseen | geometry | 5/215 | 0 | 0.067920 | 0.032035 | 0.103294 | 0.061140 |
| numerical | test_seen | identity | 131/402 | 6 | 0.095716 | 0.050141 | 0.151688 | 0.093602 |
| numerical | test_seen | hadamard | 156/402 | 12 | 0.076546 | 0.038399 | 0.116782 | 0.072339 |
| numerical | test_seen | average | 47/402 | 8 | 0.068717 | 0.032242 | 0.100975 | 0.061809 |
| numerical | test_seen | worst | 48/402 | 8 | 0.068734 | 0.032195 | 0.102093 | 0.062414 |
| numerical | test_seen | geometry | 45/402 | 9 | 0.067920 | 0.032335 | 0.102743 | 0.062493 |
| distractor | test_unseen | identity | 65/190 | 5 | 0.095716 | 0.050188 | 0.151856 | 0.093796 |
| distractor | test_unseen | hadamard | 80/190 | 10 | 0.076546 | 0.038433 | 0.116803 | 0.072397 |
| distractor | test_unseen | average | 26/190 | 4 | 0.069468 | 0.032781 | 0.102774 | 0.063063 |
| distractor | test_unseen | worst | 26/190 | 9 | 0.068515 | 0.032107 | 0.101661 | 0.061946 |
| distractor | test_unseen | geometry | 28/190 | 6 | 0.066631 | 0.031677 | 0.100528 | 0.061203 |
| distractor | test_seen | identity | 86/427 | 1 | 0.095716 | 0.049848 | 0.151678 | 0.092382 |
| distractor | test_seen | hadamard | 113/427 | 2 | 0.076546 | 0.038178 | 0.117419 | 0.071537 |
| distractor | test_seen | average | 35/427 | 1 | 0.069468 | 0.032579 | 0.103326 | 0.062187 |
| distractor | test_seen | worst | 28/427 | 2 | 0.068515 | 0.031930 | 0.101669 | 0.060991 |
| distractor | test_seen | geometry | 20/427 | 2 | 0.066631 | 0.031483 | 0.101173 | 0.060319 |

Measure key error once per document/layer, shared across roles. Replay native BF16 Q/K/V at four sampled query positions using all visible keys. These local deviations do not characterize a complete generated trajectory.

| fold | Method | Unseen minus seen net quantization loss (pp) | 95% interval (pp) |
|---|---|---|---|
| factual | identity | +11.574 | [+4.861, +18.287] |
| factual | hadamard | +9.491 | [+2.315, +16.667] |
| factual | average | +0.000 | [-5.324, +5.556] |
| factual | worst | +6.481 | [+1.852, +11.111] |
| factual | geometry | -1.852 | [-5.787, +2.083] |
| numerical | identity | -19.676 | [-25.000, -14.352] |
| numerical | hadamard | -16.204 | [-24.306, -7.639] |
| numerical | average | -6.250 | [-10.185, -2.315] |
| numerical | worst | -4.630 | [-8.571, -0.694] |
| numerical | geometry | -6.019 | [-9.954, -1.852] |
| distractor | identity | +8.102 | [+0.463, +15.515] |
| distractor | hadamard | +6.713 | [-2.315, +15.278] |
| distractor | average | +2.315 | [-3.241, +7.639] |
| distractor | worst | +1.852 | [-4.167, +8.102] |
| distractor | geometry | +6.019 | [+0.000, +12.043] |

Net quantization loss is BF16 accuracy minus quantized accuracy. Compare unseen minus seen loss with paired draws of the same documents. Positive differences indicate greater loss on unseen questions. Types differ in difficulty.

## Frozen coverage and damage

| fold | Role | Mean coverage | Median | Quartiles | Low coverage / total |
|---|---|---|---|---|---|
| factual | test_unseen | 0.903278 | 0.903471 | [0.898719, 0.909598] | 5/216 |
| factual | test_seen | 0.900779 | 0.902600 | [0.892024, 0.910077] | 54/432 |
| numerical | test_unseen | 0.868308 | 0.867886 | [0.851668, 0.885768] | 200/216 |
| numerical | test_seen | 0.900640 | 0.900968 | [0.896115, 0.904861] | 58/432 |
| distractor | test_unseen | 0.903372 | 0.903902 | [0.89809, 0.909518] | 9/216 |
| distractor | test_seen | 0.900725 | 0.902914 | [0.892294, 0.909538] | 55/432 |

| fold | Role | Method | Low coverage, damaged / eligible | Remaining, damaged / eligible | Low minus remaining (pp) | 95% interval (pp) |
|---|---|---|---|---|---|---|
| factual | test_unseen | identity | 0/4 | 66/208 | -31.731 | [-37.931, -25.854] |
| factual | test_unseen | hadamard | 2/4 | 74/208 | +14.423 | [-40.613, +66.022] |
| factual | test_unseen | average | 0/4 | 19/208 | -9.135 | [-13.659, -5.207] |
| factual | test_unseen | worst | 2/4 | 24/208 | +38.462 | [-12.455, +89.499] |
| factual | test_unseen | geometry | 0/4 | 9/208 | -4.327 | [-7.177, -1.914] |
| factual | test_seen | identity | 7/53 | 78/352 | -8.952 | [-18.017, +0.963] |
| factual | test_seen | hadamard | 12/53 | 105/352 | -7.188 | [-19.535, +5.918] |
| factual | test_seen | average | 0/53 | 39/352 | -11.080 | [-14.663, -7.736] |
| factual | test_seen | worst | 3/53 | 29/352 | -2.578 | [-8.216, +4.323] |
| factual | test_seen | geometry | 1/53 | 29/352 | -6.352 | [-10.453, -1.231] |
| numerical | test_unseen | identity | 19/199 | 1/16 | +3.298 | [-12.085, +12.621] |
| numerical | test_unseen | hadamard | 34/199 | 3/16 | -1.665 | [-23.442, +16.751] |
| numerical | test_unseen | average | 6/199 | 0/16 | +3.015 | [+0.990, +5.528] |
| numerical | test_unseen | worst | 10/199 | 0/16 | +5.025 | [+2.020, +8.543] |
| numerical | test_unseen | geometry | 5/199 | 0/16 | +2.513 | [+0.503, +5.000] |
| numerical | test_seen | identity | 17/53 | 114/349 | -0.589 | [-12.092, +10.048] |
| numerical | test_seen | hadamard | 16/53 | 140/349 | -9.926 | [-21.729, +1.668] |
| numerical | test_seen | average | 7/53 | 40/349 | +1.746 | [-7.046, +11.367] |
| numerical | test_seen | worst | 9/53 | 39/349 | +5.806 | [-4.637, +16.547] |
| numerical | test_seen | geometry | 8/53 | 37/349 | +4.493 | [-6.045, +16.260] |
| distractor | test_unseen | identity | 6/8 | 59/182 | +42.582 | [+5.069, +71.186] |
| distractor | test_unseen | hadamard | 3/8 | 77/182 | -4.808 | [-42.132, +33.934] |
| distractor | test_unseen | average | 1/8 | 25/182 | -1.236 | [-17.370, +28.658] |
| distractor | test_unseen | worst | 1/8 | 25/182 | -1.236 | [-17.112, +28.646] |
| distractor | test_unseen | geometry | 2/8 | 26/182 | +10.714 | [-16.143, +47.458] |
| distractor | test_seen | identity | 4/54 | 82/373 | -14.577 | [-22.442, -6.591] |
| distractor | test_seen | hadamard | 12/54 | 101/373 | -4.856 | [-15.769, +7.208] |
| distractor | test_seen | average | 1/54 | 34/373 | -7.263 | [-11.641, -1.963] |
| distractor | test_seen | worst | 2/54 | 26/373 | -3.267 | [-8.377, +2.943] |
| distractor | test_seen | geometry | 1/54 | 19/373 | -3.242 | [-7.084, +1.190] |

Coverage uses native queries and the permitted calibration basis and threshold shared across methods. Damage conditions on BF16 correctness. Use 2,000 whole-document draws with seed 55956. Adjust ranks for type and length, or length alone within a single held-out type. [Coverage analysis](coverage_analysis.md)

Small groups and zero observed events limit empirical intervals. Constant variables and empty denominators yield undefined draws, omitted with valid counts recorded. The analysis retained the frozen threshold.

## Scope

This study used one frozen model, synthetic retrieval benchmark, initialization and development history. All methods entered testing. The numerical experiment reconstructed BF16 keys and did not benchmark a packed low-bit cache.

## Interpreting the frozen test

### Learned rotations transfer to held-out query types

All three learned methods beat fixed Hadamard on each held-out type. The nine prespecified accuracy gains ranged from 12.50 to 30.56 percentage points and each individual document-paired 95% interval was above zero. Each matrix was fitted only on the other two types and frozen before testing.

Hadamard had smaller local key and attention errors than Identity but fewer correct answers in each held-out fold (138 vs 147, 178 vs 195 and 120 vs 130).

Geometric beat Identity by 26.39, 6.94 and 17.59 pp, with exploratory intervals [20.37, 32.87], [2.31, 11.57] and [11.57, 24.07]. All learned methods remained below BF16. The findings apply to this model, context lengths and synthetic task.

### Additional gains from the geometric objective

| Held-out type | Geometric minus Average (count) | Geometric minus Average, difference and 95% interval (pp) | Geometric minus Worst-type (count) | Geometric minus Worst-type, difference and 95% interval (pp) |
|---|---|---|---|---|
| factual | +9 | +4.17 [0.00,8.80] | +18 | +8.33 [3.70,12.96] |
| numerical | +1 | +0.46 [-2.31,3.24] | +5 | +2.31 [-1.39,6.02] |
| distractor | 0 | 0.00 [-6.48,6.48] | -5 | -2.31 [-8.80,3.70] |

On factual retrieval, Geometric improved over Worst-type. Its interval against Average touches zero. All other held-out Geometric-versus-learned intervals include zero. The evidence for an extra advantage depends on the type and comparator.

On secondary seen-type tests, Geometric scored 381/432, 366/432 and 409/432, at least as many as the other learned methods in each fold. In the distractor holdout its gain over Average was 3.70 pp [0.46, 6.94].

On held-out distractors, Geometric had the lowest key, score, output and TV errors but scored 168 versus 173 for Worst-type. Worst-type and Average each damaged 26 BF16-correct answers while repairing nine and four errors. Geometric damaged 28 and repaired six. The five-answer difference from Worst-type has an interval including zero.

### Coverage describes directional shift

| Excluded type | Low-coverage share of unseen questions | Low-coverage share of seen questions | Geometric v2 held-out accuracy |
|---|---|---|---|
| factual | 5/216 = 2.31% | 54/432 = 12.50% | 204/216 = 94.44% |
| numerical | 200/216 = 92.59% | 58/432 = 13.43% | 210/216 = 97.22% |
| distractor | 9/216 = 4.17% | 55/432 = 12.73% | 168/216 = 77.78% |

Within the numerical fold, mean coverage was 0.8683 on unseen and 0.9006 on seen questions. Factual and distractor holdouts showed no similar increase in the low-coverage share. Each fold defines its own basis and threshold.

Although 92.59% of numerical questions were low coverage, Geometric scored 97.22% and BF16 scored 215/216. Geometric coverage/damage correlations were −0.035, −0.030 and +0.002 across holdouts, with raw and adjusted intervals crossing zero. Score-error associations were positive throughout. Output-error correlation was +0.355 on distractors and near zero elsewhere.

Numerical/Average was an exception: coverage/damage correlation −0.131, interval [−0.242, −0.002], with a slightly negative adjusted interval. Other held-out method/type damage intervals included zero. These comparisons are unadjusted.

Only four factual and eight distractor low-coverage questions were BF16-correct, giving 1,911 and 1,998 valid risk-difference draws. Numerical had 199 eligible low-coverage and 16 remaining questions. All three learned methods had zero damage in the latter group. Empirical bootstrap cannot generate unseen events. Geometric numerical damage correlation retained 1,990 valid draws.

### Compare seen and unseen against native BF16 difficulty

Geometric's unseen-minus-seen net quantization loss was −1.85, −6.02 and +6.02 pp by fold. The numerical interval was negative and the distractor interval started at zero. Native performance differed across types, from 215/216 numerical to 190/216 distractor. Read raw accuracy alongside conditional damage and repairs.

### Scope of subsequent analysis

With final-test results visible, follow-up work uses saved outputs for descriptive cases and mathematical interpretation. New losses, thresholds or matrix choices would require independent evaluation data.
