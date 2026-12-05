# Coverage and quantization damage on full v2 validation

Read saved validation results for 54 documents and 216 permitted questions per fold. Matrices, losses, quantization and coverage settings were fixed. The analysis required no model execution.

## Reproducing the analysis and controls

The analysis reused the original geometry_diagnostics.py. Coverage averages native BF16 query measurements over 36 layers. Low coverage means strictly below the calibration 10th percentile. New records were checked against the originals.

| Excluded type | Frozen low-coverage threshold |
|---|---|
| factual | 0.887458193302 |
| numerical | 0.890790593624 |
| distractor | 0.887731218338 |

Damage is a quantized error among BF16-correct answers. Repairs are quantized successes among BF16 errors. Local error correlations include all questions.

Use 2,000 paired document draws per fold (seed 55956) for 95% percentile intervals. Measure low-minus-remaining risk within each draw. For adjusted Spearman, rank each variable and subtract its type-by-length mean in every draw. Omit undefined draws and record the valid count.

All six Identity/Hadamard control groups reproduced the original question data, counts, risk intervals and raw and adjusted correlations.

## Coverage and additional damage

| Excluded type | Method | All damaged / BF16 correct | Low coverage, damaged / eligible | Remaining, damaged / eligible | Low minus remaining (pp) | 95% interval (pp) | Repaired answers |
|---|---|---|---|---|---|---|---|
| factual | identity | 36/202 | 2/22 | 34/180 | -9.798 | [-20.556, +3.511] | 1 |
| factual | hadamard | 62/202 | 4/22 | 58/180 | -14.040 | [-30.796, +5.180] | 2 |
| factual | average | 21/202 | 2/22 | 19/180 | -1.465 | [-13.373, +12.859] | 1 |
| factual | worst | 21/202 | 0/22 | 21/180 | -11.667 | [-16.760, -6.856] | 1 |
| factual | geometry | 17/202 | 0/22 | 17/180 | -9.444 | [-13.830, -5.746] | 2 |
| numerical | identity | 64/199 | 6/29 | 58/170 | -13.428 | [-29.963, +5.425] | 3 |
| numerical | hadamard | 74/199 | 9/29 | 65/170 | -7.201 | [-29.286, +17.246] | 4 |
| numerical | average | 20/199 | 6/29 | 14/170 | +12.454 | [-0.543, +24.888] | 6 |
| numerical | worst | 26/199 | 5/29 | 21/170 | +4.888 | [-8.076, +19.622] | 4 |
| numerical | geometry | 20/199 | 4/29 | 16/170 | +4.381 | [-9.553, +18.183] | 4 |
| distractor | identity | 44/211 | 2/21 | 42/190 | -12.581 | [-23.166, +0.985] | 2 |
| distractor | hadamard | 58/211 | 3/21 | 55/190 | -14.662 | [-29.708, +2.273] | 2 |
| distractor | average | 12/211 | 0/21 | 12/190 | -6.316 | [-10.471, -2.702] | 1 |
| distractor | worst | 7/211 | 1/21 | 6/190 | +1.604 | [-5.612, +13.528] | 1 |
| distractor | geometry | 14/211 | 1/21 | 13/190 | -2.080 | [-10.001, +10.196] | 2 |

Positive differences indicate more conditional damage in the low-coverage group. Report exploratory intervals without multiplicity adjustment.

The original run plotted the low-minus-remaining risk differences tabulated above.

## Continuous coverage and local errors

| Excluded type | Method | Metric | Spearman | 95% interval | Adjusted rank correlation | Adjusted 95% interval |
|---|---|---|---|---|---|---|
| factual | identity | damage | +0.058 | [-0.053, +0.172] | +0.026 | [-0.084, +0.150] |
| factual | identity | score_relative_l2 | +0.586 | [+0.507, +0.662] | +0.588 | [+0.517, +0.669] |
| factual | identity | output_relative_l2 | +0.310 | [+0.190, +0.420] | +0.303 | [+0.182, +0.424] |
| factual | identity | mean_attention_tv | +0.302 | [+0.209, +0.400] | +0.301 | [+0.193, +0.406] |
| factual | hadamard | damage | +0.181 | [+0.038, +0.303] | +0.178 | [+0.026, +0.306] |
| factual | hadamard | score_relative_l2 | +0.512 | [+0.429, +0.594] | +0.505 | [+0.427, +0.595] |
| factual | hadamard | output_relative_l2 | -0.064 | [-0.198, +0.065] | -0.063 | [-0.205, +0.065] |
| factual | hadamard | mean_attention_tv | +0.274 | [+0.155, +0.386] | +0.252 | [+0.111, +0.376] |
| factual | average | damage | +0.067 | [-0.069, +0.193] | +0.050 | [-0.076, +0.168] |
| factual | average | score_relative_l2 | +0.459 | [+0.360, +0.558] | +0.470 | [+0.385, +0.563] |
| factual | average | output_relative_l2 | +0.067 | [-0.062, +0.194] | +0.085 | [-0.054, +0.217] |
| factual | average | mean_attention_tv | +0.287 | [+0.173, +0.396] | +0.300 | [+0.186, +0.406] |
| factual | worst | damage | +0.143 | [+0.051, +0.236] | +0.109 | [+0.020, +0.205] |
| factual | worst | score_relative_l2 | +0.421 | [+0.320, +0.525] | +0.434 | [+0.344, +0.531] |
| factual | worst | output_relative_l2 | +0.042 | [-0.087, +0.168] | +0.068 | [-0.066, +0.199] |
| factual | worst | mean_attention_tv | +0.291 | [+0.186, +0.392] | +0.301 | [+0.185, +0.404] |
| factual | geometry | damage | +0.006 | [-0.128, +0.125] | -0.020 | [-0.154, +0.103] |
| factual | geometry | score_relative_l2 | +0.462 | [+0.360, +0.564] | +0.476 | [+0.390, +0.571] |
| factual | geometry | output_relative_l2 | +0.019 | [-0.115, +0.148] | +0.032 | [-0.106, +0.168] |
| factual | geometry | mean_attention_tv | +0.189 | [+0.080, +0.291] | +0.202 | [+0.086, +0.314] |
| numerical | identity | damage | +0.026 | [-0.097, +0.160] | +0.035 | [-0.086, +0.167] |
| numerical | identity | score_relative_l2 | +0.351 | [+0.247, +0.453] | +0.371 | [+0.272, +0.474] |
| numerical | identity | output_relative_l2 | +0.264 | [+0.121, +0.404] | +0.262 | [+0.122, +0.414] |
| numerical | identity | mean_attention_tv | +0.291 | [+0.191, +0.394] | +0.325 | [+0.230, +0.428] |
| numerical | hadamard | damage | +0.071 | [-0.082, +0.225] | +0.100 | [-0.064, +0.260] |
| numerical | hadamard | score_relative_l2 | +0.364 | [+0.239, +0.485] | +0.359 | [+0.253, +0.468] |
| numerical | hadamard | output_relative_l2 | +0.149 | [-0.004, +0.302] | +0.106 | [-0.042, +0.262] |
| numerical | hadamard | mean_attention_tv | +0.380 | [+0.260, +0.496] | +0.380 | [+0.266, +0.493] |
| numerical | average | damage | -0.086 | [-0.224, +0.059] | -0.069 | [-0.203, +0.058] |
| numerical | average | score_relative_l2 | +0.263 | [+0.140, +0.392] | +0.321 | [+0.215, +0.433] |
| numerical | average | output_relative_l2 | +0.206 | [+0.033, +0.368] | +0.200 | [+0.025, +0.357] |
| numerical | average | mean_attention_tv | +0.383 | [+0.277, +0.483] | +0.409 | [+0.301, +0.508] |
| numerical | worst | damage | +0.054 | [-0.112, +0.218] | +0.042 | [-0.117, +0.201] |
| numerical | worst | score_relative_l2 | +0.282 | [+0.150, +0.411] | +0.340 | [+0.236, +0.450] |
| numerical | worst | output_relative_l2 | +0.141 | [-0.020, +0.294] | +0.142 | [-0.034, +0.301] |
| numerical | worst | mean_attention_tv | +0.391 | [+0.278, +0.500] | +0.425 | [+0.319, +0.527] |
| numerical | geometry | damage | +0.024 | [-0.122, +0.176] | +0.030 | [-0.092, +0.160] |
| numerical | geometry | score_relative_l2 | +0.257 | [+0.136, +0.384] | +0.313 | [+0.212, +0.425] |
| numerical | geometry | output_relative_l2 | +0.169 | [+0.026, +0.310] | +0.159 | [+0.013, +0.301] |
| numerical | geometry | mean_attention_tv | +0.338 | [+0.206, +0.471] | +0.386 | [+0.264, +0.516] |
| distractor | identity | damage | +0.085 | [-0.040, +0.212] | +0.036 | [-0.101, +0.179] |
| distractor | identity | score_relative_l2 | +0.530 | [+0.453, +0.609] | +0.540 | [+0.476, +0.616] |
| distractor | identity | output_relative_l2 | +0.244 | [+0.129, +0.358] | +0.254 | [+0.137, +0.375] |
| distractor | identity | mean_attention_tv | +0.248 | [+0.172, +0.333] | +0.247 | [+0.161, +0.336] |
| distractor | hadamard | damage | +0.084 | [-0.077, +0.238] | +0.096 | [-0.071, +0.241] |
| distractor | hadamard | score_relative_l2 | +0.474 | [+0.394, +0.559] | +0.466 | [+0.388, +0.556] |
| distractor | hadamard | output_relative_l2 | -0.100 | [-0.233, +0.026] | -0.097 | [-0.233, +0.021] |
| distractor | hadamard | mean_attention_tv | +0.209 | [+0.094, +0.312] | +0.181 | [+0.051, +0.290] |
| distractor | average | damage | -0.032 | [-0.122, +0.066] | -0.029 | [-0.130, +0.073] |
| distractor | average | score_relative_l2 | +0.377 | [+0.275, +0.483] | +0.396 | [+0.309, +0.494] |
| distractor | average | output_relative_l2 | +0.042 | [-0.092, +0.180] | +0.071 | [-0.079, +0.214] |
| distractor | average | mean_attention_tv | +0.247 | [+0.145, +0.346] | +0.251 | [+0.151, +0.339] |
| distractor | worst | damage | -0.016 | [-0.155, +0.102] | -0.019 | [-0.143, +0.094] |
| distractor | worst | score_relative_l2 | +0.362 | [+0.266, +0.468] | +0.387 | [+0.303, +0.484] |
| distractor | worst | output_relative_l2 | +0.102 | [-0.040, +0.241] | +0.155 | [+0.011, +0.290] |
| distractor | worst | mean_attention_tv | +0.298 | [+0.196, +0.395] | +0.336 | [+0.239, +0.429] |
| distractor | geometry | damage | +0.062 | [-0.092, +0.209] | +0.056 | [-0.100, +0.205] |
| distractor | geometry | score_relative_l2 | +0.406 | [+0.311, +0.509] | +0.431 | [+0.354, +0.518] |
| distractor | geometry | output_relative_l2 | +0.096 | [-0.021, +0.216] | +0.137 | [+0.005, +0.259] |
| distractor | geometry | mean_attention_tv | +0.223 | [+0.108, +0.338] | +0.244 | [+0.129, +0.357] |

Positive correlations with damage indicate greater risk at higher coverage. Local score/output/TV describe fixed-tensor replay. Adjustment accounts for the observed type and length groups only.

The historical analysis stored stratum counts and question-level records. No v2 teacher-forced NLL records were available for this analysis.

## Audit

All 917 protected digests matched. Each fold contained 216 questions with 36 layer records. Membership, data separation, thresholds and provenance passed checks. CUDA remained uninitialized.

## Interpretation

### V2 reduced damage across the folds

Hadamard damaged 62/202, 74/199 and 58/211 BF16-correct answers across folds. Counts fell to 21, 20 and 12 for Average, 21, 26 and 7 for Worst-type and 17, 20 and 14 for Geometric, with the same denominators.

In the numerical holdout, Average and Geometric both damaged 20 correct answers but repaired six and four BF16 errors respectively. Their totals were 185 and 183.

The following validation comparisons use the other two permitted types in each named holdout.

| Excluded type | Low-coverage damage rate | Damage rate in remaining questions | Low minus remaining | Original 95% interval |
|---|---|---|---|---|
| factual | 0/22 = 0.00% | 17/180 = 9.44% | -9.44 pp | [-13.83,-5.75] |
| numerical | 4/29 = 13.79% | 16/170 = 9.41% | +4.38 pp | [-9.55,+18.18] |
| distractor | 1/21 = 4.76% | 13/190 = 6.84% | -2.08 pp | [-10.00,+10.20] |

Of nine learned-method/fold risk-difference intervals, three were wholly negative and six included zero. All three negative intervals had zero low-coverage events (factual Worst-type/Geometric and distractor Average). Empirical resampling cannot recover unobserved rare events.

For Geometric, damage correlations were +0.006, +0.024 and +0.062, or −0.020, +0.030 and +0.055 after adjustment. All intervals included zero. Only factual/Worst-type had an interval excluding zero across the nine learned contrasts, in the positive direction.

### Coverage and local error

Coverage versus Geometric local score error had Spearman correlations +0.462, +0.257 and +0.406. Raw and adjusted intervals were positive. All nine learned method/fold combinations also had positive score-error and TV intervals.

Geometric output-error correlations were +0.019, +0.169 and +0.096. Only the numerical raw interval excluded zero. The adjusted numerical and distractor intervals were positive. Damage correlations were near zero.

Threshold-group comparisons and full-distribution rank correlations measure different features. Zero events in the factual/Geometric low-coverage tail can coexist with near-zero overall rank correlation.

### Implications for testing

The geometric loss can be optimized and improve over Hadamard. The validation evidence did not establish a consistent extra advantage among learned methods or justify use of coverage for risk prediction, weighting or selection.

Freeze the three objectives, fitted matrices and coverage metric for Step 6. Held-out evaluation uses fresh test documents.

The folds share documents and use one model and synthetic benchmark. Two distractor/Worst-type damage draws were undefined because damage was constant, leaving 1,998 valid draws. Other correlations retained 2,000.
