# Two diagnostics for the geometric objective

Keep 4-bit/group-32, rho=0.05, matrices and coverage definitions fixed. Only permitted fit/validation data enter the diagnostics. Candidate steps illustrate the loss surface without selecting deployment matrices or running inference.

## Cross-scoring, loss decomposition and step probes

### Data and probe scope

In each fold, cross-score its Identity, Hadamard, Average, Worst-type and Geometric matrices on the original 108 documents/432 questions. Normalize by reference score energy in each document/layer/head/type cell before equal averaging.

Decompose the geometric loss into A=z², B=2ρ|z|‖q‖‖e‖ and C=ρ²‖q‖²‖e‖², retaining hard quantization and BF16 rounding. Verify A+B+C cellwise and reproduce the original Hadamard and learned baseline losses.

| Excluded type | Matrix | A: base score error term | B: cross term | C: squared-radius term | Total loss | Change relative to Hadamard |
|---|---|---|---|---|---|---|
| factual | identity | 0.00414829 | 0.00338236 | 0.00107625 | 0.00860691 | +80.439% |
| factual | hadamard | 0.00214198 | 0.00194017 | 0.00068785 | 0.00476999 | +0.000% |
| factual | average | 0.00214198 | 0.00194017 | 0.00068785 | 0.00476999 | +0.000% |
| factual | worst | 0.00213020 | 0.00194940 | 0.00069767 | 0.00477727 | +0.153% |
| factual | geometry | 0.00214198 | 0.00194017 | 0.00068785 | 0.00476999 | +0.000% |
| numerical | identity | 0.00415203 | 0.00339006 | 0.00108042 | 0.00862251 | +79.500% |
| numerical | hadamard | 0.00215751 | 0.00195376 | 0.00069237 | 0.00480363 | +0.000% |
| numerical | average | 0.00215751 | 0.00195376 | 0.00069237 | 0.00480363 | +0.000% |
| numerical | worst | 0.00213931 | 0.00196815 | 0.00070887 | 0.00481632 | +0.264% |
| numerical | geometry | 0.00215751 | 0.00195376 | 0.00069237 | 0.00480363 | +0.000% |
| distractor | identity | 0.00414354 | 0.00337922 | 0.00107553 | 0.00859830 | +80.353% |
| distractor | hadamard | 0.00214086 | 0.00193914 | 0.00068749 | 0.00476749 | +0.000% |
| distractor | average | 0.00211125 | 0.00194642 | 0.00070222 | 0.00475989 | -0.159% |
| distractor | worst | 0.00213922 | 0.00196329 | 0.00070531 | 0.00480783 | +0.846% |
| distractor | geometry | 0.00214086 | 0.00193914 | 0.00068749 | 0.00476749 | +0.000% |

Historical cross_scores.json and cross_score_cells.safetensors record type-level and cell-level results.

### Small-step probes

From Hadamard, compare the original first minibatch Adam direction, the negative full-gradient tangent projection and a seeded random tangent direction. Match their global Frobenius norms. Evaluate ±1, ±1/4, ±1/16 and ±1/64 per direction after QR: 24 hard-loss points per fold.

Use G_tan=G−H sym(HᵀG). The STE prediction takes the inner product of the full gradient with the actual QR displacement and approximates the direction of change for a discontinuous hard objective.

| Excluded type | Direction | Descending forward steps / 4 | Descending steps / 8 | Alpha with lowest loss in this direction | Minimum relative change |
|---|---|---|---|---|---|
| factual | original_first_batch_adam | 3 | 4 | 0.25 | -0.2620% |
| factual | negative_full_calibration_tangent_gradient | 4 | 4 | 1.0 | -5.7777% |
| factual | seeded_random_tangent | 1 | 4 | -1.0 | -0.0790% |
| numerical | original_first_batch_adam | 3 | 5 | 0.25 | -0.2309% |
| numerical | negative_full_calibration_tangent_gradient | 4 | 4 | 1.0 | -6.1655% |
| numerical | seeded_random_tangent | 1 | 4 | -1.0 | -0.1308% |
| distractor | original_first_batch_adam | 3 | 6 | 0.25 | -0.1774% |
| distractor | negative_full_calibration_tangent_gradient | 4 | 4 | 1.0 | -5.8440% |
| distractor | seeded_random_tangent | 1 | 4 | -0.25 | -0.0828% |

A decrease exceeds 1e-8. The original probes recorded loss components, predicted and actual displacements. The fixed grid selected no matrix for inference.

| Excluded type | Full STE gradient norm | Tangent gradient norm | Tangent / ambient norm | First Adam displacement norm |
|---|---|---|---|---|
| factual | 0.00289169 | 0.000466361 | 0.1613 | 3.1030 |
| numerical | 0.00286785 | 0.00046533 | 0.1623 | 3.1066 |
| distractor | 0.0029003 | 0.000465465 | 0.1605 | 3.1032 |

The original run plotted the cross-scores and step curves.

## Coverage and additional quantization damage

### Conditional damage on independent validation documents

Each fold has 216 permitted questions from 54 documents. Apply the fixed calibration 10th-percentile threshold. Divide damage counts by BF16-correct questions and report repairs separately.

| Excluded type | Method | Low coverage, damaged / eligible | Remaining, damaged / eligible | Low minus remaining (pp) | Document bootstrap 95% interval (pp) | Total repaired |
|---|---|---|---|---|---|---|
| factual | identity | 2/22 | 34/180 | -9.80 | [-20.556, +3.511] | 1 |
| factual | hadamard | 4/22 | 58/180 | -14.04 | [-30.796, +5.180] | 2 |
| factual | average | 4/22 | 58/180 | -14.04 | [-30.796, +5.180] | 2 |
| factual | worst | 1/22 | 55/180 | -26.01 | [-37.697, -12.740] | 1 |
| factual | geometry | 4/22 | 58/180 | -14.04 | [-30.796, +5.180] | 2 |
| numerical | identity | 6/29 | 58/170 | -13.43 | [-29.963, +5.425] | 3 |
| numerical | hadamard | 9/29 | 65/170 | -7.20 | [-29.286, +17.246] | 4 |
| numerical | average | 9/29 | 65/170 | -7.20 | [-29.286, +17.246] | 4 |
| numerical | worst | 7/29 | 44/170 | -1.74 | [-17.454, +13.208] | 3 |
| numerical | geometry | 9/29 | 65/170 | -7.20 | [-29.286, +17.246] | 4 |
| distractor | identity | 2/21 | 42/190 | -12.58 | [-23.166, +0.985] | 2 |
| distractor | hadamard | 3/21 | 55/190 | -14.66 | [-29.708, +2.273] | 2 |
| distractor | average | 3/21 | 56/190 | -15.19 | [-30.649, +3.868] | 0 |
| distractor | worst | 7/21 | 49/190 | +7.54 | [-11.671, +28.039] | 1 |
| distractor | geometry | 3/21 | 55/190 | -14.66 | [-29.708, +2.273] | 2 |

Resample whole documents 2,000 times within each fold. Compare low and remaining groups within the same draw. Report exploratory unadjusted intervals separately for the correlated folds.

### Continuous associations

The table reports fixed Hadamard. Damage uses BF16-correct questions, and local errors use all 216. Adjusted rank correlations remove type-by-length means after ranking, repeated in every bootstrap draw.

| Excluded type | Metric | Spearman | 95% interval | Rank correlation adjusted for type and length | Adjusted 95% interval |
|---|---|---|---|---|---|
| factual | damage | +0.181 | [+0.038, +0.303] | +0.178 | [+0.026, +0.306] |
| factual | score_relative_l2 | +0.512 | [+0.429, +0.594] | +0.505 | [+0.427, +0.595] |
| factual | output_relative_l2 | -0.064 | [-0.198, +0.065] | -0.063 | [-0.205, +0.065] |
| factual | mean_attention_tv | +0.274 | [+0.155, +0.386] | +0.252 | [+0.111, +0.376] |
| numerical | damage | +0.071 | [-0.082, +0.225] | +0.100 | [-0.064, +0.260] |
| numerical | score_relative_l2 | +0.364 | [+0.239, +0.485] | +0.359 | [+0.253, +0.468] |
| numerical | output_relative_l2 | +0.149 | [-0.004, +0.302] | +0.106 | [-0.042, +0.262] |
| numerical | mean_attention_tv | +0.380 | [+0.260, +0.496] | +0.380 | [+0.266, +0.493] |
| distractor | damage | +0.084 | [-0.077, +0.238] | +0.096 | [-0.071, +0.241] |
| distractor | score_relative_l2 | +0.474 | [+0.394, +0.559] | +0.466 | [+0.388, +0.556] |
| distractor | output_relative_l2 | -0.100 | [-0.233, +0.026] | -0.097 | [-0.233, +0.021] |
| distractor | mean_attention_tv | +0.209 | [+0.094, +0.312] | +0.181 | [+0.051, +0.290] |

The original run stored stratified counts and aligned question records. Local errors reflect native fixed-tensor attention replay.

The original report also plotted coverage versus damage.

### Coverage and increased answer NLL on calibration data

Use prior teacher-forcing records for nine calibration documents and 36 questions per fold, paired with their frozen coverage. NLL increase equals quantized minus BF16 NLL. Geometric shared Hadamard's matrix at this stage. Full validation NLL was unavailable.

| Excluded type | Method | Mean increase in NLL | Spearman correlation of coverage with NLL increase | 95% interval |
|---|---|---|---|---|
| factual | identity | +0.1626 | +0.428 | [+0.237, +0.611] |
| factual | hadamard | +1.5363 | +0.100 | [-0.189, +0.388] |
| factual | average | +1.5363 | +0.100 | [-0.189, +0.388] |
| factual | worst | +0.7944 | +0.255 | [+0.022, +0.527] |
| numerical | identity | +0.3947 | +0.323 | [-0.260, +0.671] |
| numerical | hadamard | +2.3609 | +0.222 | [-0.247, +0.615] |
| numerical | average | +2.3609 | +0.222 | [-0.247, +0.615] |
| numerical | worst | +0.9644 | +0.164 | [-0.179, +0.524] |
| distractor | identity | +0.2321 | +0.316 | [+0.086, +0.528] |
| distractor | hadamard | +1.3347 | -0.018 | [-0.397, +0.330] |
| distractor | average | +1.1806 | +0.071 | [-0.202, +0.343] |
| distractor | worst | +0.9663 | +0.138 | [-0.233, +0.495] |

The nine-document intervals give only coarse uncertainty on calibration data.

## Audit and scope

All 475 protected file and code digests matched the prespecified protocol. Feature hashes, permitted IDs, legacy objectives, decompositions and orthogonality passed. After 72 probes the recomputed Hadamard cells matched exactly. The original matrices were retained.

A single step with lower loss establishes neither global convergence nor better answers. Coverage associations are observational and cannot justify cross-fold tuning.

## Interpretation and next experiment

### Evidence for an optimization problem

All four forward tangent steps lowered hard loss in each fold. At alpha=1 losses fell 5.778%, 6.166% and 5.844%, with all three components decreasing. The original evaluator independently reproduced six fixed points within 1e-8.

At the original first Adam step, losses rose 0.276%, 0.011% and 0.102%. Quarter steps reduced them 0.262%, 0.231% and 0.177%. This indicates a step-scale issue at initialization. Old checkpoints sampled only every eighth step.

The tangent norm was about 16% of the ambient norm. This ratio describes norms, while Adam preconditioning and the QR map also affect the actual displacement.

The tangent probe used the full calibration gradient and Adam used the first eight documents. They also differ in preconditioning, projection and allocation across heads. Matching global norms isolates no single causal factor.

### Robust terms change candidate rankings

At Hadamard the cross and radius terms contributed about 55% of total loss. Each Worst-type matrix reduced the base score term while increasing the full geometric objective by 0.153%, 0.264% and 0.846% across folds.

The distractor-holdout Average matrix reduced geometric loss by 0.159% relative to Hadamard but scored 152/216 versus 155/216 on validation. The candidate and tangent probes show room for optimization while motivating separate answer evaluation.

### Limited evidence for a low-coverage risk rule

Hadamard damage rates in low-coverage groups were 4/22, 9/29 and 3/21. Remaining groups had 58/180, 65/170 and 55/190. All paired risk-difference intervals included zero.

Hadamard coverage/damage rank correlations were +0.181, +0.071 and +0.084, or +0.178, +0.100 and +0.096 after adjustment. Only the first exploratory interval excluded zero, in the direction opposite the proposed low-coverage risk rule.

Coverage correlated positively with Hadamard local score error (+0.512, +0.364, +0.474) even after adjustment. Output-error associations varied and all intervals included zero. Coverage/NLL-increase correlations on nine calibration documents were +0.100, +0.222 and −0.018, with wide intervals crossing zero.

### Proposed optimizer pilot

Test feasible orthogonal updates and controlled step sizes on the frozen losses. Prespecify the budget, including gradient document visits and hard-loss evaluations, and use the same optimizer for all three objectives.

Evaluate permitted-type answers and attention error after stable hard-loss reductions. Keep coverage frozen as an explanatory variable. At this stage, v2 and final-test evaluation had yet to run.

In the historical checkout, run run_geometry_diagnostics.py with --prepare and --run, then verify_geometry_diagnostics.py and summarize_geometry_diagnostics.py on the new output directory. The protocol records the grid, paths and seed.
