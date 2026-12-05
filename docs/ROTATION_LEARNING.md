# Grouped quantization and learned orthogonal rotations

This phase added a development group-size check and a frozen fitting protocol. The earlier Step 4 baselines were retained for comparison. Final test inference came later.

## Group size on development data

Compare identity and full-dimensional Hadamard at group sizes 32, 64 and 128 on nine development documents and 27 questions. Include BF16 and Hadamard-BF16. Apply the 128-dimensional rotation before grouping.

For each group with extrema m and M, use s=(M−m)/15, round the clipped level index to the nearest integer and reconstruct as sq+m. Constant groups reconstruct exactly. Use FP32 arithmetic and BF16 reconstruction. The storage estimate assigns two FP32 metadata values per group.

Select by mean Identity/Hadamard accuracy, then smaller relative attention-output error, then lower metadata cost. Group size 32 won and was frozen before the formal folds. This check used 4 bits only.

## Parameters and objectives

Using row vectors, apply Q′=QRᵀ and K′=KRᵀ after RoPE and before cache insertion. Eight query heads share each KV head's rotation. Across 36 layers and two KV heads, 72 orthogonal 128 × 128 matrices are shared across documents and query types. Values retain their native coordinates.

In exact arithmetic Q′K′ᵀ=QKᵀ. Quantization breaks that equivalence. The feasible space for the 72 matrices is a product of copies of O(128).

For type t, document d, layer l and KV head h, write S=QKᵀ and Ŝ=(QRᵀ) quant(KRᵀ)ᵀ.

```
e[d,l,h,t] = mean((S_hat - S)^2) / max(mean(S^2), 1e-12)
L[t] = mean_over_d_l_h(e[d,l,h,t])
average objective = mean_t L[t]
worst objective   = max_t L[t]
```

The usual attention scale cancels from this relative squared error. Worst-type operates on mean errors for the two permitted types. Answer accuracy is evaluated separately.

Sample 128 prefix keys per document and four question query tokens per question, including all associated heads, independently of answer annotations. Full feature shapes were K [108,36,2,128,128] and Q [108,36,2,2,64,128]. The 64 query rows combine two questions, four tokens and eight heads. The BF16 model remains frozen.

The pilot used three fitting documents/six questions and six other evaluation documents/12 questions, excluding numerical queries. Each full fold used 108 fitting documents/432 questions and 54 validation documents/216 questions. Each fit starts anew from the same Hadamard.

## First-generation optimizer and checkpoint selection

- Both objectives share Hadamard initialization, seed 55905, batch order and document batch size up to eight.
- Adam uses learning rate 0.003, betas (0.9, 0.999), epsilon 1e-8 and gradient-norm clipping at 1.
- Retract by QR after each update with positive diagonal convention. Check max(abs(R Rᵀ − I)) in FP64 against 1e-5.
- Run 64 pilot or 128 full updates. Use STE for the rounding gradient, real quantization on the forward pass and BF16 rounding after Q/K rotation.
- Re-evaluate the full hard calibration objective every eight steps. Include step zero and select the lowest. Hadamard remains eligible.
- The pilot compares nine candidates and the full run 17, each followed by a recheck of the selected checkpoint.

This projected Adam scheme uses QR retraction. The STE gradient is biased. Nonzero gradients alone do not establish improvement in hard loss.

## Evaluation and separation of data

Compute native BF16 prefill once per document, clone the prefix for every question and method, and process each new key once. All methods share prefix values, with later values free to diverge. Check all 36 prefix layers after each answer. Fixed and learned matrices have identical contiguous per-head layouts.

Local replay fixes native Q/K/V, up to four question tokens and all visible keys. Compare relative score L2, probability total variation and relative output L2. Invert the rotation for native-coordinate key errors. Full answer generation also includes error propagation.

Report each fold's permitted validation types separately with document-paired bootstrap intervals. Folds reuse some questions. Validation summaries do not feed back into fitting.

A few old and new group-128 Hadamard answers differed because shared versus contiguous per-head layouts round single-token BF16 queries differently. All 216 answers in the repeated development run matched token for token within the new protocol.

## Historical reproduction commands

These commands use the original full checkout, local virtual environment and pinned offline Qwen2.5-3B-Instruct snapshot.

```powershell
# Start a new development group-size run.
./.venv/Scripts/python.exe -X utf8 -u scripts/run_rotation_evaluation.py --kind group_check

# Replace the feature and fit paths with the preceding runs' output directories.
./.venv/Scripts/python.exe -X utf8 -u scripts/capture_rotation_training.py --stage pilot --heldout numerical
./.venv/Scripts/python.exe -X utf8 -u scripts/learn_rotations.py --features <features> --frozen configs/step5_frozen_v1.json
./.venv/Scripts/python.exe -X utf8 -u scripts/run_rotation_evaluation.py --kind pilot --heldout numerical --group 32 --training <learning>

# After pilot validation, use the same frozen settings in all three folds.
./.venv/Scripts/python.exe -X utf8 -u scripts/run_step5_folds.py --frozen configs/step5_frozen_v1.json --pilot-evaluation <pilot-evaluation>

# Read existing results, audit, summarize and plot.
./.venv/Scripts/python.exe -X utf8 scripts/summarize_rotation_study.py --group <group-check> --pilot <pilot-evaluation> --pipeline <fold-pipeline>
```

Timestamped directories preserve completed and failed runs. The original Windows commands use explicit UTF-8 for paths and subprocess output. Research changes to the frozen configuration require a new version.

## Storage accounting

At group size 32 a 128-dimensional key needs 64 payload bytes and 32 metadata bytes, totaling 96 bytes or six effective bits per element. Theoretical reductions are 2.667× for keys and 1.455× for keys plus BF16 values. The implementation stores reconstructed BF16 tensors. Each learned FP32 rotation set adds 4.5 MiB. All comparisons use explicit matrices.
