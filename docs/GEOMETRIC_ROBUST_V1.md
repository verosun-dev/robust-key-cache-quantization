# Geometric loss and query coverage

The configuration was frozen before training (SHA-256 4aff38295c5e850f029c2e26bc2446ec8271267091b0c6f1b9156a16af9a8299). This phase fixed the radius without validation search or final-test inference.

## Geometric objective

Let q and k be captured BF16 row vectors and R the orthogonal matrix for the layer and physical KV head. Round rotated vectors to BF16, quantize keys at 4 bits in groups of 32, and reconstruct them in BF16.

```
q_rot = BF16(q R.T)
k_hat_rot = Quant_group32(BF16(k R.T))
z = q_rot dot k_hat_rot - q dot k
e = k_hat_rot R - k
radius(q) = 0.05 * norm(q)
pair_loss = (abs(z) + radius(q) * norm(e))^2
```

Average the sampled pair losses within each document/layer/head/type cell and divide by the mean squared reference score (floor 1e-12). Give documents, layers, heads and permitted types equal weight. The common attention scaling factor cancels.

For the affine residual z + delta_q · e, the expression gives the maximum squared residual over a ball of radius 0.05 times the query norm. It freezes rounding at the base point. Each pair gets its own adverse perturbation, making the average conservative relative to a shared perturbation.

The 5% radius was fixed in advance. The ball includes every direction. At zero radius the loss reduces to the original average score-error loss, as verified on a nontrivial random rotation.

## Initialization, budgets and checkpoints

The first-generation optimizer shared Step 5 features, question IDs, initialization and batch indices. It used Adam at 0.003, gradient clipping at 1 and QR after each update, with 64 pilot or 128 full updates. Hard evaluation every eight steps yielded 9 or 17 candidate checkpoints including step zero, followed by one recheck.

The straight-through estimator (STE) supplies gradients. Selection uses hard quantization. Budgets match updates, batches and candidate evaluations. Computation time can vary by loss. Coverage is a separate diagnostic.

Expansion required finite nonzero gradients, real matrix updates, orthogonality residual below 1e-5, reproducible hard loss and matching development controls. Hadamard remained eligible if no candidate improved it.

## Query coverage

Fit a separate directional basis per layer and KV head using four sampled question tokens and all associated GQA query heads from permitted calibration types. Normalize queries to unit length and form their uncentered second moment.

Sort eigenvalues in descending order and take the smallest rank explaining 90% of total energy. Let U contain those leading eigenvectors. For a nonzero query, the coverage is

`coverage(q) = norm(U.T q)^2 / norm(q)^2`。

Assign zero coverage to a zero query and clip numerical values to [0,1]. Average equally over sampled tokens, heads and all 36 layers. Freeze the calibration 10th percentile as the fold's low-coverage threshold.

All methods share coverage from native BF16 queries. Rotating the query and basis together preserves coverage. Coverage describes directions, while quantization sensitivity also depends on key error.

The pilot used three development fitting documents (six questions) and six other development documents (12 evaluation questions), excluding numerical queries. Full folds used 108 calibration documents/432 questions and 54 validation documents/216 questions. Settings were frozen before test evaluation.

## Historical reproduction commands

```
python scripts/learn_geometric.py --features <original-feature-directory> --baseline-training <original-average-worst-training-directory> --frozen configs/geometric_robust_v1.json
python scripts/evaluate_geometric.py --kind pilot --heldout numerical --group 32 --training <geometry-training-directory>
python scripts/run_geometric_folds.py --pilot-evaluation <completed-pilot-evaluation-directory>
```

Full training required a completed pilot. The historical runner created new output directories and regenerated BF16, Hadamard and Geometric answers, comparing to archived Identity, Average and Worst-type. BF16 and Hadamard controls had to match token for token.
