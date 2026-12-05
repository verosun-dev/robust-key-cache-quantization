# Pilot protocol for the second-generation optimizer

This revision changes the optimizer while retaining the three original losses, radius 0.05, 4-bit/group-32 setting, 90% coverage energy rule and frozen fold-specific 10th-percentile thresholds.

Select nine fitting and nine distinct validation documents per fold (36 questions on each side) using domain/length strata, a position Latin square and document-ID order. Slice the original Q/K features. The held-out type is excluded on both sides.

All three losses share features, initialization and the following update rule.

1. For each round, accumulate the full nine-document STE gradient. Worst-type takes the maximum after averaging each type over all documents. Average the subgradients at exact ties.
2. Project G onto the tangent space as P=G−R sym(RᵀG) and normalize the negative direction by its Frobenius norm.
3. Form QR candidates at relative steps 0.032, 0.008, 0.002 and 0.0005, scaling the tangent step by the matrix norm and using the positive-diagonal convention.
4. Evaluate all four candidates using hard quantization and accept the best only if it improves by more than 1e-8. Keep the current matrix otherwise.
5. Complete 24 rounds. Retain the last accepted matrix, allowing the initial Hadamard. Validation plays no role in checkpoint selection.

Each method/fold receives 24 full gradient passes (216 document visits) and 98 hard-objective passes (882 visits), including initial and final checks. A separate nine-document audit verifies the original loss. Wall time and FLOPs can differ by objective.

Pilot criteria were at least three accepted updates, at least 1% loss reduction, finite values and orthogonality residual below 1e-5. All three methods in a fold had to pass before its validation comparison. All fits finished before answer evaluation. Accepted loss is monotone by construction.

The historical runner froze IDs, paths, budgets and thresholds in its protocol before starting a new output directory. The pilot was independent of full-fold and test execution.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/run_rotation_v2_pilot.py --prepare
.\.venv\Scripts\python.exe -X utf8 scripts/run_rotation_v2_pilot.py --run <new-output-directory>
.\.venv\Scripts\python.exe -X utf8 scripts/summarize_rotation_v2.py <new-output-directory>
```
