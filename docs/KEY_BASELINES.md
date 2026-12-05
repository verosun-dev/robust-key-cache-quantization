# Fixed key-quantization baselines

Compare identity and fixed Hadamard coordinates under the same key quantizer. These controls anchor later comparisons with learned rotations.

## Validation results

The December 2, 2026 run covered 54 validation documents, 324 questions and 1,944 generations. [Validation report](../results/step4_validation_20261202_074107/report.md)

Correct counts were 306 for BF16, 304 for rotated BF16, 2 for Identity 4-bit, 116 for Hadamard 4-bit and 0 for both 2-bit settings. Hadamard 4-bit gained 35.19 pp over Identity (document-paired 95% interval 29.94 to 40.74), remaining 58.64 pp below BF16.

At 4 bits, mean relative key error fell from 15.97% to 9.72% and relative local attention-output error from 25.52% to 14.75%. The 2-bit error measures also fell, with zero correct answers under both coordinates.

Hadamard 4-bit scored 41/108 factual, 44/108 numerical and 31/108 distractor. Both additional errors under rotated BF16 occurred on distractors. Fold-specific selection must use only permitted types.

All 69,984 prefix checks passed, with 58,320 local errors, 9,720 key errors and 1,944 generations audited. Fourteen code tests and 144 independent NumPy checks passed. Validation inference took approximately 39 minutes on the original machine.

## Six prespecified modes

| Mode | Q/K transform | Low-bit key quantization | V |
|---|---|---|---|
| `bf16` | None | None | BF16 |
| `hadamard_bf16` | Fixed Hadamard | None (rotation rounding only) | BF16 |
| `identity_int4` | None | 4-bit | BF16 |
| `hadamard_int4` | Fixed Hadamard | 4-bit | BF16 |
| `identity_int2` | None | 2-bit | BF16 |
| `hadamard_int2` | Fixed Hadamard | 2-bit | BF16 |

The fixed rotation was the normalized 128 × 128 Sylvester Hadamard matrix, shared by all layers and KV heads. Rotation occurs after RoPE. Queries remain outside the low-bit quantizer.

## Quantizer

This early experiment used one interval per 128-dimensional key for one token and one physical KV head. For bit width b, define

\[
m=\min_j k_j,\quad M=\max_j k_j,\quad
\Delta=\frac{M-m}{2^b-1},
\]

\[
c_j=\operatorname{clip}\left(\operatorname{round}\frac{k_j-m}{\Delta},0,2^b-1\right),
\qquad \widehat{k}_j=m+\Delta c_j.
\]

The endpoints are included, giving four levels at 2 bits and 16 levels at 4 bits. Constant vectors reconstruct exactly. Range and step use FP32, with nearest-even rounding. Rotated coordinates first round to BF16.

Each key supplies its own minimum and maximum. There are no learned ranges, clipping ratios, protected channels or layer-specific settings.

The experiment uses simulated low-bit quantization. Attention reads reconstructed BF16 keys. The implementation measures numerical and retrieval effects without a packed low-bit cache or low-bit multiplication kernel.

## Reusing the common cache

Because independent prefill at different shapes can change BF16 rounding, the experiment uses the following procedure.

1. Verify the common prefix tokens and digest across the document's questions using the frozen tokenizer and prompt.
2. Run native BF16 prefill once for that prefix to obtain the canonical K/V tensors for 36 layers.
3. Construct each mode's cache from the same keys, rotating and quantizing as specified. All share native prefix values.
4. Clone the mode's cache for each question before appending its suffix.
5. Rotate and quantize each new suffix or generated key after RoPE, once at insertion.

This workflow computes the document context in BF16 and then quantizes the stored keys for later questions.

Later hidden states may diverge, so newly generated values may differ even though no method directly rotates or quantizes values.

## Three levels of evaluation

**Key reconstruction.** Invert the rotation before comparing the reconstructed common-prefix keys to the original using relative Frobenius/L2 error. A separate within-coordinate comparison isolates quantizer error.

**Local attention.** Replay frozen native Q/K/V with up to four question query rows across 36 layers, using the same causal mask and FP32 arithmetic. Record score, softmax, output and probability total-variation deviations.

**Answers.** Run complete greedy generation independently for every mode, capped at 32 new tokens, and score whole answers. Retain outputs that hit the generation limit and all BF16 errors.

Reported means weight layer/question or layer/document records equally. Local replay fixes Q/K/V. Full generation allows errors to propagate across layers and tokens.

## Relating geometric error to retrieval

For fixed Q, let the perturbation to the keys be E. The score error is

\[
\Delta S=\frac{QE^T}{\sqrt d}.
\]

Relative key reconstruction error alone leaves the alignment with a query unspecified. For the second moment of a type's query distribution, we have

\[
\mathbb E\|Eq\|_2^2/d=\operatorname{tr}(E\Sigma_t E^T)/d.
\]

This identity motivates the Average and Worst-type objectives. BF16 rotation also rounds queries, and later hidden states can change. The rotated BF16 control captures these additional effects.

Key error, local attention error and generated answer accuracy measure distinct outcomes.

## Dataset and analysis protocol

- Verify execution on nine development documents and 27 questions before using the fixed configuration on validation.
- Evaluate six modes on all 54 validation documents and 324 questions, producing 1,944 answers.
- Report each fold's 216 permitted validation questions from the frozen memberships.
- Reuse identical fixed-baseline predictions across folds. The union of validation types is descriptive only.
- At this stage the test set remained untouched and no rotations were fitted on calibration data. Bit widths, quantizers and generation budgets were prespecified.
- Use 10,000 paired whole-document bootstrap draws with seed 55904 and shared indices across methods.
- Intervals describe this synthetic validation experiment under its fixed settings.
- Two methods scoring zero on every question can yield a zero-width interval. This is a floor effect.

## Historical code and commands

| File | Contents |
|---|---|
| `configs/key_baselines_v1.json` | Six modes and settings fixed before the run |
| `scripts/key_quantization.py` | Quantization, shared-cache cloning and token generation |
| `scripts/run_key_baselines.py` | Development and validation runs, predictions and local errors |
| `scripts/summarize_key_baselines.py` | Manifest audit, rescoring, fold summaries and paired intervals |
| `scripts/audit_baseline_artifacts.py` | Independent checks of tokens, decoded text, stopping, scoring and source digests |
| `scripts/check_real_key_quantization.py` | Independent NumPy reconstruction on captured activations |
| `scripts/plot_key_baselines.py` | PNG and SVG plots from audited results |

Run in the original full experiment checkout.

```powershell
& './.venv/Scripts/python.exe' scripts/run_key_baselines.py --split development
# Substitute the new development output directory below.
& './.venv/Scripts/python.exe' scripts/summarize_key_baselines.py --run results/step4_development_20261202_073736
& './.venv/Scripts/python.exe' scripts/run_key_baselines.py --split validation --preflight results/step4_development_20261202_073736
# Substitute the new validation output directory below.
& './.venv/Scripts/python.exe' scripts/summarize_key_baselines.py --run results/step4_validation_20261202_074107
& './.venv/Scripts/python.exe' scripts/audit_baseline_artifacts.py --run results/step4_validation_20261202_074107
& './.venv/Scripts/python.exe' scripts/plot_key_baselines.py --run results/step4_validation_20261202_074107
```

The validation entry point checks that the development preflight succeeded with matching configuration and inference source. Each run uses a new directory.

The original summary recorded file digests, layer errors, prefix fingerprints, question IDs, predictions and source snapshots. Later attachments require a refreshed inventory.
