# Error cases, geometric interpretation and research conclusions

The analysis joins frozen test predictions, local errors and original records for every question and selects 20 cases deterministically. Learned rotations improve held-out retrieval here. The geometric objective adds a factual gain in one comparison, and coverage alone has limited evidence as a damage predictor.

All analyses use the existing 4-bit/group-32 results, scores, bases and thresholds. Subgroup and case findings are descriptive analyses performed after observing the test.

## Analysis procedure

1. Join each question, reference answer, six generated answers, fold-specific coverage and local errors. Analyze each fold's 432 seen and 216 unseen questions separately.
2. Check 11,664 logical predictions against saved scores, IDs, prompt hashes and roles. Verify 9,720 fold/question/quantized-method means against their 36 layer records.
3. Count repairs and damage relative to native BF16. Net correct-answer change equals repairs minus damage.
4. Classify incorrect outputs by exact field matches to a designated foil, another record's corresponding field or a different field. Preserve unmatched strings as unexplained.
5. Stratify questions by type, length, domain and target position. Count disagreements between local-error and answer rankings. Plot coverage/error scatter and 36-layer error profiles.
6. For nine case categories per fold, select the lexicographically first eligible held-out ID. Merge overlaps into 20 fold/question cases and record all candidate counts, including zeros.

Case rules were fixed before this analysis but after viewing Step 6 summaries. Sorting IDs favors the projects domain. The examples illustrate mechanisms to investigate while full counts estimate frequency. Intervals come directly from Step 6.

## Transfer to held-out types

Each rotation was fitted and validated on the other two types. Each column contains 216 questions of the fully held-out type.

| Method | factual | numerical | distractor |
| --- | --- | --- | --- |
| BF16 reference | 212 / 216 | 215 / 216 | 190 / 216 |
| Identity | 147 / 216 | 195 / 216 | 130 / 216 |
| Fixed Hadamard | 138 / 216 | 178 / 216 | 120 / 216 |
| Learned average loss | 195 / 216 | 209 / 216 | 168 / 216 |
| Learned worst-type loss | 186 / 216 | 205 / 216 | 173 / 216 |
| Learned geometric loss | 204 / 216 | 210 / 216 | 168 / 216 |

All nine learned-versus-Hadamard comparisons gained 12.50–30.56 pp, with individual paired 95% intervals above zero. These are unadjusted comparisons for one model, synthetic benchmark, bit width and grouping.

Hadamard reduced local errors yet scored below Identity in every fold. Some BF16-correct answers were damaged even by learned rotations.

## What does the geometric objective add?

### Counts in both directions

| Held-out type | Average wrong → Geometric correct | Average correct → Geometric wrong | Geometric minus Average | Worst-type wrong → Geometric correct | Worst-type correct → Geometric wrong | Geometric minus Worst-type |
| --- | --- | --- | --- | --- | --- | --- |
| factual | 16 | 7 | +9 | 24 | 6 | +18 |
| numerical | 5 | 4 | +1 | 9 | 4 | +5 |
| distractor | 24 | 24 | 0 | 21 | 26 | −5 |

Average and Geometric each scored 168 on distractors. Switching to Geometric repaired 24 and damaged 24. Its five-answer net deficit against Worst-type likewise reflects changes in both directions.

On factual retrieval Geometric beat Worst-type by 8.33 pp [3.70, 12.96] and Average by 4.17 pp [0.00, 8.80]. On numerical and distractor tasks its intervals against both alternatives include zero.

Under matched initialization and budgets, v2 reduced all three calibration losses and used updated matrices. Differences in test performance persist after escaping the initial Hadamard point. The optimization provides no global optimality guarantee.

### A successful and an unsuccessful retrieval

**Correctly distinguishing similar entities**

The target in v1_test_projects_medium_middle_02_distractor_1 appears in this record.

> For project Cacedohe, the approved budget is 783644 dollars; the registered coordinator is Hazel Wright.

The similar entity Cacedoha has coordinator Leah Taylor. BF16 answered correctly. Identity, Hadamard, Average and Worst-type returned Leah Taylor. Geometric returned “Hazel wright,” correct under frozen case-insensitive scoring, with local output error 0.10088 versus 0.10166 for Worst-type.

**A lower local error followed by a foil answer**

In v1_test_projects_long_late_00_distractor_1, Zibekisi's coordinator is Eva Morgan. The similar Zibekiso lists Nora Stone.

| Method | Output | Correct | Relative local output L2 |
| --- | --- | --- | --- |
| BF16 | Eva Morgan | Yes | Reference |
| Average | Eva Morgan | Yes | 0.09943 |
| Worst-type | Eva Morgan | Yes | 0.10561 |
| Geometric | Nora Stone | No | 0.10041 |

Geometric had a lower local error than Worst-type yet gave the foil answer. Coverage 0.90286 exceeded the frozen threshold 0.88773.

Among BF16-correct held-out distractors, Worst-type alone beat Geometric on 20 questions, with Geometric's error lower on 13. In the reverse direction, Geometric alone beat Worst-type on 18, with smaller error on nine. These counts condition on BF16 correctness.

### Errors beyond selecting the wrong fact

Of 48 Geometric distractor errors, 22 exactly matched the foil answer, six matched another record's corresponding field and 20 had no exact field match. Nineteen of BF16's 26 errors also matched the foil.

Of 12 Geometric factual errors, three matched another record and nine matched no field. Of six numerical errors, one matched another record's number and five matched no field. These are string relationships.

Other observed errors included 6054457 for 605457, Veraera Shaw for Vera Shaw, UNKNOWN, and extra text around a correct answer. All retained their original whole-answer scores. The endpoint measures exact retrieval and output formatting together.

## Why coverage has limited predictive value

| Held-out type | Low-coverage unseen questions | Low-coverage seen questions | Geometric correct | Damaged among low-coverage BF16-correct answers |
| --- | --- | --- | --- | --- |
| factual | 5 / 216 | 54 / 432 | 204 / 216 | 0 / 4 |
| numerical | 200 / 216 | 58 / 432 | 210 / 216 | 5 / 199 |
| distractor | 9 / 216 | 55 / 432 | 168 / 216 | 2 / 8 |

Numerical queries more often fell outside the calibration subspace, yet Geometric and BF16 both answered 194 of the 200 low-coverage numerical questions correctly. The low-coverage shares for factual and distractor questions were lower on unseen than seen types within their folds.

Geometric's held-out coverage/damage Spearman correlations were −0.035, −0.030 and +0.002, with raw and adjusted intervals crossing zero. Numerical/Average showed a local association of −0.131 [−0.242, −0.002], also slightly negative after adjustment. These exploratory intervals are unadjusted for multiplicity.

Compare seen and unseen within each fold's own basis. Imbalanced groups and zero events limit the empirical bootstrap. Factual 0/4 and numerical 5/199 versus 0/16 give insufficient evidence for a reliable classifier.

## Mathematical interpretation

### Orthogonal symmetry and coordinatewise quantization

With row-vector conventions let R be orthogonal. In exact arithmetic,

\[
(QR^\top)(KR^\top)^\top=QK^\top.
\]

Rotating Q and K by the same matrix preserves inner products. The implementation includes BF16 rounding, tested using numerical tolerances in Step 3.

Grouped quantization generally breaks rotation equivariance.

\[
\operatorname{Quant}(KR^\top)\ne \operatorname{Quant}(K)R^\top.
\]

The basis changes each group's range, scale and rounding error. Optimize 72 orthogonal 128 × 128 matrices (36 layers × two KV heads), each shared by its associated query heads. Tangent directions and QR retractions respect the product of 72 copies of O(128).

### From a local residual to a generated answer

For a query–key pair, z is the observed quantized score residual and e is the reconstructed key error in native coordinates. Fix the rounding and consider the affine residual under query perturbation. Over the Euclidean ball,

\[
\sup_{\|\delta q\|_2\le \rho\|q\|_2}
|z+\delta q\cdot e|^2
=\bigl(|z|+\rho\|q\|_2\|e\|_2\bigr)^2,
\qquad \rho=0.05.
\]

Cauchy–Schwarz supplies the bound, attained along e with the sign that increases the absolute residual. Each pair can attain its own worst perturbation. The objective concerns this fixed-rounding affine surrogate.

Attention additionally applies softmax and weights values. At fixed V, a change in output is Δp V, so directions matter. To preserve a token winner with logit margin m, a sufficient condition is an absolute perturbation below m/2 for each logit. The study did not measure these trajectory margins or bound full-model perturbations.

A 36-layer mean also discards question, position, head and direction information. Layer averages for correct and damaged Geometric answers largely overlap. Fixed native replay cannot attribute an individual generated error to a layer.

### Coverage and the direction of key error

Let P=UUᵀ project onto the calibration subspace and c(q)=‖Pq‖²/‖q‖². The idealized dot-product error satisfies

\[
|q^\top e|
\le \|q\|\left(\sqrt{c(q)}\,\|Pe\|
+\sqrt{1-c(q)}\,\|(I-P)e\|\right).
\]

Project the query and key error into the subspace and its orthogonal complement, then apply Cauchy–Schwarz. Coverage alone omits the query norm, error magnitude and orientation, and answer margin. Averaging across positions and heads removes more detail. This derivation did not add a fitted metric.

The geometric loss uses an isotropic ball. Coverage is an independent diagnostic; its basis and threshold never entered training. A common rotation of query and basis preserves projection energy. All methods share native-query coverage.

## Stratified outcomes

On held-out distractors Geometric scored 62/72, 55/72 and 51/72 for short, medium and long documents, versus BF16's 67/72, 59/72 and 64/72. Native difficulty also varies, and the study did not isolate a length interaction. [Full tables](descriptive_tables.md)

Early, middle and late distractor counts were 62/72, 51/72 and 55/72 for Geometric versus 69/72, 63/72 and 58/72 for BF16. Read the strata alongside BF16-conditional damage and repairs.

## Findings and limits

| Research question | Supported by this study | Beyond the evidence |
| --- | --- | --- |
| Do calibrated rotations transfer to a held-out type? | All three learned methods beat fixed Hadamard on this model and synthetic benchmark at 4 bits with groups of 32 | Generalization to all models, tasks, bit widths or rotations |
| Does the geometric loss improve retrieval? | Additional factual retrieval gains under a matched comparison and an explicit local perturbation model | Universal superiority over Average or Worst-type, or a full-model robustness guarantee |
| Does geometric coverage explain quantization damage? | Coverage detects some type-dependent shifts with local associations | Low coverage always signals high risk or adequate coverage guarantees a correct answer |
| Does a smaller local error guarantee a better answer? | Method rankings and individual counterexamples show that local error alone is insufficient | Identification of a responsible layer, head or complete causal pathway |

Orthogonal symmetry allows many exact attention coordinate systems. Quantization makes that choice consequential. Learning coordinates improved cross-type accuracy here, while local robustness and directional coverage only partially described generated-answer reliability.

The contribution is the method comparison, controlled experiment and diagnostic evidence. No comprehensive novelty search was part of this project.

Scope is one 3B model and one synthetic English retrieval benchmark. Numerical tasks are lookups, templates overlap, underlying facts remain visible, folds share documents and fitting used one initialization. Each 128-dimensional key would need 64 bytes of codes plus 32 bytes of FP32 metadata (six effective bits per value). The experiment uses reconstructed BF16 tensors and measures no packed-cache speed or memory gain.

## Reporting and future experiments

The project report follows the research question, symmetry, matched optimization, transfer results, geometric comparisons and error cases. The main accuracy table, bidirectional changes, contrasting cases and coverage figure summarize the evidence.

Possible independent studies could examine value directions, answer margins or the interaction of query coverage and key-error orientation. These hypotheses require new evaluation data and a prespecified protocol.

## Historical outputs and audit

- [Twenty cases](cases.md) present the evidence, six outputs, coverage and local error. The historical case JSON also retained layer-level errors and matching records.
- [Descriptive tables](descriptive_tables.md) cover six methods, both roles, all strata and error categories.
- questions.json held joined question-level analysis records.
- candidate_ids.json listed eligible IDs for each category, including empty categories.
- outcomes.json, strata.json, error_taxonomy.json and proxy_discordance.json held recomputable counts.
- layer_profiles.json and the diagnostic figures recorded the descriptive layer analysis.
- protocol.json, input_checksums.json and audit.json documented the rules and verified 1,151 protected files.
- validation.json checked the classification/counting logic and artifact_checksums.json bound the original outputs.

![Coverage, local errors and layer profiles](diagnostics.png)
