# A reader’s guide to 4-bit key-cache quantization

A language model has just read a project register. The next question could ask for a name, a budget, or the coordinator of a project whose name differs from another by one letter. The model can compute the document cache once, before it sees the question. **Can it keep just 4 bits per key coordinate and still answer a type of question that was absent when it learned how to quantize?**

Read the [four-page paper](papers/conference.pdf) for the main result or the [extended paper](papers/extended.pdf) for the derivation, statistical analysis, and implementation details.

## One document, three ways to read it

These three questions come from the same frozen test document, `v1_test_projects_long_late_00`. The table shortens the prompt wording. The reference answers are exact. [Test documents and questions](artifacts/inference/data/formal_v1/documents/test.jsonl)

| Query type | What the question asks | Reference answer |
| --- | --- | --- |
| Factual | Who is the registered coordinator for project **Domokafa**? | Hazel Hall |
| Numerical | What is the approved budget for **Domokafa**, in dollars? | 605457 |
| Distractor | Who coordinates **Zibekisi**? The register also lists **Zibekiso**, whose coordinator is Nora Stone. | Eva Morgan |

The first two questions select different fields from one record. The third selects the right record among similar names. The document prefix and its native cache are identical for all three.

## Why rotating coordinates can help

At one attention head, a **query** represents what the current token is looking for. Its dot product with each earlier token’s **key** determines a match score. Softmax turns the scaled scores into weights, which the model uses to average the corresponding **values**. This study quantizes only keys. Values stay in BF16.

For column vectors, apply the same orthogonal matrix $R$ to a query $q$ and a key $k$. In exact arithmetic the score is preserved:

$$
(Rq)^\top (Rk) = q^\top R^\top Rk = q^\top k.
$$

Now quantize the rotated key. Split its 128 coordinates into groups of 32. In each group, the minimum and maximum define 16 equally spaced reconstruction levels. Round each coordinate to its nearest level. A change of coordinates changes the group ranges and rounding errors, so $(Rq)^\top Q_4(Rk)$ can depend on $R$. An error aligned with the query changes the match score more than an equally large error perpendicular to it.

The experiment compares these effects using reconstructed BF16 keys during attention. Four bits describe the quantized coordinate levels. A packed implementation would also store a scale and minimum per group. The implementation measures answer accuracy and numerical error. Deployed memory savings and throughput would require a packed-cache benchmark. [Quantizer and cache protocol](docs/KEY_BASELINES.md) · [Group-size study](docs/ROTATION_LEARNING.md)

## How the transfer test works

Take the fold that holds out **numerical** questions. The permitted types stay the same throughout fitting and validation.

| Stage | Documents | Questions | What happens |
| --- | ---: | ---: | --- |
| Fit | 108 calibration | 432 factual and distractor | Learn the rotations using the two permitted query types. |
| Validate | 54 separate validation | 216 factual and distractor | Check the fitted methods and their generated answers. The final v2 optimizer selects updates using calibration loss. |
| Test | 108 separate test | 216 numerical | Freeze the matrices and answer the held-out type. Another 432 factual and distractor questions on these documents supply a seen-type comparison. |

Repeat this design with factual held out, then with distractor held out. The three folds share test documents. The reported intervals resample whole documents to keep questions from the same register together. [Dataset and fold protocol](docs/DATASET_V1.md)

Native BF16 gives a reference for the unquantized model. **Identity** quantizes in the original coordinates. **Fixed Hadamard** first rotates every key and matching query with a predetermined matrix. The three learned methods start from that same Hadamard, use the same features and attempt 24 updates, each with four candidate step sizes. Their objectives differ.

| Learned method | Quantity minimized |
| --- | --- |
| Average | Mean of the two permitted types’ normalized attention-score errors. |
| Worst-type | The larger of those two type-level mean errors. This tests whether protecting the harder calibration type improves transfer. |
| Geometric | A local worst-case squared score residual for each query–key pair when the query is perturbed within a ball of radius 5% of its norm. |

Worst-type protects a **known group of questions**. Geometric protects a **local neighborhood around each query** under an affine perturbation model. An earlier validation experiment used one range for all 128 key coordinates. Both fixed 2-bit baselines scored 0/324 there. A separate 4-bit development comparison selected groups of 32 for the formal study. [Full optimizer results](results/step5geo_v2_full_20261203_080948/report.md) · [Early baseline results](results/step4_validation_20261202_074107/report.md)

## What improved on the held-out types?

Each cell counts exact matches among the 216 questions of the indicated held-out type.

| Method | Factual | Numerical | Distractor |
| --- | ---: | ---: | ---: |
| BF16 reference | 212 | 215 | 190 |
| Identity 4-bit | 147 | 195 | 130 |
| Fixed Hadamard 4-bit | 138 | 178 | 120 |
| Average | 195 | 209 | 168 |
| Worst-type | 186 | 205 | 173 |
| Geometric | 204 | 210 | 168 |

**Learned coordinates transferred on this benchmark.** All three learned methods exceeded both fixed 4-bit baselines in every fold. Against Hadamard, gains ranged from 12.50 to 30.56 percentage points. For factual retrieval, Geometric answered 66 more questions correctly than Hadamard under the same quantizer. All nine individual 95% document-paired bootstrap intervals for learned versus Hadamard were above zero. The intervals are unadjusted for multiple comparisons. [Primary results](results/step6_test_20261203_130944/report.md)

Worst-type scored nine fewer factual answers, four fewer numerical answers and five more distractor answers than Average. The three paired intervals include zero. Geometric’s clearest additional gain was factual retrieval, with 18 more correct answers than Worst-type (+8.33 pp, 95% interval 3.70 to 12.96). On distractor questions, Average and Geometric each scored 168. Switching from Average to Geometric repaired 24 answers and damaged 24 others. [Paired comparisons](results/step6_test_20261203_130944/comparisons.md)

## Why the model can still choose the wrong person

Return to **Zibekisi**. Worst-type generated **Eva Morgan**, the correct coordinator, with a relative local attention-output error of 0.10561. Geometric reduced that error to 0.10041 and generated **Nora Stone**, the coordinator of **Zibekiso**. The error averages deviations across many internal computations. A generated name depends on which token wins at each decoding step. The saved evidence shows the changed answer and its match to the foil. It does not identify a particular head or token as the cause. [Case 2 and its source records](results/step7_analysis_20261203_234342/cases.md)

**Coverage** asks how much of a native query lies in directions commonly used by the calibration questions. In the numerical fold, which learned from name lookups, 200 of the 216 held-out questions fell below the calibration coverage threshold. Geometric still answered 194 of those 200 correctly. Coverage detected a shift in the numerical queries, while its association with answer damage varied by fold. The study therefore reports internal diagnostics alongside exact answers. [Coverage analysis](results/step6_test_20261203_130944/coverage_analysis.md) · [Question-level analysis](results/step7_analysis_20261203_234342/report.md)

## Reproduce the study

To check the main tables on a CPU, start with the [archived-answer reproduction guide](artifacts/repro/README.md). To generate new answers with the frozen matrices, use the [GPU replay guide](artifacts/inference/README.md). The [repository overview](README.md) maps the source, dataset, checkpoints and cases.
