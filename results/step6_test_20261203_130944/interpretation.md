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
