# Descriptive tables for the complete test

Analyze folds and roles separately. Subgroups and cases are post-test descriptions, with Step 6 intervals from 2,000 paired draws of 108 documents and no multiplicity correction.

## test_unseen

| fold | Method | Correct / n | Damaged among BF16-correct answers | Repaired among BF16 errors |
| --- | --- | --- | --- | --- |
| factual | bf16 | 212/216 | 0/212 | 0/4 |
| factual | identity | 147/216 | 66/212 | 1/4 |
| factual | hadamard | 138/216 | 76/212 | 2/4 |
| factual | average | 195/216 | 19/212 | 2/4 |
| factual | worst | 186/216 | 26/212 | 0/4 |
| factual | geometry | 204/216 | 9/212 | 1/4 |
| numerical | bf16 | 215/216 | 0/215 | 0/1 |
| numerical | identity | 195/216 | 20/215 | 0/1 |
| numerical | hadamard | 178/216 | 37/215 | 0/1 |
| numerical | average | 209/216 | 6/215 | 0/1 |
| numerical | worst | 205/216 | 10/215 | 0/1 |
| numerical | geometry | 210/216 | 5/215 | 0/1 |
| distractor | bf16 | 190/216 | 0/190 | 0/26 |
| distractor | identity | 130/216 | 65/190 | 5/26 |
| distractor | hadamard | 120/216 | 80/190 | 10/26 |
| distractor | average | 168/216 | 26/190 | 4/26 |
| distractor | worst | 173/216 | 26/190 | 9/26 |
| distractor | geometry | 168/216 | 28/190 | 6/26 |

### Repairs and damage when switching to Geometric

| fold | Comparison | Other wrong → Geometric correct | Other correct → Geometric wrong | Net difference (pp) | Original 95% CI (pp) |
| --- | --- | --- | --- | --- | --- |
| factual | average -> geometry | 16 | 7 | 4.17 | [0.0, 8.8] |
| factual | worst -> geometry | 24 | 6 | 8.33 | [3.7, 12.96] |
| numerical | average -> geometry | 5 | 4 | 0.46 | [-2.31, 3.24] |
| numerical | worst -> geometry | 9 | 4 | 2.31 | [-1.39, 6.02] |
| distractor | average -> geometry | 24 | 24 | 0.00 | [-6.48, 6.48] |
| distractor | worst -> geometry | 21 | 26 | -2.31 | [-8.8, 3.7] |

### Literal matches between erroneous outputs and register fields

| fold | Method | Unique designated foil answer | Same field in another record | Ambiguous across records | Other field | No exact field match | Total errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | bf16 | 0 | 3 | 0 | 0 | 1 | 4 |
| factual | identity | 0 | 8 | 0 | 0 | 61 | 69 |
| factual | hadamard | 0 | 2 | 0 | 0 | 76 | 78 |
| factual | average | 0 | 5 | 0 | 0 | 16 | 21 |
| factual | worst | 0 | 3 | 0 | 0 | 27 | 30 |
| factual | geometry | 0 | 3 | 0 | 0 | 9 | 12 |
| numerical | bf16 | 0 | 1 | 0 | 0 | 0 | 1 |
| numerical | identity | 0 | 2 | 0 | 0 | 19 | 21 |
| numerical | hadamard | 0 | 2 | 0 | 0 | 36 | 38 |
| numerical | average | 0 | 1 | 0 | 0 | 6 | 7 |
| numerical | worst | 0 | 3 | 0 | 0 | 8 | 11 |
| numerical | geometry | 0 | 1 | 0 | 0 | 5 | 6 |
| distractor | bf16 | 19 | 6 | 0 | 0 | 1 | 26 |
| distractor | identity | 23 | 10 | 0 | 0 | 53 | 86 |
| distractor | hadamard | 21 | 8 | 0 | 0 | 67 | 96 |
| distractor | average | 30 | 6 | 0 | 0 | 12 | 48 |
| distractor | worst | 19 | 8 | 0 | 0 | 16 | 43 |
| distractor | geometry | 22 | 6 | 0 | 0 | 20 | 48 |

### Correct answers by question type

| fold | type | bf16 | identity | hadamard | average | worst | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | factual | 212/216 | 147/216 | 138/216 | 195/216 | 186/216 | 204/216 |
| numerical | numerical | 215/216 | 195/216 | 178/216 | 209/216 | 205/216 | 210/216 |
| distractor | distractor | 190/216 | 130/216 | 120/216 | 168/216 | 173/216 | 168/216 |

### Correct answers by document length

| fold | length | bf16 | identity | hadamard | average | worst | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | long | 72/72 | 49/72 | 48/72 | 67/72 | 61/72 | 68/72 |
| factual | medium | 70/72 | 43/72 | 46/72 | 65/72 | 62/72 | 68/72 |
| factual | short | 70/72 | 55/72 | 44/72 | 63/72 | 63/72 | 68/72 |
| numerical | long | 72/72 | 66/72 | 58/72 | 69/72 | 68/72 | 71/72 |
| numerical | medium | 71/72 | 60/72 | 57/72 | 68/72 | 65/72 | 68/72 |
| numerical | short | 72/72 | 69/72 | 63/72 | 72/72 | 72/72 | 71/72 |
| distractor | long | 64/72 | 42/72 | 46/72 | 54/72 | 53/72 | 51/72 |
| distractor | medium | 59/72 | 41/72 | 36/72 | 51/72 | 56/72 | 55/72 |
| distractor | short | 67/72 | 47/72 | 38/72 | 63/72 | 64/72 | 62/72 |

### Correct answers by domain

| fold | domain | bf16 | identity | hadamard | average | worst | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | projects | 70/72 | 53/72 | 45/72 | 62/72 | 62/72 | 66/72 |
| factual | shipments | 71/72 | 46/72 | 39/72 | 67/72 | 59/72 | 69/72 |
| factual | stations | 71/72 | 48/72 | 54/72 | 66/72 | 65/72 | 69/72 |
| numerical | projects | 72/72 | 65/72 | 59/72 | 70/72 | 70/72 | 68/72 |
| numerical | shipments | 71/72 | 65/72 | 58/72 | 68/72 | 64/72 | 70/72 |
| numerical | stations | 72/72 | 65/72 | 61/72 | 71/72 | 71/72 | 72/72 |
| distractor | projects | 66/72 | 41/72 | 43/72 | 55/72 | 59/72 | 55/72 |
| distractor | shipments | 62/72 | 44/72 | 34/72 | 56/72 | 58/72 | 60/72 |
| distractor | stations | 62/72 | 45/72 | 43/72 | 57/72 | 56/72 | 53/72 |

### Correct answers by target-block position

| fold | position | bf16 | identity | hadamard | average | worst | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | early | 72/72 | 57/72 | 47/72 | 68/72 | 67/72 | 70/72 |
| factual | late | 70/72 | 50/72 | 45/72 | 66/72 | 60/72 | 66/72 |
| factual | middle | 70/72 | 40/72 | 46/72 | 61/72 | 59/72 | 68/72 |
| numerical | early | 72/72 | 68/72 | 59/72 | 71/72 | 70/72 | 72/72 |
| numerical | late | 71/72 | 64/72 | 56/72 | 67/72 | 67/72 | 67/72 |
| numerical | middle | 72/72 | 63/72 | 63/72 | 71/72 | 68/72 | 71/72 |
| distractor | early | 69/72 | 51/72 | 43/72 | 60/72 | 63/72 | 62/72 |
| distractor | late | 58/72 | 41/72 | 43/72 | 51/72 | 57/72 | 55/72 |
| distractor | middle | 63/72 | 38/72 | 34/72 | 57/72 | 53/72 | 51/72 |

### Geometric versus Worst-type disagreements on BF16-correct questions

| fold | Geometric correct, Worst-type wrong, Geometric error lower | Geometric correct, Worst-type wrong, Geometric error higher | Geometric wrong, Worst-type correct, Geometric error lower | Geometric wrong, Worst-type correct, Geometric error higher |
| --- | --- | --- | --- | --- |
| factual | 11 | 12 | 3 | 3 |
| numerical | 4 | 5 | 2 | 2 |
| distractor | 9 | 9 | 13 | 7 |

Error is relative attention-output L2 averaged over 36 layers of fixed native Q/K/V replay. The complete historical cross-tabs include agreement, tied errors and additional comparators.

## test_seen

| fold | Method | Correct / n | Damaged among BF16-correct answers | Repaired among BF16 errors |
| --- | --- | --- | --- | --- |
| factual | bf16 | 405/432 | 0/405 | 0/27 |
| factual | identity | 325/432 | 85/405 | 5/27 |
| factual | hadamard | 298/432 | 117/405 | 10/27 |
| factual | average | 371/432 | 39/405 | 5/27 |
| factual | worst | 381/432 | 32/405 | 8/27 |
| factual | geometry | 381/432 | 30/405 | 6/27 |
| numerical | bf16 | 402/432 | 0/402 | 0/30 |
| numerical | identity | 277/432 | 131/402 | 6/30 |
| numerical | hadamard | 258/432 | 156/402 | 12/30 |
| numerical | average | 363/432 | 47/402 | 8/30 |
| numerical | worst | 362/432 | 48/402 | 8/30 |
| numerical | geometry | 366/432 | 45/402 | 9/30 |
| distractor | bf16 | 427/432 | 0/427 | 0/5 |
| distractor | identity | 342/432 | 86/427 | 1/5 |
| distractor | hadamard | 316/432 | 113/427 | 2/5 |
| distractor | average | 393/432 | 35/427 | 1/5 |
| distractor | worst | 401/432 | 28/427 | 2/5 |
| distractor | geometry | 409/432 | 20/427 | 2/5 |

### Repairs and damage when switching to Geometric

| fold | Comparison | Other wrong → Geometric correct | Other correct → Geometric wrong | Net difference (pp) | Original 95% CI (pp) |
| --- | --- | --- | --- | --- | --- |
| factual | average -> geometry | 38 | 28 | 2.31 | [-1.62, 6.25] |
| factual | worst -> geometry | 29 | 29 | 0.00 | [-3.94, 3.47] |
| numerical | average -> geometry | 38 | 35 | 0.69 | [-3.01, 4.4] |
| numerical | worst -> geometry | 44 | 40 | 0.93 | [-3.24, 5.09] |
| distractor | average -> geometry | 32 | 16 | 3.70 | [0.46, 6.94] |
| distractor | worst -> geometry | 26 | 18 | 1.85 | [-1.39, 5.09] |

### Literal matches between erroneous outputs and register fields

| fold | Method | Unique designated foil answer | Same field in another record | Ambiguous across records | Other field | No exact field match | Total errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | bf16 | 19 | 7 | 0 | 0 | 1 | 27 |
| factual | identity | 23 | 12 | 0 | 0 | 72 | 107 |
| factual | hadamard | 21 | 10 | 0 | 0 | 103 | 134 |
| factual | average | 27 | 5 | 0 | 0 | 29 | 61 |
| factual | worst | 22 | 9 | 0 | 0 | 20 | 51 |
| factual | geometry | 25 | 7 | 0 | 0 | 19 | 51 |
| numerical | bf16 | 19 | 9 | 0 | 0 | 2 | 30 |
| numerical | identity | 23 | 18 | 0 | 0 | 114 | 155 |
| numerical | hadamard | 21 | 10 | 0 | 0 | 143 | 174 |
| numerical | average | 21 | 6 | 0 | 0 | 42 | 69 |
| numerical | worst | 22 | 9 | 0 | 0 | 39 | 70 |
| numerical | geometry | 23 | 11 | 0 | 0 | 32 | 66 |
| distractor | bf16 | 0 | 4 | 0 | 0 | 1 | 5 |
| distractor | identity | 0 | 10 | 0 | 0 | 80 | 90 |
| distractor | hadamard | 0 | 4 | 0 | 0 | 112 | 116 |
| distractor | average | 0 | 6 | 0 | 0 | 33 | 39 |
| distractor | worst | 0 | 3 | 0 | 0 | 28 | 31 |
| distractor | geometry | 0 | 4 | 0 | 1 | 18 | 23 |

### Correct answers by question type

| fold | type | bf16 | identity | hadamard | average | worst | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | distractor | 190/216 | 130/216 | 120/216 | 168/216 | 176/216 | 171/216 |
| factual | numerical | 215/216 | 195/216 | 178/216 | 203/216 | 205/216 | 210/216 |
| numerical | distractor | 190/216 | 130/216 | 120/216 | 173/216 | 176/216 | 167/216 |
| numerical | factual | 212/216 | 147/216 | 138/216 | 190/216 | 186/216 | 199/216 |
| distractor | factual | 212/216 | 147/216 | 138/216 | 182/216 | 194/216 | 196/216 |
| distractor | numerical | 215/216 | 195/216 | 178/216 | 211/216 | 207/216 | 213/216 |

### Correct answers by document length

| fold | length | bf16 | identity | hadamard | average | worst | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | long | 136/144 | 108/144 | 104/144 | 124/144 | 126/144 | 127/144 |
| factual | medium | 130/144 | 101/144 | 93/144 | 120/144 | 124/144 | 125/144 |
| factual | short | 139/144 | 116/144 | 101/144 | 127/144 | 131/144 | 129/144 |
| numerical | long | 136/144 | 91/144 | 94/144 | 114/144 | 119/144 | 119/144 |
| numerical | medium | 129/144 | 84/144 | 82/144 | 122/144 | 121/144 | 122/144 |
| numerical | short | 137/144 | 102/144 | 82/144 | 127/144 | 122/144 | 125/144 |
| distractor | long | 144/144 | 115/144 | 106/144 | 134/144 | 133/144 | 136/144 |
| distractor | medium | 141/144 | 103/144 | 103/144 | 124/144 | 131/144 | 136/144 |
| distractor | short | 142/144 | 124/144 | 107/144 | 135/144 | 137/144 | 137/144 |

### Correct answers by domain

| fold | domain | bf16 | identity | hadamard | average | worst | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | projects | 138/144 | 106/144 | 102/144 | 121/144 | 130/144 | 124/144 |
| factual | shipments | 133/144 | 109/144 | 92/144 | 126/144 | 119/144 | 126/144 |
| factual | stations | 134/144 | 110/144 | 104/144 | 124/144 | 132/144 | 131/144 |
| numerical | projects | 136/144 | 94/144 | 88/144 | 121/144 | 122/144 | 118/144 |
| numerical | shipments | 133/144 | 90/144 | 73/144 | 122/144 | 114/144 | 121/144 |
| numerical | stations | 133/144 | 93/144 | 97/144 | 120/144 | 126/144 | 127/144 |
| distractor | projects | 142/144 | 118/144 | 104/144 | 136/144 | 133/144 | 135/144 |
| distractor | shipments | 142/144 | 111/144 | 97/144 | 125/144 | 130/144 | 137/144 |
| distractor | stations | 143/144 | 113/144 | 115/144 | 132/144 | 138/144 | 137/144 |

### Correct answers by target-block position

| fold | position | bf16 | identity | hadamard | average | worst | geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factual | early | 141/144 | 119/144 | 102/144 | 127/144 | 135/144 | 134/144 |
| factual | late | 129/144 | 105/144 | 99/144 | 118/144 | 126/144 | 120/144 |
| factual | middle | 135/144 | 101/144 | 97/144 | 126/144 | 120/144 | 127/144 |
| numerical | early | 141/144 | 108/144 | 90/144 | 127/144 | 132/144 | 129/144 |
| numerical | late | 128/144 | 91/144 | 88/144 | 117/144 | 119/144 | 115/144 |
| numerical | middle | 133/144 | 78/144 | 80/144 | 119/144 | 111/144 | 122/144 |
| distractor | early | 144/144 | 125/144 | 106/144 | 137/144 | 138/144 | 141/144 |
| distractor | late | 141/144 | 114/144 | 101/144 | 129/144 | 124/144 | 134/144 |
| distractor | middle | 142/144 | 103/144 | 109/144 | 127/144 | 139/144 | 134/144 |

### Geometric versus Worst-type disagreements on BF16-correct questions

| fold | Geometric correct, Worst-type wrong, Geometric error lower | Geometric correct, Worst-type wrong, Geometric error higher | Geometric wrong, Worst-type correct, Geometric error lower | Geometric wrong, Worst-type correct, Geometric error higher |
| --- | --- | --- | --- | --- |
| factual | 11 | 16 | 10 | 15 |
| numerical | 20 | 20 | 20 | 17 |
| distractor | 15 | 10 | 11 | 6 |

Error is relative attention-output L2 averaged over 36 layers of fixed native Q/K/V replay. The complete historical cross-tabs include agreement, tied errors and additional comparators.
