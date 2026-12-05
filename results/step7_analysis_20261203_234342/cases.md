# Twenty retrieval cases

After observing test summaries, take the first eligible held-out question by sorted ID for each fold/category. Merge overlapping cases. Category counts use all questions. These examples illustrate outcomes. Aggregate counts determine frequency.

| Category | factual | numerical | distractor |
| --- | --- | --- | --- |
| BF16 correct, Hadamard wrong, all three learned methods correct | 55 | 35 | 49 |
| BF16 and Geometric correct, Average and Worst-type wrong | 1 | 1 | 6 |
| BF16 correct, Geometric wrong, Average or Worst-type correct | 8 | 4 | 24 |
| BF16 correct, all three learned methods wrong | 1 | 1 | 4 |
| BF16 wrong, at least one learned method correct | 2 | 0 | 13 |
| BF16 correct, Geometric has lower output error than Worst-type, Geometric wrong and Worst-type correct | 3 | 2 | 13 |
| BF16 correct, Geometric has lower output error than Worst-type, Geometric correct and Worst-type wrong | 11 | 4 | 9 |
| Low coverage under the fixed threshold, BF16 and Geometric correct | 4 | 194 | 6 |
| At or above the fixed threshold, BF16 correct and Geometric wrong | 9 | 0 | 26 |

## Case 1 — distractor / v1_test_projects_long_late_00_distractor_0

Selection criteria — BF16 wrong, at least one learned method correct.

Question — Who is the registered coordinator for project Kesocage? Return only the person's full name.

Reference answer — **Leah Hayes**

Source record

> For project Kesocage, the approved budget is 829796 dollars; the registered coordinator is Leah Hayes.

Designated near-name foil

> Kesocaga is a registered project. The assigned coordinator is Eva Hart, and the recorded approved budget is 491122 dollars.

Coverage 0.889845. Frozen fold threshold 0.887731. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Eva Hart | False | unique_designated_foil_answer | Reference | Reference |
| identity | Eva Hart | False | unique_designated_foil_answer | 0.147385 | 0.090935 |
| hadamard | Leah Hayes | True | correct | 0.114001 | 0.069181 |
| average | Eva Hart | False | unique_designated_foil_answer | 0.105904 | 0.061246 |
| worst | Leah Hayes | True | correct | 0.104112 | 0.061866 |
| geometry | Eva Hart | False | unique_designated_foil_answer | 0.098292 | 0.059148 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 2 — distractor / v1_test_projects_long_late_00_distractor_1

Selection criteria — BF16 correct, Geometric wrong, Average or Worst-type correct. BF16 correct, Geometric has lower output error than Worst-type, Geometric wrong and Worst-type correct. At or above the fixed threshold, BF16 correct and Geometric wrong.

Question — For project Zibekisi, name the assigned coordinator. Output only the full name.

Reference answer — **Eva Morgan**

Source record

> The project Zibekisi lists Eva Morgan as its coordinator. Its approved budget is 874540 dollars.

Designated near-name foil

> The project Zibekiso lists Nora Stone as its coordinator. Its approved budget is 132970 dollars.

Coverage 0.902859. Frozen fold threshold 0.887731. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Eva Morgan | True | correct | Reference | Reference |
| identity | Eva Morgan | True | correct | 0.149549 | 0.099050 |
| hadamard | Eva Morgan | True | correct | 0.121105 | 0.077822 |
| average | Eva Morgan | True | correct | 0.099431 | 0.065420 |
| worst | Eva Morgan | True | correct | 0.105607 | 0.066193 |
| geometry | Nora Stone | False | unique_designated_foil_answer | 0.100408 | 0.063382 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 3 — distractor / v1_test_projects_long_late_02_distractor_0

Selection criteria — BF16 correct, Geometric has lower output error than Worst-type, Geometric correct and Worst-type wrong.

Question — Who is the registered coordinator for project Juhotuje? Return only the person's full name.

Reference answer — **Ada Evans**

Source record

> For project Juhotuje, the approved budget is 892753 dollars; the registered coordinator is Ada Evans.

Designated near-name foil

> For project Juhotuju, the approved budget is 619140 dollars; the registered coordinator is Bella Turner.

Coverage 0.904046. Frozen fold threshold 0.887731. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Ada Evans | True | correct | Reference | Reference |
| identity | UNKNOWN | False | no_exact_record_field_match | 0.145142 | 0.090192 |
| hadamard | Ada Evans | True | correct | 0.123597 | 0.074113 |
| average | Ada Evans | True | correct | 0.105814 | 0.062389 |
| worst | UNKNOWN | False | no_exact_record_field_match | 0.107599 | 0.062244 |
| geometry | Ada Evans | True | correct | 0.097649 | 0.059600 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 4 — distractor / v1_test_projects_long_middle_00_distractor_0

Selection criteria — BF16 correct, Hadamard wrong, all three learned methods correct.

Question — Who is the registered coordinator for project Vufarare? Return only the person's full name.

Reference answer — **Bella Ward**

Source record

> For project Vufarare, the approved budget is 187151 dollars; the registered coordinator is Bella Ward.

Designated near-name foil

> Vufarari is a registered project. The assigned coordinator is Sofia Fisher, and the recorded approved budget is 572973 dollars.

Coverage 0.889917. Frozen fold threshold 0.887731. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Bella Ward | True | correct | Reference | Reference |
| identity | Sofia Fisher | False | unique_designated_foil_answer | 0.146905 | 0.089860 |
| hadamard | Sohari | False | no_exact_record_field_match | 0.114126 | 0.069489 |
| average | Bella Ward | True | correct | 0.102640 | 0.059849 |
| worst | Bella Ward | True | correct | 0.100511 | 0.059911 |
| geometry | Bella Ward | True | correct | 0.100847 | 0.060412 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 5 — distractor / v1_test_projects_medium_early_03_distractor_0

Selection criteria — Low coverage under the fixed threshold, BF16 and Geometric correct.

Question — Who is the registered coordinator for project Jekugupi? Return only the person's full name.

Reference answer — **Rose James**

Source record

> For project Jekugupi, the approved budget is 612778 dollars; the registered coordinator is Rose James.

Designated near-name foil

> For project Jekugupe, the approved budget is 730964 dollars; the registered coordinator is Ada Shaw.

Coverage 0.881385. Frozen fold threshold 0.887731. Low coverage: True.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Rose James | True | correct | Reference | Reference |
| identity | Rose James | True | correct | 0.144439 | 0.091610 |
| hadamard | Rose James | True | correct | 0.113798 | 0.071197 |
| average | Rose James | True | correct | 0.099155 | 0.062600 |
| worst | Rose James | True | correct | 0.096763 | 0.060093 |
| geometry | Rose James | True | correct | 0.095810 | 0.058736 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 6 — distractor / v1_test_projects_medium_middle_00_distractor_0

Selection criteria — BF16 correct, all three learned methods wrong.

Question — Who is the registered coordinator for project Faripelu? Return only the person's full name.

Reference answer — **Hazel Cole**

Source record

> For project Faripelu, the approved budget is 180883 dollars; the registered coordinator is Hazel Cole.

Designated near-name foil

> For project Faripela, the approved budget is 514844 dollars; the registered coordinator is Emma Fisher.

Coverage 0.897608. Frozen fold threshold 0.887731. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Hazel Cole | True | correct | Reference | Reference |
| identity | Emma Fisher | False | unique_designated_foil_answer | 0.150103 | 0.090089 |
| hadamard | Emma Fisher | False | unique_designated_foil_answer | 0.116553 | 0.070492 |
| average | Emma Fisher | False | unique_designated_foil_answer | 0.104034 | 0.061578 |
| worst | Emma Fisher | False | unique_designated_foil_answer | 0.098479 | 0.059104 |
| geometry | Emma Fisher | False | unique_designated_foil_answer | 0.097485 | 0.058011 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 7 — distractor / v1_test_projects_medium_middle_02_distractor_1

Selection criteria — BF16 and Geometric correct, Average and Worst-type wrong.

Question — For project Cacedohe, name the assigned coordinator. Output only the full name.

Reference answer — **Hazel Wright**

Source record

> For project Cacedohe, the approved budget is 783644 dollars; the registered coordinator is Hazel Wright.

Designated near-name foil

> The project Cacedoha lists Leah Taylor as its coordinator. Its approved budget is 414685 dollars.

Coverage 0.914557. Frozen fold threshold 0.887731. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Hazel Wright | True | correct | Reference | Reference |
| identity | Leah Taylor | False | unique_designated_foil_answer | 0.150046 | 0.097631 |
| hadamard | Leah Taylor | False | unique_designated_foil_answer | 0.109866 | 0.073849 |
| average | Leah Taylor | False | unique_designated_foil_answer | 0.103168 | 0.068355 |
| worst | Leah Taylor | False | unique_designated_foil_answer | 0.101657 | 0.066280 |
| geometry | Hazel wright | True | correct | 0.100875 | 0.065915 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 8 — factual / v1_test_projects_long_early_00_factual_1

Selection criteria — BF16 correct, Geometric has lower output error than Worst-type, Geometric correct and Worst-type wrong.

Question — For project Vunugigu, name the assigned coordinator. Output only the full name.

Reference answer — **Sofia Cole**

Source record

> The project Vunugigu lists Sofia Cole as its coordinator. Its approved budget is 530768 dollars.

Coverage 0.915674. Frozen fold threshold 0.887458. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Sofia Cole | True | correct | Reference | Reference |
| identity | Sofia Cole | True | correct | 0.149262 | 0.098984 |
| hadamard | Sofia Cole Cole | False | no_exact_record_field_match | 0.113454 | 0.074741 |
| average | Sofia Cole | True | correct | 0.097556 | 0.065831 |
| worst | Sofiava | False | no_exact_record_field_match | 0.104508 | 0.066938 |
| geometry | Sofia Cole | True | correct | 0.100813 | 0.065384 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 9 — factual / v1_test_projects_long_early_01_factual_1

Selection criteria — BF16 correct, Hadamard wrong, all three learned methods correct.

Question — For project Zohimugo, name the assigned coordinator. Output only the full name.

Reference answer — **Lena Brooks**

Source record

> For project Zohimugo, the approved budget is 140527 dollars; the registered coordinator is Lena Brooks.

Coverage 0.904137. Frozen fold threshold 0.887458. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Lena Brooks | True | correct | Reference | Reference |
| identity | Lena Brooks | True | correct | 0.157956 | 0.100272 |
| hadamard | L Lena Brooks | False | no_exact_record_field_match | 0.117482 | 0.076644 |
| average | Lena Brooks | True | correct | 0.106966 | 0.067516 |
| worst | Lena Brooks | True | correct | 0.102481 | 0.065184 |
| geometry | Lena Brooks | True | correct | 0.096737 | 0.065642 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 10 — factual / v1_test_projects_long_late_02_factual_0

Selection criteria — BF16 correct, Geometric wrong, Average or Worst-type correct. BF16 correct, Geometric has lower output error than Worst-type, Geometric wrong and Worst-type correct. At or above the fixed threshold, BF16 correct and Geometric wrong.

Question — Who is the registered coordinator for project Sereduli? Return only the person's full name.

Reference answer — **Vera Shaw**

Source record

> For project Sereduli, the approved budget is 736579 dollars; the registered coordinator is Vera Shaw.

Coverage 0.903565. Frozen fold threshold 0.887458. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Vera Shaw | True | correct | Reference | Reference |
| identity | UNKNOWN | False | no_exact_record_field_match | 0.144825 | 0.090226 |
| hadamard | UNKNOWN | False | no_exact_record_field_match | 0.121889 | 0.073511 |
| average | Vera Shaw Shaw | False | no_exact_record_field_match | 0.115543 | 0.065187 |
| worst | Vera Shaw | True | correct | 0.105966 | 0.061148 |
| geometry | Veraera Shaw | False | no_exact_record_field_match | 0.097544 | 0.060905 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 11 — factual / v1_test_projects_short_late_03_factual_0

Selection criteria — BF16 correct, all three learned methods wrong.

Question — Who is the registered coordinator for project Nomeziku? Return only the person's full name.

Reference answer — **Sofia Hughes**

Source record

> Nomeziku is a registered project. The assigned coordinator is Sofia Hughes, and the recorded approved budget is 530301 dollars.

Coverage 0.901654. Frozen fold threshold 0.887458. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Sofia Hughes | True | correct | Reference | Reference |
| identity | Sofia Hughes | True | correct | 0.156574 | 0.092052 |
| hadamard | Sofia Hughes | True | correct | 0.114183 | 0.068025 |
| average | Sofia Hughesu | False | no_exact_record_field_match | 0.106233 | 0.061446 |
| worst | SSofia Hughes | False | no_exact_record_field_match | 0.099900 | 0.059113 |
| geometry | S Sofia Hughes | False | no_exact_record_field_match | 0.105713 | 0.061483 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 12 — factual / v1_test_shipments_medium_middle_01_factual_0

Selection criteria — Low coverage under the fixed threshold, BF16 and Geometric correct.

Question — Who is the registered custodian for shipment Pofihege? Return only the person's full name.

Reference answer — **Rose Ellis**

Source record

> The shipment Pofihege lists Rose Ellis as its custodian. Its declared value is 343784 dollars.

Coverage 0.887300. Frozen fold threshold 0.887458. Low coverage: True.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Rose Ellis | True | correct | Reference | Reference |
| identity | Rose Ellis | True | correct | 0.140011 | 0.090160 |
| hadamard | Rose Ellis | True | correct | 0.111536 | 0.070737 |
| average | Rose Ellis | True | correct | 0.100300 | 0.061689 |
| worst | Rose Ellis | True | correct | 0.100754 | 0.061204 |
| geometry | Rose Ellis | True | correct | 0.102061 | 0.061863 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 13 — factual / v1_test_shipments_medium_middle_02_factual_0

Selection criteria — BF16 wrong, at least one learned method correct.

Question — Who is the registered custodian for shipment Numonopo? Return only the person's full name.

Reference answer — **Daisy Bell**

Source record

> For shipment Numonopo, the declared value is 423857 dollars; the registered custodian is Daisy Bell.

Coverage 0.903971. Frozen fold threshold 0.887458. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Numonopo: Daisy Bell | False | no_exact_record_field_match | Reference | Reference |
| identity | Dle Bell | False | no_exact_record_field_match | 0.149135 | 0.090619 |
| hadamard | Daisy Bell | True | correct | 0.117326 | 0.069366 |
| average | Daisy Bell | True | correct | 0.107256 | 0.062174 |
| worst | Numonopo | False | no_exact_record_field_match | 0.107947 | 0.061175 |
| geometry | The registered custodian of Numonopo is Daisy Bell. (Translated from the generated answer.) | False | no_exact_record_field_match | 0.111283 | 0.062192 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 14 — factual / v1_test_shipments_short_middle_02_factual_0

Selection criteria — BF16 and Geometric correct, Average and Worst-type wrong.

Question — Who is the registered custodian for shipment Vedunoce? Return only the person's full name.

Reference answer — **Mia James**

Source record

> For shipment Vedunoce, the declared value is 139538 dollars; the registered custodian is Mia James.

Coverage 0.895481. Frozen fold threshold 0.887458. Low coverage: False.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | Mia James | True | correct | Reference | Reference |
| identity | Mia James | True | correct | 0.158891 | 0.091049 |
| hadamard | UNKNOWN | False | no_exact_record_field_match | 0.121281 | 0.069544 |
| average | Miaa James | False | no_exact_record_field_match | 0.111227 | 0.061684 |
| worst | UNKNOWN | False | no_exact_record_field_match | 0.105693 | 0.059415 |
| geometry | Mia James | True | correct | 0.105963 | 0.060067 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 15 — numerical / v1_test_projects_long_early_00_numerical_0

Selection criteria — Low coverage under the fixed threshold, BF16 and Geometric correct.

Question — What is the approved budget for project Kedatate, in dollars? Return only the integer, without commas or units.

Reference answer — **633762**

Source record

> For project Kedatate, the approved budget is 633762 dollars; the registered coordinator is Zoe Stone.

Coverage 0.850209. Frozen fold threshold 0.890791. Low coverage: True.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | 633762 | True | correct | Reference | Reference |
| identity | 633762 | True | correct | 0.144586 | 0.088605 |
| hadamard | 633762 | True | correct | 0.122932 | 0.071159 |
| average | 633762 | True | correct | 0.103814 | 0.059611 |
| worst | 633762 | True | correct | 0.105914 | 0.062169 |
| geometry | 633762 | True | correct | 0.109811 | 0.062939 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 16 — numerical / v1_test_projects_long_late_00_numerical_0

Selection criteria — BF16 correct, Geometric wrong, Average or Worst-type correct. BF16 correct, Geometric has lower output error than Worst-type, Geometric wrong and Worst-type correct.

Question — What is the approved budget for project Domokafa, in dollars? Return only the integer, without commas or units.

Reference answer — **605457**

Source record

> The project Domokafa lists Hazel Hall as its coordinator. Its approved budget is 605457 dollars.

Coverage 0.823206. Frozen fold threshold 0.890791. Low coverage: True.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | 605457 | True | correct | Reference | Reference |
| identity | 605457 | True | correct | 0.146505 | 0.090741 |
| hadamard | 605457 | True | correct | 0.118930 | 0.070828 |
| average | 605457 | True | correct | 0.104637 | 0.061004 |
| worst | 605457 | True | correct | 0.105066 | 0.061984 |
| geometry | 6054457 | False | no_exact_record_field_match | 0.104514 | 0.061497 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 17 — numerical / v1_test_projects_long_late_00_numerical_1

Selection criteria — BF16 correct, Hadamard wrong, all three learned methods correct.

Question — For project Johosoca, give the registered approved budget in dollars. Output only the integer with no separators.

Reference answer — **210573**

Source record

> For project Johosoca, the approved budget is 210573 dollars; the registered coordinator is Bella Green.

Coverage 0.862564. Frozen fold threshold 0.890791. Low coverage: True.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | 210573 | True | correct | Reference | Reference |
| identity | 210573 | True | correct | 0.145765 | 0.091141 |
| hadamard | user<br>2105733 | False | no_exact_record_field_match | 0.111229 | 0.070585 |
| average | 210573 | True | correct | 0.107957 | 0.062292 |
| worst | 210573 | True | correct | 0.103124 | 0.061006 |
| geometry | 210573 | True | correct | 0.100832 | 0.061425 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 18 — numerical / v1_test_projects_medium_middle_03_numerical_1

Selection criteria — BF16 correct, Geometric has lower output error than Worst-type, Geometric correct and Worst-type wrong.

Question — For project Libamuva, give the registered approved budget in dollars. Output only the integer with no separators.

Reference answer — **799512**

Source record

> Libamuva is a registered project. The assigned coordinator is Vera Ward, and the recorded approved budget is 799512 dollars.

Coverage 0.887202. Frozen fold threshold 0.890791. Low coverage: True.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | 799512 | True | correct | Reference | Reference |
| identity | UNKNOWN | False | no_exact_record_field_match | 0.149384 | 0.089615 |
| hadamard | 799512 | True | correct | 0.116047 | 0.070087 |
| average | 799512 | True | correct | 0.099180 | 0.059424 |
| worst | 7999512 | False | no_exact_record_field_match | 0.104150 | 0.060798 |
| geometry | 799512 | True | correct | 0.102508 | 0.061297 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 19 — numerical / v1_test_shipments_long_late_01_numerical_0

Selection criteria — BF16 and Geometric correct, Average and Worst-type wrong.

Question — What is the declared value for shipment Selutidu, in dollars? Return only the integer, without commas or units.

Reference answer — **316191**

Source record

> The shipment Selutidu lists Olivia Morgan as its custodian. Its declared value is 316191 dollars.

Coverage 0.841748. Frozen fold threshold 0.890791. Low coverage: True.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | 316191 | True | correct | Reference | Reference |
| identity | 316191 | True | correct | 0.147129 | 0.091697 |
| hadamard | 316191 | True | correct | 0.109974 | 0.071041 |
| average | UNKNOWN | False | no_exact_record_field_match | 0.103420 | 0.061173 |
| worst | UNKNOWN | False | no_exact_record_field_match | 0.104160 | 0.062162 |
| geometry | 316191 | True | correct | 0.098574 | 0.060726 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.

## Case 20 — numerical / v1_test_shipments_medium_late_03_numerical_0

Selection criteria — BF16 correct, all three learned methods wrong.

Question — What is the declared value for shipment Kavumate, in dollars? Return only the integer, without commas or units.

Reference answer — **589909**

Source record

> Kavumate is a registered shipment. The assigned custodian is Ruby Lane, and the recorded declared value is 589909 dollars.

Coverage 0.853976. Frozen fold threshold 0.890791. Low coverage: True.

| Method | Generated answer | Correct | Output match category | Relative local output L2 | attention TV |
| --- | --- | --- | --- | --- | --- |
| bf16 | 589909 | True | correct | Reference | Reference |
| identity | UNKNOWN | False | no_exact_record_field_match | 0.155467 | 0.092517 |
| hadamard | 589909 | True | correct | 0.115094 | 0.070485 |
| average | UNKNOWN | False | no_exact_record_field_match | 0.095993 | 0.059448 |
| worst | UNKNOWN | False | no_exact_record_field_match | 0.100742 | 0.062125 |
| geometry | UNKNOWN | False | no_exact_record_field_match | 0.100857 | 0.061804 |

Error categories record literal matches to fields in the supplied document. The archive includes matched records and layer-level errors. A matching answer alone cannot identify what the model attended to.
