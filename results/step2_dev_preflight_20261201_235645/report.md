# Independent development preflight

Qwen/Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`.

The 3,085,938,688 model parameters and KV cache used BF16. No rotations or low-bit quantization were applied.

GPU：NVIDIA GeForce RTX 5060 Laptop GPU。

The first run answered **27/27** development questions correctly.

This checks the development pipeline. The benchmark's held-out evaluation uses separate documents.

| Type | Correct | Questions |
|---|---:|---:|
| distractor | 9 | 9 |
| factual | 9 | 9 |
| numerical | 9 | 9 |

Two runs produced identical token sequences. Repeats are counted once.

The first question produced identical tokens with and without the KV cache.

The cache contained 36 layers. The first key had shape [1, 2, 483, 128]. Keys and values were BF16.

Peak PyTorch allocated/reserved memory was 6.280/6.740 GiB.

Memory includes the model and checks. Timing includes warm-up.

## Question-level responses

| ID | Question | Reference answer | Model answer | Correct |
|---|---|---|---|---|
| v1_development_projects_short_early_00_factual_0 | Who is the registered coordinator for project Pihadona? Return only the person's full name. | Leah Hayes | Leah Hayes | True |
| v1_development_projects_short_early_00_numerical_0 | What is the approved budget for project Pihadona, in dollars? Return only the integer, without commas or units. | 174829 | 174829 | True |
| v1_development_projects_short_early_00_distractor_0 | Who is the registered coordinator for project Pelalufo? Return only the person's full name. | Audrey Cooper | Audrey Cooper | True |
| v1_development_projects_medium_middle_00_factual_0 | Who is the registered coordinator for project Vedosihi? Return only the person's full name. | Olivia Baker | Olivia Baker | True |
| v1_development_projects_medium_middle_00_numerical_0 | What is the approved budget for project Vedosihi, in dollars? Return only the integer, without commas or units. | 907801 | 907801 | True |
| v1_development_projects_medium_middle_00_distractor_0 | Who is the registered coordinator for project Gahifobi? Return only the person's full name. | Fiona Lewis | Fiona Lewis | True |
| v1_development_projects_long_late_00_factual_0 | Who is the registered coordinator for project Jujabepe? Return only the person's full name. | Hazel Cook | Hazel Cook | True |
| v1_development_projects_long_late_00_numerical_0 | What is the approved budget for project Jujabepe, in dollars? Return only the integer, without commas or units. | 783902 | 783902 | True |
| v1_development_projects_long_late_00_distractor_0 | Who is the registered coordinator for project Gumedonu? Return only the person's full name. | Bella Hart | Bella Hart | True |
| v1_development_shipments_short_middle_00_factual_0 | Who is the registered custodian for shipment Gomenene? Return only the person's full name. | Lucy Kelly | Lucy Kelly | True |
| v1_development_shipments_short_middle_00_numerical_0 | What is the declared value for shipment Gomenene, in dollars? Return only the integer, without commas or units. | 802251 | 802251 | True |
| v1_development_shipments_short_middle_00_distractor_0 | Who is the registered custodian for shipment Foceliha? Return only the person's full name. | Mia Hall | Mia Hall | True |
| v1_development_shipments_medium_late_00_factual_0 | Who is the registered custodian for shipment Tujicili? Return only the person's full name. | Ada Young | Ada Young | True |
| v1_development_shipments_medium_late_00_numerical_0 | What is the declared value for shipment Tujicili, in dollars? Return only the integer, without commas or units. | 295210 | 295210 | True |
| v1_development_shipments_medium_late_00_distractor_0 | Who is the registered custodian for shipment Julosika? Return only the person's full name. | Julia Scott | Julia Scott | True |
| v1_development_shipments_long_early_00_factual_0 | Who is the registered custodian for shipment Cerufabu? Return only the person's full name. | Sara Bell | Sara Bell | True |
| v1_development_shipments_long_early_00_numerical_0 | What is the declared value for shipment Cerufabu, in dollars? Return only the integer, without commas or units. | 368819 | 368819 | True |
| v1_development_shipments_long_early_00_distractor_0 | Who is the registered custodian for shipment Supapaso? Return only the person's full name. | Nora Scott | Nora Scott | True |
| v1_development_stations_short_late_00_factual_0 | Who is the registered officer for station Rafutatu? Return only the person's full name. | Ada Hill | Ada Hill | True |
| v1_development_stations_short_late_00_numerical_0 | What is the annual sample count for station Rafutatu, in samples? Return only the integer, without commas or units. | 682472 | 682472 | True |
| v1_development_stations_short_late_00_distractor_0 | Who is the registered officer for station Fegicule? Return only the person's full name. | Maya Lane | Maya Lane | True |
| v1_development_stations_medium_early_00_factual_0 | Who is the registered officer for station Suciguse? Return only the person's full name. | Ruby Cole | Ruby Cole | True |
| v1_development_stations_medium_early_00_numerical_0 | What is the annual sample count for station Suciguse, in samples? Return only the integer, without commas or units. | 289568 | 289568 | True |
| v1_development_stations_medium_early_00_distractor_0 | Who is the registered officer for station Favuhace? Return only the person's full name. | Mila Ford | Mila Ford | True |
| v1_development_stations_long_middle_00_factual_0 | Who is the registered officer for station Joparomo? Return only the person's full name. | Mila Ford | Mila Ford | True |
| v1_development_stations_long_middle_00_numerical_0 | What is the annual sample count for station Joparomo, in samples? Return only the integer, without commas or units. | 799536 | 799536 | True |
| v1_development_stations_long_middle_00_distractor_0 | Who is the registered officer for station Pecusaji? Return only the person's full name. | Amelia Adams | Amelia Adams | True |

The historical dataset and predictions retain original text and tokens. Rows with IDs starting in zh are rendered in English here. Parentheses distinguish names with identical romanizations.

The dataset and three fold memberships were frozen. This run used development data only.
