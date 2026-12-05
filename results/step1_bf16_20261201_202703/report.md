# Native BF16 smoke check

Qwen/Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`.

The 3,085,938,688 model parameters and KV cache used BF16. No rotations or low-bit quantization were applied.

GPU：NVIDIA GeForce RTX 5060 Laptop GPU。

The first run answered **12/12** development questions correctly.

This short-context smoke check verifies execution. The formal evaluation uses separate data.

| Type | Correct | Questions |
|---|---:|---:|
| distractor | 4 | 4 |
| factual | 4 | 4 |
| numerical | 4 | 4 |

Two runs produced identical token sequences. Repeats are counted once.

The first question produced identical tokens with and without the KV cache.

The cache contained 36 layers. The first key had shape [1, 2, 174, 128], with BF16 keys and values.

Peak PyTorch allocated/reserved GPU memory was 5.960/5.986 GiB.

Memory includes the model and checks. Timing includes warm-up.

## Question-level responses

| ID | Question | Reference answer | Model answer | Correct |
|---|---|---|---|---|
| en01_fact | Who leads Project Atlas? | Alice Morgan | Alice Morgan | True |
| en01_num | What is the approved budget of Project Atlas in dollars? Output the number only, without commas. | 128000 | 128000 | True |
| en01_dist | Who leads Project Aster, not Project Atlas? | Alicia Moore | Alicia Moore | True |
| en02_fact | Which town is artifact N-417 from? | Luma | Luma | True |
| en02_num | What year is recorded for artifact N-417? Output the year only. | 1847 | 1847 | True |
| en02_dist | Which cabinet stores N-471, not N-417 or M-417? | C21 | C21 | True |
| zh01_fact | Who leads the Qinghe project (green grain)? Return only the name. | Lin Yue (joy) | Lin Yue (joy) | True |
| zh01_num | What is the approved budget for the Qinghe project (green grain), in units of ten thousand yuan? Return only the number. | 73 | 73 | True |
| zh01_dist | Who leads the Qinghe project (clear river)? Distinguish it from Qinghe (green grain). Return only the name. | Lin Yue (surpass) | Lin Yue (surpass) | True |
| zh02_fact | Which warehouse holds sensor AX-204? Return only the location name. | South warehouse | South warehouse | True |
| zh02_num | What is the alarm threshold for sensor AX-204? Return only the number. | 62 | 62 | True |
| zh02_dist | Which warehouse holds AX-240? Distinguish it from AX-204 and AY-204. Return only the location name. | North warehouse | North warehouse | True |

The historical dataset and predictions retain original text and tokens. Rows with IDs starting in zh are rendered in English here. Parentheses distinguish names with identical romanizations.

The subsequent formal splits and capture experiments use separate data.
