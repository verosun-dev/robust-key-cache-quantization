# Q/K/V capture and attention rotation checks

The run used only the independent development subset.

Captured 27 questions across 36 layers, plus a decode step for the first question.

Q/K were captured after RoPE and K before GQA expansion. Values retained native coordinates. The archive recorded selected question/tail queries, diagnostic anchors and complete prefix keys and values.

## FP64 invariance on fixed captured tensors

Maximum orthogonality residual was 9.992e-16.

Maximum absolute score difference was 6.821e-13.

Maximum absolute softmax probability difference was 2.448e-14.

Maximum absolute attention-output difference was 3.912e-14.

All 1,008 layer/stage records met the prespecified FP64 tolerances.

Only fixed-tensor replay used FP64. The model weights remained BF16.

## Model controls

With the adapter and no rotation, prefill/decode logits and generated tokens matched the native implementation bitwise.

Matched orthogonal coordinate sign flips also preserved logits and generated tokens bitwise.

Old prefix positions stayed intact, each new key was inserted once, and values received no extra transform.

Independent prefills for questions about the same document sometimes differed on the common prefix.

Identical-length suffix replacements preserved every layer's prefix bitwise. Equal-length development pairs also matched. At different total lengths, independent prefills differed by up to 5.80% in relative prefix L2. Subsequent experiments cloned one canonical prefix.

Subsetting Q rows changed output by up to 0.078125 absolute and about 0.290% relative L2. Full-shape replay matched all 36 layers in the worst case, and subsetting reproduced the discrepancy.

## Numerical effects of mixed-coordinate BF16 rotations

Compute the Hadamard/block rotation in FP32 and round to BF16 at cache insertion. Rounding can change the result.

Maximum BF16 relative attention-output L2 was 4.319e-02.

The corresponding FP32 maximum was 2.913e-06, with zero budget violations.

| Run mode | Correct | Same generated tokens as the original run |
|---|---:|---:|
| native | 27/27 | 27/27 |
| identity | 27/27 | 27/27 |
| sign | 27/27 | 27/27 |
| rotation_bf16 | 27/27 | 27/27 |

Maximum absolute prefill-logit difference after mixing was 1.625.

The largest local BF16 score and probability differences were 8.0 and 0.515625. These are maxima across records.

Answer agreement applies to these development questions. Low-bit quantization was tested in a later stage.

## Files in the original run

- Per-question metadata recorded layer/head conventions and token/character positions.
- qkv_prefill.safetensors contained Q/K/V and attention outputs for all 36 layers.
- The first question also had qkv_decode.safetensors for one new query and the extended cache.
- rotations.safetensors contained per-layer/head rotations and sign-flip controls.
- local_metrics.jsonl recorded FP64, FP32 and BF16 score, softmax and output differences.
- comparisons.jsonl recorded prefill, teacher-forced decode and free-generation controls.
- tensor_manifest.json listed file digests, shapes and provenance.

Saved tensors totaled 1.332 GiB. Peak allocated/reserved GPU memory was 6.291/6.721 GiB.

The next stage tested identity and fixed Hadamard with 4-bit and 2-bit keys on the validated cache path.

## Independent readback

All 55 example tensors passed digest, shape, precision, question and token-position checks. Four independent CPU FP64 replays passed, with maximum score difference 1.137e-12. [Capture protocol](../../docs/ATTENTION_CAPTURE.md)
