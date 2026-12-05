# Capturing Q/K/V and testing rotation invariance

The original run completed on December 2, 2026 (Beijing time). Its report is in `results/step3_capture_20261202_021537/`.

## Research question

Does rotating queries and keys together preserve attention before low-bit quantization, and does the implementation reproduce that symmetry?

This control isolates the numerical effect of the rotation before comparing quantization methods.

The query represents what a position is seeking. Keys determine the match strength for earlier positions, and values supply the information to combine. These are learned vectors.

## Mathematics and implementation

For column vectors and an orthogonal matrix satisfying the following identity, transform both vectors together.

\[
q'=Rq,\qquad k'=Rk,\qquad v'=v.
\]

The dot product then satisfies

\[
\frac{(Rq)^T(Rk)}{\sqrt d}
=\frac{q^T R^TRk}{\sqrt d}
=\frac{q^Tk}{\sqrt d}.
\]

With the same causal mask and logits, softmax gives the same probabilities and weighted output.

\[
\operatorname{softmax}(Q'K'^T/\sqrt d+M)V
=\operatorname{softmax}(QK^T/\sqrt d+M)V.
\]

The implementation stores row vectors and applies `x @ R.T`. Here `R = B @ H` combines a normalized Hadamard matrix with eight 16 × 16 orthogonal blocks. The fixed seed was 10559, with no fitting.

Each layer of Qwen2.5-3B-Instruct has 16 query heads, two physical KV heads and head dimension 128. Query heads 0–7 share the first KV head's rotation, and heads 8–15 share the second.

Each of the 36 layers can choose two elements of O(128). Inner-product symmetry motivates the experiment because coordinatewise quantization generally breaks it.

Apply the rotation after RoPE and before writing keys to the cache. A general rotation need not commute with RoPE. Rotate each new key once and leave the stored history and values intact.

## Captured tensors

The capture used the 27 frozen development questions from nine documents. Calibration, validation and test documents were reserved for later stages.

The following tensors were recorded in all 36 layers for every question.

| Tensor | Shape | Capture point and positions |
|---|---|---|
| Q | `[1,16,Nq,128]` | After RoPE, all positions from the first question token to the end of the prompt, plus diagnostic anchors |
| K | `[1,2,T,128]` | After RoPE and before GQA expansion, all prompt tokens |
| V | `[1,2,T,128]` | All prompt tokens, in the original coordinates |
| attention_output | `[1,16,Nq,128]` | Per-head weighted sum before concatenation and output projection |

T is the prompt length and Nq the number of recorded query positions. Activations were BF16. For the first question, a teacher-forced decode step supplied the same new token to every mode to compare subsequent logits and cache growth. Each mode also generated its own answers.

Metadata records question and evidence positions, answers, document strata, input IDs and the query-to-KV mapping. Fit query distributions using question tokens only. Answer-derived anchors serve diagnostics. Use the common context prefix when studying fixed keys.

## Results

### Local invariance in high precision

Real BF16 activations were cast to FP64 for replay. At most eight query positions per prefill layer plus one decode step gave 1,008 layer/stage records.

| Quantity | Maximum absolute difference across local checks | Prespecified tolerance |
|---|---:|---:|
| Orthogonality residual for R | 9.992×10⁻¹⁶ | 10⁻¹² |
| Attention scores | 6.821×10⁻¹³ | 10⁻⁸ |
| Softmax probabilities | 2.448×10⁻¹⁴ | 10⁻¹⁰ |
| Attention output | 3.912×10⁻¹⁴ | 10⁻⁸ |

All checks passed. FP32 replay met its prespecified error budget with a maximum relative output L2 difference of 2.913 × 10⁻⁶.

The model weights remained BF16. Four independent CPU FP64 einsum checks on saved first- and last-layer prefill and decode tensors passed. Their maximum absolute score difference was 1.137 × 10⁻¹².

### End-to-end controls and cache updates

| Mode | Correct answers | Identical generated tokens to the original model | Bitwise-identical prefill and decode logits |
|---|---:|---:|---|
| Original model | 27/27 | 27/27 | Reference |
| Capture adapter with no rotation | 27/27 | 27/27 | Yes |
| Matched Q/K coordinate sign flips | 27/27 | 27/27 | Yes |
| Hadamard and orthogonal blocks, rounded to BF16 | 27/27 | 27/27 | No |

The unrotated adapter reproduced the Step 2 token sequences. All 2,916 layer-level checks passed for prefix preservation, single writes of new keys and unmodified values.

A keys-only rotation failed the real-tensor check as expected. A regression test also exercised an incorrect GQA head mapping.

### BF16 rounding

The implementation computes a mixing rotation in FP32 and rounds back to BF16. The largest local differences were 8.0 in score, 0.515625 in softmax probability and 4.319% in relative attention-output L2.

End-to-end prefill logits differed by up to 1.625. All generated tokens matched on these development questions.

The rotation-only BF16 control separates rounding caused by the basis change from additional low-bit error.

### Common prefixes and matrix shapes

Different questions about one document share the same context tokens. Independent BF16 prefill at different total prompt lengths produced prefix differences up to 5.80% relative L2 and 10.375 in absolute value.

Replacing the suffix with fixed tokens at identical positions, lengths and masks left all 36 prefix layers bitwise identical. Equal-length development pairs also matched. This is consistent with shape-dependent rounding. The study did not isolate a CUDA kernel.

Replaying a subset of query rows changed multiplication shapes. The largest output difference was 0.078125, about 0.290% relative L2 at most. Full-shape replay of the worst sample matched all 36 captured layers bitwise, and subsetting reproduced the difference.

For fixed-context experiments, compute each document prefix once and clone it for every question. Match query rows, shape, precision and masks across methods. The independent full-prompt captures served the invariance check.

## Historical code and outputs

| Path | Purpose |
|---|---|
| `scripts/attention_geometry.py` | Qwen2 capture adapter, GQA mapping, orthogonal transforms and replay |
| `scripts/run_capture_invariance.py` | Capture and control runs on 27 development questions |
| `scripts/diagnose_capture_numerics.py` | Same-length suffix replacement and full-shape replay |
| `scripts/audit_capture.py` | File, SHA-256, shape and metadata audit with independent CPU replay |
| `tests/test_attention_geometry.py` | Three numerical, GQA and tiny-Qwen cache regression tests |
| `configs/capture_v1.json` | Model and data versions, seed and prespecified tolerances |
| `results/step3_capture_20261202_021537/report.md` | Experiment report |

The original workspace stored per-question metadata, prefill and logit tensors, and one decode capture. All 55 example tensor files passed SHA-256 checks. Example tensors occupied about 1.332 GiB, plus about 9 MiB for rotations. The release includes the report and selected source snapshots.

All nine integration tests passed (six data protocol and three attention tests), along with compilation and static checks. E402 exceptions accommodated environment and test-path initialization.

## Historical reproduction commands

The following PowerShell commands refer to the original full experiment checkout.

```powershell
& './.venv/Scripts/python.exe' -u scripts/run_capture_invariance.py
```

The runner creates a new results directory. Substitute that path below.

```powershell
& './.venv/Scripts/python.exe' scripts/diagnose_capture_numerics.py --run results/step3_capture_20261202_021537
& './.venv/Scripts/python.exe' scripts/audit_capture.py --run results/step3_capture_20261202_021537
& './.venv/Scripts/python.exe' -m pytest tests/test_attention_geometry.py -q
```

Inference took about 144 seconds on the original machine. Peak allocated/reserved GPU memory was 6.29/6.72 GiB, excluding subsequent diagnostics. The adapter was checked against Transformers 4.57.6.

The next experiment compared identity and fixed Hadamard under low-bit key quantization, retaining the rotation-only BF16 control.
