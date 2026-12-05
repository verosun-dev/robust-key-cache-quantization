# Frozen checkpoint inference replay

This bundle provides optional GPU reevaluation of the paper's 4-bit, group-32 Key quantization experiment. It runs the original frozen Step 6 inference engine, with the same weights, per-fold rotation checkpoints, query coverage bases and prompts. The portable plan replaces the historical machine's absolute paths with relative paths and records the original plan SHA-256. It contains one copy of each distinct checkpoint. The factual and numerical worst-type entries intentionally refer to the same bytes.

The independent CPU workflow in [`../repro/`](../repro/) rebuilds reported statistics from the original saved outputs. Use that workflow to verify the numbers in the paper. The optional GPU workflow generates new outputs, and the report was prepared from the original run. Bitwise agreement on another machine depends on the numerical software stack and GPU.

## Check the bundle

From the repository root, run the following with Python 3.11 or later. The basic check uses only the standard library and reports the 216 held-out and 432 seen questions per fold. With the recorded dependencies installed, `--check-engine` also checks imports and resolves the 108-document schedule to 7,776 physical generations. It does not load a model.

```sh
python artifacts/inference/replay.py verify
python artifacts/inference/replay.py verify --check-engine
```

## Prepare a local model snapshot

The original run used Python 3.14.2, CUDA PyTorch 2.12.1+cu132, Transformers 4.57.6, safetensors 0.8.0 and an RTX 5060 Laptop GPU. The complete recorded inference dependencies are in [`environment-pinned.txt`](environment-pinned.txt). Install a CUDA PyTorch build for your platform and GPU, then install the remaining dependencies with the versions in that file. The replay checks Transformers 4.57.6 explicitly because the attention adapter depends on its implementation. The original NumPy and SciPy versions were 2.4.6 and 1.17.1 respectively. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

The required model is `Qwen/Qwen2.5-3B-Instruct` at Hugging Face revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Use an existing local snapshot or download the pinned version with the installed `huggingface_hub` package. The two weight shards take about 6.2 GB. The replay checks the weight, configuration and tokenizer hashes before loading.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct",
    revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
    local_dir="qwen2.5-3b-instruct-pinned",
)
```

```sh
python artifacts/inference/replay.py verify --model-dir qwen2.5-3b-instruct-pinned
```

## Run the optional reevaluation

```sh
python artifacts/inference/replay.py run --model-dir qwen2.5-3b-instruct-pinned --output step6-replay
```

The replay expects a BF16-capable CUDA GPU and performs the full 108-document evaluation with 12 physical variants. It uses eager attention and offline BF16 model loading. Every output directory belongs to a single recorded execution environment. If the run is interrupted, pass `--resume` with the same arguments and stack to reuse checked document records.

`step6-replay/documents/` contains exact-match outputs, generated token IDs, per-layer Key and attention errors, coverage and native-prefix fingerprints. `correct_counts.json` reports correct counts by fold, seen/held-out role and method. `execution.json` records the portable plan, runner and execution environment binding. The inference code exposes the original record schema for independent statistical analysis. The included model manifest holds only hashes and model identity.

The portable entry point passed checksum, fold-membership, engine import and schedule validation. A new GPU evaluation was outside the preparation of this release.

## English release and experiment provenance

The dataset documents, fold memberships, model manifest and checkpoint files have the same bytes as the original release. The public guide, development preview and preflight report labels are in English. The prompt builder uses Unicode escapes for the two original bilingual field labels so replay sends the exact text used during evaluation. The released inference prompts, generated outputs and scoring rules therefore remain comparable to the original experiment.

The English release has its own dataset manifest and portable replay-plan digests. The original experiment plan and archived-output provenance keep their historical identifiers. Resume a replay with the same release and environment that created its output directory.

| Artifact | Original handoff SHA-256 | English release SHA-256 |
| --- | --- | --- |
| Dataset manifest | `9818541ddc4a743861addb1120ead879d539f56d4f71eb469ef435835a9f382c` | `2b3d55bc19c0ea2f9b4de4c5a2946c78773653ebd0dbdd7be5eaf6e0bc7ebf6f` |
| Portable replay plan | `2195252610422ea1fc3b03e2df4279eef0a20205ec9d34c7d3d5e51746ff5a56` | `97fd88903d944c768a8ba1a2396af9b4cbb0f938ba8e756502fec47bc45641b7` |
