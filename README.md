# Continual representations

Which hidden changes accompany loss of earlier skills or increased sensitivity to visual corruption while clean accuracy appears stable?

Train on colour then count. At every saved optimiser step, record prompt activations and closed-set predictions. Reuse the pooled matrices to compare geometry, readouts, motion and accuracy without loading model weights. Everything runs locally.

## CPU demonstration

Use Python 3.11+ and uv. Tested on Linux with Python 3.12.12 and PyTorch 2.8.0+cpu. The first sync needs a package cache or network access. The fixture needs no downloaded model, credentials or GPU.

```bash
uv sync --locked --extra dev
uv run --offline pytest -m "not integration"
uv run --offline cr run --config configs/smoke.yaml --out runs/smoke
uv run --offline cr analyse --run runs/smoke --metrics linear_cka,rsa --analysis-id geometry
uv run --offline cr report --run runs/smoke --analysis-id geometry
```

Open `runs/smoke/analyses/full/report.md` or `runs/smoke/analyses/geometry/report.md`. Fixture outputs are **pipeline validation only**. The tiny convolutional model trains for 20 updates and can stay near chance. On this machine the smoke run took about 6.4 seconds inside the pipeline with 436 MiB peak process RSS, 1.45 MiB of pooled values and roughly 18 MiB total on disk. Times exclude installation.

To repeat in a fresh directory and compare every table, training loss, prediction and feature file, run

```bash
uv run --offline cr run --config configs/smoke.yaml --out runs/repeat
uv run --offline python scripts/verify_repeat.py runs/smoke runs/repeat
```

Use a new output directory for every new experiment. For interrupted training or extraction, use `cr run --resume --out runs/smoke`. A completed cache is verified before reuse. Keep the resolved configuration and manifest unchanged. Use separate analysis IDs to retain alternative metric selections.

Individual stages work with the same layout.

```bash
cr prepare --config configs/smoke.yaml --out runs/staged
cr train --run runs/staged
cr extract --run runs/staged
cr analyse --run runs/staged
cr report --run runs/staged
```

The commands above assume an activated environment. Analysis reads run metadata, data, features and predictions. It verifies checkpoint hashes when that directory is present. Report rebuilding uses the analysis tables, run metadata and resolved configuration. Neither stage needs the base model or network.

## Real SmolVLM on CPU

The optional adapter uses [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3). The CPU configuration reads a local snapshot under `weights/smol`. Skip the download if the files are already present. For another snapshot location, set `model.local_path` to that directory. Keep the pinned commit consistent with its contents.

```bash
uv sync --locked --extra dev --extra vlm
uv run --extra vlm hf download HuggingFaceTB/SmolVLM-256M-Instruct \
  --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 \
  --include '*.json' '*.txt' 'model.safetensors' --local-dir weights/smol
uv run --offline --extra vlm cr inspect --config configs/smolvlm-cpu.yaml
uv run --offline --extra dev --extra vlm pytest -m integration
uv run --offline --extra vlm cr run --config configs/smolvlm-cpu.yaml --out runs/real
```

The real CPU check uses float32, two LoRA updates (one per task), 460,800 trainable parameters, nine probe-fit scenes and six evaluation scenes per task, clean and blurred. Allow several minutes for extraction, about 500 MiB for the snapshot and at least 2 GiB process memory plus system overhead. This checks execution on real weights. It is too small for conclusions about forgetting. The integration test uses an even smaller clean evaluation set and skips with a reason if optional packages or the local snapshot are absent.

## Larger pilot

`configs/smolvlm.yaml` requests CUDA, bfloat16, 50 updates per task, accumulation 4, rank 8, alpha 16 and a frozen connector. It can download the pinned revision. This path has not been tested on CUDA. The Linux lock defaults to CPU wheels. On a compatible GPU host, use an environment with matching CUDA builds of torch 2.8.0 and torchvision 0.23.0. For example, with a driver supporting CUDA 12.8, after the VLM sync run

```bash
uv pip install --reinstall-package torch --reinstall-package torchvision --index https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128
uv run --no-sync cr inspect --config configs/smolvlm.yaml
uv run --no-sync cr run --config configs/smolvlm.yaml --out runs/pilot
```

The GPU estimate is a rough planning allowance. Check actual memory on the target machine. The cache limit applies to pooled arrays alone. Leave room for checkpoints, image files, predictions and analysis tables. If memory is tight reduce the batch or sites explicitly in a new configuration.

## Reading results

- **Accuracy** follows valid candidate choices per condition in percent. Dashed lines mark task ends. Overlapping lines represent matching scores.
- **CKA** compares each clean layer and pooling rule with its reference. High similarity can coexist with changed coordinates. Grey cells indicate missing values.
- **Probes** compare a fixed task-end readout with one refitted at each step, plus nearest centroids. The fixed curve starts when that task finishes.
- **Drift** pairs raw feature displacement with the clean minus altered accuracy gap in percentage points. Points follow optimiser order. Numbers identify the starting and task-end steps.

Reports omit plots whose inputs were excluded. Open the CSVs for other sites, conditions, spectral measures, references, uncertainty intervals and signed forgetting. See [protocol](docs/protocol.md) for definitions, controls and confounds and [adding metrics](docs/adding_metrics.md) for an executable example.

## Local data

Set `data.source` to `jsonl`, provide `data.manifest`, two ordered task names, a `vocab` mapping of tasks to distinct candidate strings, and exact counts for each split per task. Supply a fixed `paraphrases` mapping when using paraphrase or combined conditions. Each line needs `sample_id`, `scene_id`, `task_id`, `split`, `image_path` relative to the manifest, `question`, `label` and the image's hexadecimal `sha256`. Use unique sample IDs, one example per scene per task, and keep each scene in one split across tasks. Probe-fit must contain every class. Imported images are copied into the run. Inspect `data/contact_sheet.png` for semantic validity before interpreting results.

See the [local validation commands](docs/validation.md) for the reload and repeat checks.
