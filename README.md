# Continual representations

See [named module capture](docs/named_modules.md) to list PyTorch layers, select inner modules in YAML or capture a model already loaded in Python.

Compare what changes inside a model across ordered snapshots. Use your own local weights or train a sequence of tasks. Capture prompt or image features once, then run geometry, spectrum, probes and reporting offline. The time axis is the supplied snapshot order or actual optimiser steps.

## Compare two local image models on CPU

From the repository root, with Python 3.11+ and uv, run

```bash
uv sync --locked --extra dev --extra vision
uv run --offline --extra vision python scripts/make_phase2_fixtures.py
uv run --offline cr list
uv run --offline --extra vision cr inspect --config configs/v2/resnet-external.yaml
uv run --offline --extra vision cr run --config configs/v2/resnet-external.yaml --out runs/external-demo
uv run --offline cr analyse --run runs/external-demo --metrics linear_cka,rsa,stable_rank --analysis-id extra
uv run --offline cr report --run runs/external-demo --analysis-id extra
```

Open `runs/external-demo/analyses/full/report.md` and `analyses/extra/report.md` inside the same run. The first analysis compares three sites on eight images. The second adds stable rank from the feature cache. The synthetic ResNet pair differs only in a late convolution. It checks extraction correctness and supplies no evidence about learning. The generator writes about 86 MiB into the ignored example directories and replaces its own fixture files on rerun.

To use your own snapshots, change the manifest and data paths in [resnet-external.yaml](configs/v2/resnet-external.yaml). Follow the [snapshot guide](docs/external_checkpoints.md) for class mappings, integrity checks and staged commands.

## Train a sequence

```bash
uv run --offline cr validate --config configs/v2/tiny-three-tasks.yaml
uv run --offline cr run --config configs/v2/tiny-three-tasks.yaml --out runs/three-demo
uv run --offline cr run --config configs/v2/smoke.yaml --out runs/smoke-demo
uv run --offline python scripts/verify_reload.py runs/smoke-demo
```

The three-task config uses the generated JSONL. The self-contained smoke config renders its own colour and count scenes. Tiny results are **pipeline validation only**. Change the ordered tasks, candidates, data, conditions, update schedule, capture sites, reducers and metric list in YAML. See [adding a task](docs/adding_task.md) for a worked example and repeated phases.

| Adapter | Required inputs | Evaluation | Checkpoints and training |
|---|---|---|---|
| Tiny | Image and text | Candidate logits or features | Local state or sequential full updates |
| SmolVLM | Image and text | Mean answer log probability or features | Pinned base plus local adapter or sequential LoRA |
| ResNet-18 | Image | Features or mapped class logits | Local full state, evaluation only |

A new architecture needs a [Python adapter](docs/adding_model.md). A new file format, scoring convention, optimiser strategy or reducer also needs Python. The test-only text encoder shows how to register a model and dataset without editing orchestration. The [metric guide](docs/adding_metrics.md) includes the standalone array API.

## Real SmolVLM on CPU

Install the optional dependencies and obtain the pinned snapshot if it is absent. The CPU config expects the snapshot at `weights/smol` relative to the repository root.

```bash
uv sync --locked --extra dev --extra vlm
uv run --extra vlm hf download HuggingFaceTB/SmolVLM-256M-Instruct \
  --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 \
  --include '*.json' '*.txt' 'model.safetensors' --local-dir weights/smol
uv run --offline --extra vlm cr inspect --config configs/v2/smolvlm-cpu.yaml
uv run --offline --extra vlm cr run --config configs/v2/smolvlm-cpu.yaml --out runs/real-demo
```

Allow about 500 MiB for the snapshot, several minutes of CPU time and at least 2 GiB of process memory plus system overhead. Two updates and six evaluation scenes per task exercise the pipeline. They cannot establish a reliable retention estimate. The larger [CUDA pilot](configs/v2/smolvlm.yaml) requests bfloat16 and 50 updates per task. It requires matching CUDA builds of PyTorch and torchvision. The Linux lock selects CPU wheels. Use `uv run --no-sync` in a separately prepared GPU environment to preserve accelerator builds. CUDA remains untested.

## Operating a run

- `cr validate` checks the schema, examples and static compatibility. `cr inspect` builds the adapter and runs one batch. Indexed selectors are checked against the loaded model. The printed estimate covers pooled values. Allow additional space for inputs, checkpoints, sidecars and tables.
- Use a fresh output path, or `cr run --resume --out RUN` to restore the last completed optimiser step. An incomplete extraction starts again. A completed cache is hash checked. Source weights must remain available for resume.
- `cr analyse` reads the saved config, run metadata, features and any predictions. `cr report` reads the config, metadata and selected analysis tables. Both work without original images, weights, optional model packages or network. Supply a new analysis ID when changing metrics.
- Each report links its CSVs and applicable PNG/SVG plots. Accuracy is candidate-restricted. Probe plots compare task-end and refitted readouts. CKA and RSA heatmaps show layer geometry. Drift plots pair displacement with clean minus shifted accuracy. Snapshot IDs replace update steps when no steps were supplied. See the [protocol](docs/protocol.md) and [validation log](docs/validation.md).

## Schema change

Schema 2 is the only experiment format. Existing runs stay on disk unchanged. Use the earlier checkout to read schema 1 outputs or re-extract with a new configuration.

| Previous setting | Schema 2 |
|---|---|
| `data.tasks`, `data.vocab` | Ordered top-level `tasks` records with explicit candidates |
| Implicit training | `checkpoints.source` selects train or external |
| Global pooling list | One site and reducer per capture entry |
| Cache settings under capture | `storage.dtype`, `storage.max_cache_gib`, `storage.allow_over_budget` |
| Working-directory paths | Paths relative to the file declaring them |
