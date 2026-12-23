# Phase 2 CPU validation

The starting commit was `063f9f1`. The pre-refactor run and tests used the original checkout and the existing locked Linux environment with Python 3.12.12 and PyTorch 2.8.0+cpu. Source weights, generated examples, baseline files and run outputs stay outside version control.

## Baseline

```bash
export PATH=$PWD/.venv/bin:$PATH
pytest -q -m 'not integration'
cr run --config configs/smoke.yaml --out /tmp/cr-p2-baseline
```

The baseline passed 19 offline tests. Its resolved configuration, samples, saved weights, hashes and tables remain under the temporary directory. The independently saved schema 1 real-weight reference is `runs/real`. Schema 2 intentionally drops comparisons of a checkpoint against itself in the same condition. The regression script removes these redundant rows, ignores run identifiers and new units metadata, and normalises the case of the model display name.

## Current commands

Use fresh output paths for new experiments. The following commands show the paths used locally, including the two-stage progression from external extraction to offline reanalysis.

```bash
uv sync --locked --offline --all-extras
export PATH=$PWD/.venv/bin:$PATH
python scripts/make_phase2_fixtures.py
cr list
cr validate --config configs/v2/tiny-three-tasks.yaml
cr inspect --config configs/v2/resnet-external.yaml
cr run --config configs/v2/smoke.yaml --out runs/p2/smoke
cr run --config configs/v2/tiny-three-tasks.yaml --out runs/p2/three
cr run --config configs/v2/resnet-external.yaml --out runs/p2/external
python scripts/verify_repeat.py /tmp/cr-p2-baseline runs/p2/smoke
python scripts/verify_reload.py runs/p2/smoke
```

[Staged import commands](external_checkpoints.md) were also exercised under `runs/p2/staged`. The original external input directory was temporarily moved out of reach during the following offline test. A separate environment omitted both optional model extras.

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/cr-fixture-only
uv sync --locked --offline --extra dev
uv run --offline cr analyse --run runs/p2/external --metrics linear_cka,rsa,stable_rank --analysis-id extra
uv run --offline cr report --run runs/p2/external --analysis-id extra
unset UV_PROJECT_ENVIRONMENT
```

The real model used the pinned local snapshot described in the README.

```bash
export HF_HUB_OFFLINE=1
cr prepare --config configs/v2/smolvlm-cpu.yaml --out runs/p2real
cr train --run runs/p2real
cr extract --run runs/p2real
cr analyse --run runs/p2real
cr report --run runs/p2real
python scripts/verify_repeat.py runs/real runs/p2real
pytest -q
ruff check .
ruff format --check .
uv lock --check
```

## Observations

| Check | Result |
|---|---|
| Tiny smoke, pipeline validation only | 440 arrays, 88 prediction files and all 11,520 retained CSV records matched exactly |
| Three tasks, pipeline validation only | Seven snapshots at 0, 5, 10, 15, 20, 25 and 30, with shape, count and colour completing at 10, 20 and 30 |
| External ResNet | Six arrays and six distinct comparisons. Layer 2 identical, layer 4 changed. No training, optimiser or scoring |
| Offline extra | Stable rank added without source weights. The original analysis stayed intact |
| Real CPU SmolVLM | 198 arrays, 12 prediction files and all 3,378 retained CSV records matched. Two LoRA updates and six evaluation scenes per task |

The current real run measured about 5 seconds of training and 208 seconds of extraction with peak process RSS about 1.84 GiB. Results depend on machine load. The full CPU suite passed 29 tests with no skips, including a test-only text adapter, a native snapshot reimport and the real-weight integration test. CUDA, bfloat16 execution, connector training, the full 100-update pilot and natural-image performance remain unverified. The fixtures cannot support conclusions about learned robustness.
