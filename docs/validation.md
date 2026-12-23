# Local CPU validation

Run these commands from the repository root with unused output paths. The real model snapshot was downloaded from the public Hugging Face repository at commit `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` into the ignored directory `weights/smol`. See the [README](../README.md) for the download command. No model files or run outputs belong in Git.

The main environment used the following setup and checks.

```bash
uv sync --locked --extra dev --extra vlm
export PATH=$PWD/.venv/bin:$PATH
uv lock --check
ruff check .
ruff format --check .
HF_HUB_OFFLINE=1 pytest -q -m 'not integration'
HF_HUB_OFFLINE=1 pytest -q -m integration
```

The first fixture was also exercised as separate prepare, train, extract, analyse and report processes under `runs/check`. The reproducibility checks use the following commands.

```bash
cr run --config configs/smoke.yaml --out runs/smoke
cr run --config configs/smoke.yaml --out runs/repeat
cr analyse --run runs/smoke --metrics linear_cka,rsa --analysis-id geometry
cr report --run runs/smoke --analysis-id geometry
python scripts/verify_repeat.py runs/smoke runs/repeat
python scripts/verify_reload.py runs/smoke
```

The second environment verifies that the optional VLM packages are unnecessary for the fixture. Use a shell with uv available. The offline sync assumes the dependencies are already cached.

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/cr-fixture-only
uv sync --locked --offline --extra dev
uv run --offline pytest -q -m 'not integration'
uv run --offline cr run --config configs/smoke.yaml --out runs/verified
uv run --offline python scripts/verify_repeat.py runs/smoke runs/verified
unset UV_PROJECT_ENVIRONMENT
```

The real-weight run used separate stages. A fresh process then reloaded all checkpoints to compare every capture and candidate score for the first clean colour example. The original extraction recomputed image embeddings during scoring. The final adapter reuses the detached visual embeddings within that batch. The reload check compares this implementation with the original saved results.

```bash
HF_HUB_OFFLINE=1 cr inspect --config configs/smolvlm-cpu.yaml
cr prepare --config configs/smolvlm-cpu.yaml --out runs/real
cr train --run runs/real
cr extract --run runs/real
HF_HUB_OFFLINE=1 python scripts/verify_reload.py runs/real
export HF_HUB_OFFLINE=1
cr analyse --run runs/real
cr report --run runs/real
```

The fixture comparison requires identical feature and prediction hashes and identical CSV fields except the run ID. It checks 12,096 data rows across five tables. Timings in `run.json` measure elapsed pipeline seconds per invocation and Linux process peak resident memory in KiB. They exclude Python startup and environment installation. They are machine-specific and concurrent workloads affect timings.

The CPU check does not verify CUDA execution, bfloat16, the 100-update pilot, training the connector or performance on natural images. For the smallest CUDA check after installing matching wheels, run `uv run --no-sync cr inspect --config configs/smolvlm.yaml`. This inspects loading and capture sites. Only a training run tests GPU optimisation.

## Observed results

The 19 offline tests and one real-weight integration test passed with zero skips. Ruff lint and format checks passed. The fixture ran in 6.35 seconds with 436 MiB peak RSS. The independent fixture-only environment reproduced all 12,096 result rows. Fixture results are **pipeline validation only**.

The real CPU stages took 6.64 seconds for training, 519.88 for extraction, 1.10 for analysis and 1.46 for reporting, with 1.84 GiB peak RSS. All 24 comparisons of the frozen vision and connector arrays against step zero were bitwise identical across tasks, splits and conditions. All three real checkpoints reproduced the checked example's 11 captures and candidate scores. Clean colour accuracy remained 3/6 throughout. The two-step run is too small to estimate retention reliably.
