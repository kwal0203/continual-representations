# Capture PyTorch layers by name

## Inspect a registered model

Run from the repository root. The fixture generator replaces its own synthetic examples. Skip generation if you already have them. Use a new run path for each experiment.

```bash
uv sync --locked --extra dev --extra vision
uv run --offline --extra vision python scripts/make_phase2_fixtures.py
uv run --offline --extra vision cr modules --config configs/v2/resnet-external.yaml
uv run --offline --extra vision cr modules --config configs/v2/resnet-external.yaml --filter 'layer1.*' --dry-run
uv run --offline --extra vision cr inspect --config configs/v2/resnet-named.yaml
uv run --offline --extra vision cr run --config configs/v2/resnet-named.yaml --out runs/named-verified
uv run --offline cr analyse --run runs/named-verified --metrics linear_cka --analysis-id cka
uv run --offline cr report --run runs/named-verified --analysis-id cka
```

Open `runs/named-verified/analyses/full/report.md` or the separate `analyses/cka/report.md`. The last two commands need only the run cache and core dependencies.

Each discovery line is JSON. The first name is canonical. Other names for the same object appear under aliases. Listing ignores the capture section. Dry-run records call counts and output structures for one representative prompt batch at the first snapshot, or at initialisation for training. Zero calls means the registered module was unused on that batch. A different input may follow a different branch.

| Adapter | Root for physical paths | Example |
|---|---|---|
| ResNet-18 | Underlying torchvision network | `layer1.0.conv1` |
| Tiny | Tiny module itself | `vision.0`, `blocks.1`, `head` |
| SmolVLM | Multimodal core inside the PEFT wrapper | `text_model.layers.0`, `vision_model`, `connector` |
| Python API | The supplied module | `0` in an nn.Sequential |

Use exact nonempty paths in YAML. Globs apply only to listing. A hook sees the value returned by the module. Functional operations such as `torch.relu(x)` have no standalone name. A container invoked by iterating over its children may never execute its own forward.

## Choose outputs

Logical sites and physical paths can coexist. Physical cache names start with `module.`. These entries capture the same ResNet block twice through a single hook, plus the second invocation of a reused ReLU.

```yaml
capture:
  - {site: layer4, reducer: spatial_mean}
  - {module: layer4, reducer: spatial_mean}
  - {module: layer1.0.relu, call: 1, alias: after_add, reducer: spatial_mean}
```

An alias names a result. It cannot distinguish invocations without `call`. Calls are zero-based and reset on every forward. Omitting call requires exactly one invocation. Use distinct aliases for repeated selections of a path. An output must be a tensor or be selected from a tuple/list by integer index or a mapping by string key. For a hypothetical transformer returning a tuple with a mapping in element zero, use

```yaml
capture:
  - module: encoder.layers.3
    output_path: [0, hidden]
    layout: BTD
    reducer: mean
    mask: attention_mask
```

| Layout | Reducer | Mask |
|---|---|---|
| BD | identity | None |
| BCHW | spatial_mean | Optional binary BHW |
| BTD | mean or last | Binary BT for the actual returned sequence |
| BTD | visual_mean or text_mean | Corresponding modality mask |

Layouts follow the reducer unless explicitly given. Supply a mask key for padded sequences and when the batch carries masks. A mask-free BTD batch asserts that every token is valid. The caller must verify axis semantics, especially for attention heads or transposed outputs. Tiny exposes attention_mask, patch_tokens and fusion_tokens. SmolVLM exposes vision, projector, visual_mean, text_mean and attention_mask for the expanded prompt. Use the matching mask for tiled visual layers. The extractor regroups supported tiles before pooling. It rejects incompatible shapes, empty mask rows, unresolved calls and changes in pooled width or dtype. No automatic unpooled archive is created.

## Already have a model in Python?

```python
import torch
from torch import nn
from continual_representations import capture_batch, list_modules
from continual_representations.metrics import compare_arrays

torch.manual_seed(17)
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
x = torch.randn(4, 8)
ids = ["a", "b", "c", "d"]
print(list_modules(model))
plan = [{"module": "0", "reducer": "identity"}, {"module": "2", "reducer": "identity"}]
features = capture_batch(model, args=(x,), sample_ids=ids, capture=plan)
assert features["0"].shape == (4, 16)
assert features["2"].shape == (4, 3)
scores = compare_arrays(features["0"], ids, features["2"], ids)
print(scores["linear_cka"].value)
```

Use `kwargs` for model arguments and `masks` for a separate capture mask mapping. Inputs stay on the caller's chosen device. Capture runs exactly one evaluation forward under inference mode, restores the original per-module training flags and returns independent float32 NumPy arrays in sample order. Passing args or kwargs to list_modules runs a separate metadata-only forward.

## Stream batches into a standalone feature block

Continue the Python example. This uses a disk-backed staging array and the same atomic block writer as the CLI. Replace the demonstration snapshot identifier with a stable revision or weight hash in real work.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from continual_representations.contracts import FeatureBatch, FeatureKey
from continual_representations.storage import cache, fingerprint, load

root = Path("runs/python-example/features")
key = FeatureKey("seed17", "demo", "eval", "clean", "module.0", "identity")
provenance = dict(snapshot="seed17", selection=plan[0], groups=ids, labels=[None] * len(ids))
identity = fingerprint([vars(key), provenance])
with TemporaryDirectory() as tmp:
    values = np.memmap(Path(tmp) / "stage", mode="w+", dtype="float32", shape=(len(ids), 16))
    for start in range(0, len(ids), 2):
        part = slice(start, start + 2)
        batch = capture_batch(model, args=(x[part],), sample_ids=ids[part], capture=plan[:1])
        values[part] = batch["0"]
    cache(root, FeatureBatch(key, ids, values), identity, provenance)
    del values
saved = load(root, key, identity)
np.testing.assert_allclose(saved.aligned(ids), features["0"], atol=1e-6)
```

This writes one block for Python reuse. The complete CLI report also needs a run manifest and analysis tables. Use a registered adapter when the CLI must construct the model, prepare inputs or restore weights. A state dictionary alone does not specify those operations.

## CPU verification

Tested the working tree based on `a9d3753`. The baseline had 28 passing offline tests. After implementation, `HF_HUB_OFFLINE=1 pytest -q -m 'not integration'` passed 36 tests and `HF_HUB_OFFLINE=1 pytest -m integration -q` passed the real SmolVLM test separately. No failures or skips. The repository uses schema 2 for experiments and schema 1 for snapshot manifests.

Discovery listed 67 canonical ResNet module paths and 12 matches for `layer1.*`. The two synthetic snapshots produced six blocks with the same eight ordered example IDs. The integration checks in [test_named_modules.py](../tests/test_named_modules.py) compared the first convolution against an independent forward hook and the final stage against its logical site. Maximum absolute differences were zero on both snapshots. Only the late residual block was perturbed, so the first two modules kept identical features.

| Physical module | Pooled shape | Linear CKA | RSA |
|---|---:|---:|---:|
| layer1.0.conv1 | 8 × 64 | 1.000000 | 1.000000 |
| layer2.1.conv2 | 8 × 128 | 1.000000 | 1.000000 |
| layer4 | 8 × 512 | 0.994437 | 0.976464 |

The original analysis stayed intact during a separate CKA-only reanalysis without source weights. Both snapshots also passed `python scripts/verify_reload.py runs/named-verified`. On a single real SmolVLM CPU prompt, `text_model.layers.0` with text_mean and `vision_model` with output_path [last_hidden_state] and mask vision matched their logical sites exactly, with shapes 1 × 576 and 1 × 768.

The API supports dense, real, batch-first tensors in the three layouts above. It cannot infer arbitrary axis permutations or observe functional expressions, skipped modules or layers called directly through .forward() without PyTorch hook dispatch. No CUDA validation was performed.
