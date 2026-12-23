# Adding a metric

Add a decorated function to an existing module such as `metrics/direct.py`. The registry imports that module when selecting metrics. New modules also need an import in `metrics.__init__`. Use unique names and increment the version metadata if the estimator changes.

This runnable example uses the smoke cache. It computes mean absolute change per coordinate in activation units. Zero means unchanged. Smaller values indicate less change. Inputs must be finite, aligned and share coordinates. A failed requirement yields a blank CSV value with a reason.

```python
from pathlib import Path
import numpy as np
from continual_representations.contracts import FeatureKey
from continual_representations.metrics.registry import Matrix, evaluate, register, require
from continual_representations.storage import load, read


@register("mean_absolute_change", direction="lower", bounds=(0, None), coordinates=True, min_rows=1)
def change(x, y):
    require(x.raw.shape == y.raw.shape, "different coordinates")
    return np.abs(x.raw - y.raw).mean()


root = Path("runs/p2/smoke")
meta = read(root / "run.json")


def batch(i):
    key = FeatureKey(meta["snapshots"][i]["id"], "colour", "eval", "clean", "vision", "mean")
    return load(root / "features", key, meta["identity"])


a, b = batch(0), batch(-1)
ids = sorted(a.ids)
x, y = Matrix(a.aligned(ids)), Matrix(b.aligned(ids))
assert evaluate("mean_absolute_change", x, x).value == 0
assert evaluate("mean_absolute_change", x, y).value > 0
```

After adding the function to the package, run `cr analyse --run runs/p2/smoke --metrics mean_absolute_change --analysis-id change`. Add identity, failure and expected-value tests in `tests/test_metrics.py`. Use `x.x` for column-centred data and `x.svd` for cached sample vectors and nonzero singular values. A single-matrix method takes an unused second argument and sets `kind="single"`. Supervised methods receive a predictor and held-out labels. New fitting policies must also define the training split in the comparison driver.

## Standalone arrays

Pass stable row IDs in the same order as each input. CKA and RSA accept differing widths. The return value maps metric names to MetricResult records. A numerical degeneracy produces a null value with a reason. Mismatched or duplicate IDs fail before metric evaluation. Direct coordinate comparisons additionally require equal widths and an explicit shared_coordinates=True.

```python
import numpy as np
from continual_representations.metrics import compare_arrays

x = np.arange(12).reshape(4, 3)
y = np.column_stack([x, x])[::-1]
ids = ["b", "a", "c", "d"]
scores = compare_arrays(x, ids, y, ids[::-1], metrics=["linear_cka", "rsa"])
assert np.isclose(scores["linear_cka"].value, 1)
```

For cached cross-model comparisons, use `compare_blocks(left_run, left_key, right_run, right_key, mapping=...)` with pathlib paths and explicit FeatureKey objects. The result includes both keys and the left-to-right ID mapping for recording with the experiment. A cross-task mapping must cover the entire left block, match all right IDs exactly once and preserve group IDs. Pass only datasets whose group IDs identify the same underlying scenes. Never infer a match from width or row order.
