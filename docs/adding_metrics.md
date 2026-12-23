# Adding a metric

Add a decorated function to an existing module such as `metrics/direct.py`. The registry imports that module when selecting metrics. New modules also need an import in `registry.select`. Use unique names and increment the version metadata if the estimator changes.

This runnable example uses the smoke cache. It computes mean absolute change per coordinate in activation units. Zero means unchanged. Smaller values indicate less change. Inputs must be finite, aligned and share coordinates. A failed requirement yields a blank CSV value with a reason.

```python
from pathlib import Path
import numpy as np
from continual_representations.contracts import FeatureKey
from continual_representations.metrics.registry import Matrix, evaluate, register, require
from continual_representations.storage import load, read


@register("mean_absolute_change", direction="lower", bounds=(0, None))
def change(x, y):
    require(x.raw.shape == y.raw.shape, "different coordinates")
    return np.abs(x.raw - y.raw).mean()


root = Path("runs/smoke")
meta = read(root / "run.json")


def batch(i):
    key = FeatureKey(
        meta["checkpoints"][i]["checkpoint_id"], "colour", "eval", "clean", "vision", "mean"
    )
    return load(root / "features", key, meta["identity"])


a, b = batch(0), batch(-1)
ids = sorted(a.ids)
x, y = Matrix(a.aligned(ids)), Matrix(b.aligned(ids))
assert evaluate("mean_absolute_change", x, x).value == 0
assert evaluate("mean_absolute_change", x, y).value > 0
```

After adding the function to the package, run `cr analyse --run runs/smoke --metrics mean_absolute_change --analysis-id change`. Add identity, failure and expected-value tests in `tests/test_metrics.py`. Use `x.x` for column-centred data and `x.svd` for cached sample vectors and nonzero singular values. A single-matrix method takes an unused second argument and sets `kind="single"`. Supervised methods receive a predictor and held-out labels. New fitting policies must also define the training split in the comparison driver.
