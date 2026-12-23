"""Model-independent array comparisons with explicit alignment."""

import numpy as np

from ..contracts import FeatureBatch
from . import direct, geometry, probes, spectral, subspace  # noqa: F401
from .registry import METRICS, Matrix, evaluate, select


def compare_arrays(
    x,
    x_ids,
    y,
    y_ids,
    metrics=("linear_cka", "rsa"),
    *,
    shared_coordinates=False,
    k_neighbors=5,
    k_subspace=5,
):
    x_ids = list(x_ids)
    ids = sorted(x_ids)

    def matrix(values, keys):
        return Matrix(FeatureBatch(None, list(keys), np.asarray(values)).aligned(ids))

    a, b = matrix(x, x_ids), matrix(y, y_ids)
    results = {}
    for name in select(list(metrics)):
        spec = METRICS[name][1]
        if spec["kind"] != "pair":
            raise ValueError("select pair metrics")
        if spec["shared_coordinates"] and (not shared_coordinates or a.raw.shape != b.raw.shape):
            raise ValueError("requires common coordinates and equal width")
        results[name] = evaluate(name, a, b, k_neighbors=k_neighbors, k_subspace=k_subspace)
    return results


def compare_blocks(left_root, left_key, right_root, right_key, *, mapping=None, **options):
    from ..storage import load, read

    def block(root, key):
        return load(root / "features", key, read(root / "run.json")["identity"])

    a, b = block(left_root, left_key), block(right_root, right_key)
    if left_key.task_id != right_key.task_id and mapping is None:
        raise ValueError("provide an explicit shared-scene ID mapping")
    ids = a.ids
    if mapping is None:
        mapping = {sid: sid for sid in ids}
    if set(mapping) != set(ids):
        raise ValueError("incomplete mapping")
    ids = [mapping[k] for k in ids]

    def scenes(root, key, batch):
        return dict(
            zip(
                batch.ids,
                read(root / "features" / key.path() / "meta.json")["provenance"]["groups"],
            )
        )

    sa, sb = scenes(left_root, left_key, a), scenes(right_root, right_key, b)
    if any(sa[k] != sb.get(v) for k, v in mapping.items()):
        raise ValueError("mismatched scenes")
    results = compare_arrays(a.values, ids, b.values, b.ids, **options)
    return dict(
        left=vars(left_key),
        right=vars(right_key),
        mapping=mapping,
        results={k: vars(v) for k, v in results.items()},
    )
