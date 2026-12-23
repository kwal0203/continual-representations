from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.spatial.distance import pdist


@dataclass
class MetricResult:
    name: str
    value: float | None
    status: str
    reason: str
    n: int
    options: dict = field(default_factory=dict)


class Matrix:
    def __init__(self, x):
        self.raw = np.asarray(x, dtype=float)
        if self.raw.ndim != 2 or not self.raw.size or not np.isfinite(self.raw).all():
            raise ValueError("expected finite nonempty matrix")
        self.x = self.raw - self.raw.mean(0)
        if np.all(self.raw == self.raw[0]):
            self.x.fill(0)

    @cached_property
    def gram(self):
        return self.x @ self.x.T

    @cached_property
    def distances(self):
        return pdist(self.x)

    @cached_property
    def svd(self):
        u, s, _ = np.linalg.svd(self.x, full_matrices=False)
        rank = int((s > s[0] * max(self.x.shape) * np.finfo(float).eps).sum())
        return u[:, :rank], s[:rank]


METRICS = {}


def register(
    name,
    kind="pair",
    direction="higher",
    bounds=(0, 1),
    options=(),
    *,
    coordinates=False,
    min_rows=2,
    units="dimensionless",
    boundary=False,
    centroid=False,
    invariances="none assumed",
):
    def wrap(fn):
        if name in METRICS:
            raise ValueError(f"duplicate metric {name}")
        METRICS[name] = (
            fn,
            dict(
                kind=kind,
                direction=direction,
                bounds=bounds,
                options=options,
                version=1,
                requires_labels=kind == "supervised",
                requires_boundary=boundary,
                centroid=centroid,
                equal_width=coordinates,
                shared_coordinates=coordinates,
                min_rows=min_rows,
                requires_steps=False,
                units=units,
                invariances=invariances,
            ),
        )
        return fn

    return wrap


def select(names):
    if names == "all":
        return list(METRICS)
    if (
        not isinstance(names, list)
        or not names
        or len(set(names)) != len(names)
        or set(names) - METRICS.keys()
    ):
        raise ValueError(f"invalid metrics {names}")
    return names


def require(test, reason="zero denominator"):
    if not test:
        raise ValueError(reason)


def evaluate(name, x, y=None, **options):
    select([name])
    fn, meta = METRICS[name]
    n = len(x.raw)
    opts = {k: options[k] for k in meta["options"]}
    try:
        require(n >= meta["min_rows"], f"need N >= {meta['min_rows']}")
        if meta["kind"] == "pair":
            require(len(y.raw) == n, "unaligned rows")
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            result = fn(x, y, **opts)
            if isinstance(result, tuple):
                result, extra = result
                opts.update(extra)
            require(np.isfinite(result), "nonfinite result")
            return MetricResult(name, float(result), "ok", "", n, opts)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        return MetricResult(name, None, "undefined", str(e), n, opts)
