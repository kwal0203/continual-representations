import numpy as np

from .registry import register, require


def spectrum(x):
    s = x.svd[1]
    require(len(s), "zero rank")
    return s


@register(
    "effective_rank",
    "single",
    "descriptive",
    (1, None),
    invariances="orthogonal transforms and isotropic scaling",
)
def effective(x, y):
    s = spectrum(x)
    p = s / s.sum()
    return np.exp(-p @ np.log(p))


@register(
    "stable_rank",
    "single",
    "descriptive",
    (1, None),
    invariances="orthogonal transforms and isotropic scaling",
)
def stable(x, y):
    s = spectrum(x)
    return (s @ s) / s[0] ** 2


@register(
    "participation_ratio",
    "single",
    "descriptive",
    (1, None),
    invariances="orthogonal transforms and isotropic scaling",
)
def participation(x, y):
    e = spectrum(x) ** 2
    return e.sum() ** 2 / (e @ e)


@register(
    "topk_energy",
    "single",
    "descriptive",
    options=("k_subspace",),
    invariances="orthogonal transforms and isotropic scaling",
)
def energy(x, y, k_subspace):
    e = spectrum(x) ** 2
    return e[:k_subspace].sum() / e.sum()
