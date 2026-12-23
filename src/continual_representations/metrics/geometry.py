import numpy as np
from numpy.linalg import norm
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from .registry import register, require


@register("linear_cka", invariances="orthogonal transforms and isotropic scaling")
def cka(x, y):
    d = norm(x.gram) * norm(y.gram)
    require(d > 0)
    return (x.gram * y.gram).sum() / d


def unbiased(k, other):
    n = len(k)
    a, b = k.sum(0), other.sum(0)
    return ((k * other).sum() + a.sum() * b.sum() / ((n - 1) * (n - 2)) - 2 * a @ b / (n - 2)) / (
        n * (n - 3)
    )


@register(
    "debiased_cka",
    bounds=(-1, 1),
    invariances="orthogonal transforms and isotropic scaling",
    min_rows=4,
)
def debiased(x, y):
    require(len(x.raw) >= 4, "need N >= 4")
    k, other = x.gram.copy(), y.gram.copy()
    for g in [k, other]:
        np.fill_diagonal(g, 0)
    a, b = unbiased(k, k), unbiased(other, other)
    require(a > 0 and b > 0, "nonpositive self HSIC")
    return unbiased(k, other) / np.sqrt(a * b)


@register(
    "rsa", bounds=(-1, 1), invariances="orthogonal transforms and isotropic scaling", min_rows=3
)
def rsa(x, y):
    a, b = rankdata(x.distances), rankdata(y.distances)
    require(len(a) > 1 and np.ptp(a) > 0 and np.ptp(b) > 0, "constant distances")
    return np.corrcoef(a, b)[0, 1]


@register(
    "procrustes",
    direction="lower",
    bounds=(0, 2**0.5),
    invariances="orthogonal transforms and isotropic scaling",
)
def residual(x, y):
    u, s = x.svd
    v, t = y.svd
    require(len(s) * len(t) > 0)
    cross = (s[:, None] / norm(s)) * (u.T @ v) * (t / norm(t))
    r = 1 - np.linalg.svd(cross, compute_uv=False).sum()
    return 0.0 if r < 1e-14 else np.sqrt(2 * r)


@register(
    "knn_overlap",
    options=("k_neighbors",),
    invariances="orthogonal transforms and isotropic scaling",
)
def neighbors(x, y, k_neighbors):
    # Input rows are sorted by canonical ID.
    k = k_neighbors
    require(0 < k < len(x.raw), "require 0 < k < N")

    def indices(m):
        d = squareform(m.distances)
        np.fill_diagonal(d, np.inf)
        return np.argsort(d, kind="stable")[:, :k]

    return np.mean([len(set(a) & set(b)) / k for a, b in zip(indices(x), indices(y))])
