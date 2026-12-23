import numpy as np

from .registry import register, require


def angles(x, y, k):
    u, v = x.svd[0], y.svd[0]
    r = min(k, u.shape[1], v.shape[1])
    require(r > 0, "zero shared rank")
    return np.clip(np.linalg.svd(u[:, :r].T @ v[:, :r], compute_uv=False), 0, 1), dict(rank=r)


@register(
    "subspace_overlap",
    options=("k_subspace",),
    invariances="orthogonal transforms and isotropic scaling",
)
def overlap(x, y, k_subspace):
    c, info = angles(x, y, k_subspace)
    return np.mean(c**2), info


@register(
    "mean_angle_deg",
    direction="lower",
    bounds=(0, 90),
    options=("k_subspace",),
    invariances="orthogonal transforms and isotropic scaling",
    units="degrees",
)
def angle(x, y, k_subspace):
    c, info = angles(x, y, k_subspace)
    return np.degrees(np.arccos(c)).mean(), info
