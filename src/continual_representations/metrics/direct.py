from numpy.linalg import norm

from .registry import register, require


@register("row_cosine", bounds=(-1, 1), coordinates=True, min_rows=1)
def cosine(x, y):
    require(x.raw.shape == y.raw.shape, "different coordinates")
    d = norm(x.raw, axis=1) * norm(y.raw, axis=1)
    keep = d > 0
    require(keep.any(), f"all {len(d)} pairs excluded")
    return ((x.raw * y.raw).sum(1)[keep] / d[keep]).mean(), dict(excluded=int((~keep).sum()))


@register("relative_l2", direction="lower", bounds=(0, None), coordinates=True, min_rows=1)
def relative(x, y):
    require(x.raw.shape == y.raw.shape, "different coordinates")
    require(norm(x.raw) > 0)
    return norm(y.raw - x.raw) / norm(x.raw)
