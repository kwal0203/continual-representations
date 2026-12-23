import numpy as np
import pytest

from continual_representations.metrics.registry import Matrix, evaluate, register, select


def value(name, x, y=None, k=1):
    return evaluate(
        name, Matrix(x), Matrix(y if y is not None else x), k_subspace=k, k_neighbors=k
    ).value


def test_identity_rotation():
    x = np.random.default_rng(42).normal(size=(6, 80))
    assert value("linear_cka", x, -x) == pytest.approx(1)
    assert value("row_cosine", x, -x) == pytest.approx(-1)
    assert value("procrustes", x) == 0
    assert value("relative_l2", x, -x) == 2
    assert value("rsa", x) == pytest.approx(1)
    y = x[:, :4]
    a, b = x - x.mean(0), y - y.mean(0)
    assert value("linear_cka", x, y) == pytest.approx(
        np.linalg.norm(a.T @ b) ** 2 / np.linalg.norm(a.T @ a) / np.linalg.norm(b.T @ b)
    )


def test_rank():
    x = np.array([[-1], [0], [1], [0]])
    y = np.roll(x, 1, axis=0)
    for n in ["stable_rank", "effective_rank", "participation_ratio", "topk_energy"]:
        assert value(n, x) == 1
    assert value("mean_angle_deg", x, y, k=5) == pytest.approx(90)
    assert value("subspace_overlap", x, y) == pytest.approx(0)
    assert value("knn_overlap", x) == 1
    for n in ["linear_cka", "rsa", "effective_rank", "relative_l2", "row_cosine"]:
        assert value(n, x * 0) is None
    assert value("debiased_cka", x[:3]) is None


def test_debiased():
    def ucenter(x):
        k = x @ x.T
        np.fill_diagonal(k, 0)
        r = k.sum(0)
        n = len(k)
        g = k - (r[:, None] + r) / (n - 2) + r.sum() / ((n - 1) * (n - 2))
        np.fill_diagonal(g, 0)
        return g / np.linalg.norm(g)

    x, y = np.random.default_rng(4).normal(size=(2, 7, 4))
    assert value("debiased_cka", x, y) == pytest.approx((ucenter(x) * ucenter(y)).sum())


def test_registry():
    with pytest.raises(ValueError):
        select(["unknown"])
    with pytest.raises(ValueError):
        register("rsa")(lambda x, y: 0)


def test_registration_with_saved_matrices(tmp_path, monkeypatch):
    from continual_representations.contracts import FeatureBatch, FeatureKey
    from continual_representations.metrics import registry
    from continual_representations.storage import cache, load

    select("all")
    monkeypatch.setattr(registry, "METRICS", registry.METRICS.copy())

    @register("mean_absolute_change", direction="lower", bounds=(0, None))
    def change(x, y):
        registry.require(x.raw.shape == y.raw.shape, "different coordinates")
        return np.abs(x.raw - y.raw).mean()

    matrices = []
    for i in range(2):
        key = FeatureKey(str(i), "colour", "eval", "clean", "vision", "mean")
        cache(tmp_path, FeatureBatch(key, ["b", "a"], np.array([[1], [3]]) + i), "id")
        matrices.append(Matrix(load(tmp_path, key, "id").aligned(["a", "b"])))
    assert evaluate("mean_absolute_change", *matrices).value == 1
